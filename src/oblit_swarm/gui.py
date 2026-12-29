"""Desktop Researcher & Organizer UI backend (FastAPI + CSP/CSRF-hardened SPA)."""

from __future__ import annotations

import os
import secrets
import threading
import webbrowser
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse
from pydantic import BaseModel, Field

from oblit_swarm import UPSTREAM_OBLITERATUS_REVISION, __version__
from oblit_swarm.crypto import KeyPair
from oblit_swarm.exporter import export_study_from_coordinator
from oblit_swarm.hf_planner import build_study_spec, resolve_gguf_model, resolve_hf_model, resolve_local_model
from oblit_swarm.methods import METHOD_CONFIGS
from oblit_swarm.prompts import list_dataset_sources
from oblit_swarm.resources import ResourceLimits, detect_host_capabilities, verify_partial_gpu_limit
from oblit_swarm.security import build_ssl_context
from oblit_swarm.spec import OblitStudy, RoutingBlock, load_oblit, save_oblit, sign_study, verify_study
from oblit_swarm.worker import SwarmWorker
from oblit_swarm.workflows import STUDY_PRESETS, TOURNEY_METHODS, WORKFLOW_DEFINITIONS

STATIC_DIR = Path(__file__).parent / "static"
GUI_TOKEN_HEADER = "X-Oblit-Gui-Token"


class LoadOblitRequest(BaseModel):
    path: str | None = None
    content: dict[str, Any] | None = None


class JoinRequest(BaseModel):
    limits: dict[str, Any] = Field(default_factory=dict)
    local_source_dir: str | None = None
    display_name: str | None = None
    host_id: str | None = None
    export_dir: str | None = None
    allow_untrusted_signer: bool = False


class ExportLocalRequest(BaseModel):
    out_dir: str
    method: str | None = None
    local_source_dir: str | None = None


class AuthorPreviewRequest(BaseModel):
    hf_url: str
    revision: str = "main"
    workflow_kind: str = "tournament"
    methods: list[str] | None = None
    custom_method_params: dict[str, dict[str, Any]] | None = None
    preset: str | None = None
    strategies: list[str] | None = None
    embedding_chunk_size: int | None = 128
    max_ablation_components: int = 24
    prompt_source: str = "builtin"
    n_prompts: int | None = 128
    eval_split: int | None = 32
    prompt_batch_size: int = 32
    harmful_prompts: list[str] | None = None
    harmless_prompts: list[str] | None = None
    eval_prompts: list[str] | None = None
    concept_pack: dict[str, Any] | None = None
    bayesian_config: dict[str, Any] | None = None
    eval_generate_tokens: int = 0
    eval_generate_count: int = 16
    target_vram_mb: int = 6144
    target_ram_mb: int | None = None
    compute_dtype: str = "bfloat16"
    witness_count: int = 2
    require_distinct_host: bool = True
    title: str = ""
    description: str = ""
    org_name: str = "Community"
    local_model_dir: str | None = None
    local_gguf_dir: str | None = None


class AuthorSignRequest(AuthorPreviewRequest):
    trackers: list[str] = Field(min_length=1)
    mirrors: list[str] = Field(default_factory=list)
    output_path: str
    register_on_tracker: bool = True


class VerifyGpuRequest(BaseModel):
    target_pct: int = Field(default=50, ge=10, le=95)
    duration_s: float = Field(default=1.5, ge=0.5, le=10.0)


def _write_gui_token(state_dir: Path) -> str:
    tok = secrets.token_hex(24)
    p = state_dir / "gui-token"
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
    fd = os.open(p, flags, 0o600)
    try:
        os.write(fd, (tok + "\n").encode("utf-8"))
    finally:
        os.close(fd)
    try:
        os.chmod(p, 0o600)
    except OSError:
        pass
    return tok


def _read_gui_token(state_dir: Path) -> str | None:
    p = state_dir / "gui-token"
    if not p.is_file():
        return None
    try:
        return p.read_text(encoding="utf-8").strip() or None
    except OSError:
        return None


def _is_allowed_local_host(host_header: str) -> bool:
    h = (host_header or "").strip().lower()
    if not h:
        return False
    if h.startswith("[::1]"):
        rest = h[5:]
        return rest == "" or (rest.startswith(":") and rest[1:].isdigit())
    name, sep, port = h.partition(":")
    if sep and not port.isdigit():
        return False
    return name in ("127.0.0.1", "localhost", "testserver")


def _is_allowed_origin(origin_header: str) -> bool:
    p = urlparse(origin_header.strip())
    if p.scheme not in ("http", "https"):
        return False
    return (p.hostname or "").lower() in ("127.0.0.1", "localhost", "::1", "testserver")


class DesktopController:
    """Manages active study, worker thread, host capabilities, and trusted org keys."""

    def __init__(
        self,
        state_dir: Path,
        *,
        initial_oblit: Path | None = None,
        ca_cert: str | bool | None = None,
        trusted_org_pubkeys: set[str] | None = None,
    ) -> None:
        self.state_dir = Path(state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.gui_token = _write_gui_token(self.state_dir)
        self.org_key = KeyPair.load_or_create(self.state_dir / "org.key")
        self.capabilities = detect_host_capabilities(self.state_dir)
        env_ca = os.environ.get("OBLIT_CA_CERT")
        self.ca_cert: str | bool = ca_cert if ca_cert is not None else (env_ca if env_ca else True)
        self.trusted_org_pubkeys: set[str] | None = (
            {k.strip().lower() for k in trusted_org_pubkeys if k.strip()} if trusted_org_pubkeys else None
        )

        self.partial_gpu_receipt: dict[str, Any] | None = None
        self.study: OblitStudy | None = None
        self.study_path: str | None = None
        self.worker: SwarmWorker | None = None
        self.worker_thread: threading.Thread | None = None
        self._lock = threading.Lock()
        if initial_oblit is not None and initial_oblit.exists():
            self.load_study_from_path(initial_oblit)

    def is_study_signer_trusted(self, study: OblitStudy | None) -> bool:
        if study is None or not self.trusted_org_pubkeys:
            return False
        return study.signatures.org_pubkey.lower() in self.trusted_org_pubkeys

    def load_study_from_path(self, path: Path) -> OblitStudy:
        study = load_oblit(path, trusted_org_pubkeys=self.trusted_org_pubkeys)
        with self._lock:
            self.study = study
            self.study_path = str(path)
        return study

    def load_study_from_dict(self, data: dict[str, Any]) -> OblitStudy:
        study = OblitStudy.model_validate(data)
        verify_study(study, trusted_org_pubkeys=self.trusted_org_pubkeys)
        with self._lock:
            self.study = study
            self.study_path = None
        return study

    def join(
        self,
        limits: ResourceLimits,
        *,
        local_source_dir: str | None = None,
        display_name: str | None = None,
        host_id: str | None = None,
        export_dir: str | None = None,
        allow_untrusted_signer: bool = False,
    ) -> dict[str, Any]:
        with self._lock:
            if self.study is None:
                raise ValueError("open a verified .oblit study before joining")
            if not self.is_study_signer_trusted(self.study) and not allow_untrusted_signer:
                raise ValueError("study signer is not pinned in trusted_org_pubkeys; confirm allow_untrusted_signer to join")
            if limits.gpu_compute_pct < 100 and self.capabilities["gpu"]["available"]:
                if not (self.partial_gpu_receipt and self.partial_gpu_receipt.get("verified")):
                    raise ValueError("verify partial GPU compute limit under sustained load before selecting <100%")
            if self.worker is not None:
                self.worker.stop()
            worker = SwarmWorker(
                self.study,
                state_dir=self.state_dir / "worker",
                limits=limits,
                display_name=display_name,
                host_id=host_id,
                local_source_dir=Path(local_source_dir) if local_source_dir else None,
                export_root=Path(export_dir) if export_dir else None,
                ca_cert=self.ca_cert,
            )
            self.worker = worker
            t = threading.Thread(target=worker.run_until_complete, daemon=True)
            self.worker_thread = t
            t.start()
            return worker.get_status()

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            study = self.study
            worker = self.worker
        remote_status = None
        remote_results: dict[str, Any] = {}
        ssl_verify = build_ssl_context(self.ca_cert)
        if study is not None:
            for tr in study.routing.trackers:
                base = tr.rstrip("/")
                try:
                    r = httpx.get(
                        f"{base}/v1/studies/{study.study_id}/status",
                        timeout=3.0,
                        verify=ssl_verify,
                    )
                    if r.status_code == 200:
                        remote_status = r.json()
                        if remote_status.get("status") in ("completed", "failed"):
                            for key, tid in (
                                ("tournament", "tournament_select"),
                                ("bayesian", "bayesian_select"),
                                ("ablation", "ablation_summarize"),
                                ("export", "export"),
                            ):
                                try:
                                    tr_task = httpx.get(
                                        f"{base}/v1/studies/{study.study_id}/tasks/{tid}",
                                        timeout=2.0,
                                        verify=ssl_verify,
                                    )
                                    if tr_task.status_code == 200 and tr_task.json().get("canonical_blob_digest"):
                                        dig = tr_task.json()["canonical_blob_digest"]
                                        tb = httpx.get(f"{base}/v1/blobs/{dig}", timeout=3.0, verify=ssl_verify)
                                        if tb.status_code == 200:
                                            remote_results[key] = tb.json()
                                except Exception:
                                    pass
                            try:
                                ct = httpx.get(
                                    f"{base}/v1/studies/{study.study_id}/tasks/concept_extract",
                                    timeout=2.0,
                                    verify=ssl_verify,
                                )
                                if ct.status_code == 200 and ct.json().get("metrics"):
                                    remote_results["concept"] = ct.json()["metrics"]
                            except Exception:
                                pass
                            try:
                                last_p = len(study.spec.model.partitions) - 1
                                rt = httpx.get(
                                    f"{base}/v1/studies/{study.study_id}/tasks/reload:p{last_p}",
                                    timeout=2.0,
                                    verify=ssl_verify,
                                )
                                if rt.status_code == 200:
                                    rm = rt.json().get("metrics") or {}
                                    remote_results["reload"] = {
                                        "reload_agreed": rm.get("reload_agreed"),
                                        "max_abs_diff": rm.get("max_abs_diff"),
                                        "min_cosine": rm.get("min_cosine"),
                                        "reloaded_from": rm.get("reloaded_from"),
                                    }
                                    if rm.get("generation_eval"):
                                        remote_results["generation_eval"] = rm["generation_eval"]
                            except Exception:
                                pass
                        break
                except Exception:
                    continue
        signer = None
        if study is not None:
            signer = {
                "org_name": study.spec.org_name,
                "org_pubkey": study.signatures.org_pubkey,
                "org_pubkey_fp": study.signatures.org_pubkey[:16],
                "issued_by_email": study.spec.issued_by_email,
                "signer_trusted": self.is_study_signer_trusted(study),
            }
        return {
            "version": __version__,
            "upstream_revision": UPSTREAM_OBLITERATUS_REVISION,
            "capabilities": self.capabilities,
            "partial_gpu_receipt": self.partial_gpu_receipt,
            "org_pubkey": self.org_key.public_hex,
            "study": study.model_dump(mode="json") if study else None,
            "study_signer": signer,
            "study_path": self.study_path,
            "study_requirements": study.max_partition_requirements() if study else None,
            "worker": worker.get_status() if worker else None,
            "remote_status": remote_status,
            "remote_results": remote_results or None,
            "workflows": WORKFLOW_DEFINITIONS,
            "tourney_methods": list(TOURNEY_METHODS),
            "all_methods": list(METHOD_CONFIGS.keys()),
            "presets": STUDY_PRESETS,
            "datasets": list_dataset_sources(),
        }


def create_gui_app(
    state_dir: Path,
    *,
    initial_oblit: Path | None = None,
    ca_cert: str | bool | None = None,
    trusted_org_pubkeys: set[str] | None = None,
) -> FastAPI:
    """Create the local desktop Researcher + Organizer web UI server."""
    ctrl = DesktopController(
        state_dir,
        initial_oblit=initial_oblit,
        ca_cert=ca_cert,
        trusted_org_pubkeys=trusted_org_pubkeys,
    )
    app = FastAPI(title="OBLITERATUS Swarm Desktop", version=__version__)
    app.state.controller = ctrl
    app.state.gui_token = ctrl.gui_token

    @app.middleware("http")
    async def _local_security_middleware(request: Request, call_next):
        # 1. Block DNS rebinding via strict Host header check.
        host_hdr = request.headers.get("host", "")
        if not _is_allowed_local_host(host_hdr):
            return JSONResponse({"detail": "forbidden Host header"}, status_code=403)

        # 2. Block cross-origin CSRF on all state-changing API requests.
        if request.method in ("POST", "PUT", "DELETE", "PATCH") and request.url.path.startswith("/api/"):
            origin = request.headers.get("origin")
            if origin is not None and not _is_allowed_origin(origin):
                return JSONResponse({"detail": "forbidden cross-origin request"}, status_code=403)
            sfs = request.headers.get("sec-fetch-site")
            if sfs is not None and sfs.lower() not in ("same-origin", "none"):
                return JSONResponse({"detail": "forbidden cross-site fetch"}, status_code=403)
            tok = request.headers.get(GUI_TOKEN_HEADER, "")
            if not secrets.compare_digest(tok, ctrl.gui_token):
                return JSONResponse({"detail": "missing or invalid X-Oblit-Gui-Token"}, status_code=403)

        resp = await call_next(request)
        resp.headers.setdefault("X-Content-Type-Options", "nosniff")
        return resp

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
        html = html.replace("__OBLIT_GUI_TOKEN__", ctrl.gui_token)
        return HTMLResponse(
            content=html,
            headers={
                "Content-Security-Policy": "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'",
                "X-Content-Type-Options": "nosniff",
            },
        )

    @app.get("/static/app.js")
    def static_app_js() -> FileResponse:
        return FileResponse(STATIC_DIR / "app.js", media_type="application/javascript; charset=utf-8")

    @app.get("/api/state")
    def api_state() -> dict[str, Any]:
        return ctrl.snapshot()

    # ------------------------------------------------------------------
    # Researcher study & worker endpoints
    # ------------------------------------------------------------------
    @app.post("/api/study/open")
    def api_open_study(req: LoadOblitRequest) -> dict[str, Any]:
        try:
            if req.path:
                study = ctrl.load_study_from_path(Path(req.path))
            elif req.content:
                study = ctrl.load_study_from_dict(req.content)
            else:
                raise ValueError("provide either path or content")
            return {
                "study_id": study.study_id,
                "signer_trusted": ctrl.is_study_signer_trusted(study),
                "requirements": study.max_partition_requirements(),
            }
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/study/export")
    def api_export_study(req: ExportLocalRequest) -> dict[str, Any]:
        if ctrl.study is None:
            raise HTTPException(status_code=400, detail="open a study first")
        try:
            return export_study_from_coordinator(
                ctrl.study.routing.trackers[0],
                ctrl.study.study_id,
                Path(req.out_dir),
                method=req.method,
                cache_dir=ctrl.state_dir / "worker" / "shards",
                local_source_dir=Path(req.local_source_dir) if req.local_source_dir else None,
                ca_cert=ctrl.ca_cert,
                trusted_org_pubkeys=ctrl.trusted_org_pubkeys,
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/worker/verify-gpu")
    def api_verify_gpu(req: VerifyGpuRequest) -> dict[str, Any]:
        rec = verify_partial_gpu_limit(target_pct=req.target_pct, duration_s=req.duration_s)
        ctrl.partial_gpu_receipt = rec
        ctrl.capabilities["gpu"]["partial_compute_verified"] = bool(rec.get("verified"))
        return rec

    @app.post("/api/worker/join")
    def api_join(req: JoinRequest) -> dict[str, Any]:
        try:
            limits = ResourceLimits.from_dict(req.limits)
            return ctrl.join(
                limits,
                local_source_dir=req.local_source_dir,
                display_name=req.display_name,
                host_id=req.host_id,
                export_dir=req.export_dir,
                allow_untrusted_signer=req.allow_untrusted_signer,
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/worker/pause")
    def api_pause() -> dict[str, Any]:
        if ctrl.worker:
            ctrl.worker.pause()
            return ctrl.worker.get_status()
        return {"state": "idle"}

    @app.post("/api/worker/resume")
    def api_resume() -> dict[str, Any]:
        if ctrl.worker:
            ctrl.worker.resume()
            return ctrl.worker.get_status()
        return {"state": "idle"}

    @app.post("/api/worker/leave")
    def api_leave() -> dict[str, Any]:
        if ctrl.worker:
            ctrl.worker.stop()
            st = ctrl.worker.get_status()
            ctrl.worker = None
            return st
        return {"state": "idle"}

    def _fetch_remote_report(suffix: str = "") -> httpx.Response:
        if ctrl.study is None:
            raise HTTPException(status_code=400, detail="no study loaded")
        last_err = "no reachable tracker"
        ssl_verify = build_ssl_context(ctrl.ca_cert)
        for tr in ctrl.study.routing.trackers:
            try:
                r = httpx.get(
                    f"{tr.rstrip('/')}/v1/studies/{ctrl.study.study_id}/report{suffix}",
                    timeout=10.0,
                    verify=ssl_verify,
                )
                if r.status_code == 200:
                    return r
                last_err = f"HTTP {r.status_code}"
            except Exception as exc:
                last_err = str(exc)
        raise HTTPException(status_code=502, detail=f"failed to fetch report: {last_err}")

    @app.get("/api/report")
    def api_report() -> dict[str, Any]:
        return _fetch_remote_report("").json()

    @app.get("/api/report.html", response_class=HTMLResponse)
    def api_report_html() -> HTMLResponse:
        return HTMLResponse(
            content=_fetch_remote_report(".html").text,
            headers={"Content-Security-Policy": "sandbox", "X-Content-Type-Options": "nosniff"},
        )

    @app.get("/api/report.csv", response_class=PlainTextResponse)
    def api_report_csv() -> PlainTextResponse:
        return PlainTextResponse(
            content=_fetch_remote_report(".csv").text,
            media_type="text/csv",
            headers={"X-Content-Type-Options": "nosniff"},
        )

    # ------------------------------------------------------------------
    # Organizer authoring endpoints
    # ------------------------------------------------------------------
    def _build_spec_from_request(req: AuthorPreviewRequest):
        if req.local_gguf_dir:
            model = resolve_gguf_model(
                Path(req.local_gguf_dir),
                repo_name=req.hf_url,
                target_vram_mb=req.target_vram_mb,
                target_ram_mb=req.target_ram_mb,
                compute_dtype=req.compute_dtype,
            )
        elif req.local_model_dir:
            model = resolve_local_model(
                Path(req.local_model_dir),
                repo_name=req.hf_url,
                target_vram_mb=req.target_vram_mb,
                target_ram_mb=req.target_ram_mb,
                compute_dtype=req.compute_dtype,
            )
        else:
            model = resolve_hf_model(
                req.hf_url,
                revision=req.revision,
                target_vram_mb=req.target_vram_mb,
                target_ram_mb=req.target_ram_mb,
                compute_dtype=req.compute_dtype,
            )
        spec = build_study_spec(
            title=req.title or f"{model.repo} ({req.workflow_kind})",
            model=model,
            workflow_kind=req.workflow_kind,
            methods=req.methods,
            custom_method_params=req.custom_method_params,
            preset=req.preset,
            strategies=req.strategies,
            embedding_chunk_size=req.embedding_chunk_size,
            max_ablation_components=req.max_ablation_components,
            prompt_source=req.prompt_source,
            n_prompts=req.n_prompts,
            eval_split=req.eval_split,
            prompt_batch_size=req.prompt_batch_size,
            harmful_prompts=req.harmful_prompts,
            harmless_prompts=req.harmless_prompts,
            eval_prompts=req.eval_prompts,
            concept_pack=req.concept_pack,
            bayesian_config=req.bayesian_config,
            eval_generate_tokens=req.eval_generate_tokens,
            eval_generate_count=req.eval_generate_count,
            org_name=req.org_name,
            description=req.description,
            witness_count=req.witness_count,
            require_distinct_host=req.require_distinct_host,
            compute_dtype=req.compute_dtype,
        )
        return model, spec

    @app.post("/api/author/preview")
    def api_author_preview(req: AuthorPreviewRequest) -> dict[str, Any]:
        try:
            model, spec = _build_spec_from_request(req)
            return {
                "spec": spec.model_dump(mode="json"),
                "partition_count": len(model.partitions),
                "probe_pairs": len(spec.workflow.harmful_prompts),
                "eval_count": len(spec.workflow.eval_prompts),
            }
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/author/sign")
    def api_author_sign(req: AuthorSignRequest) -> dict[str, Any]:
        try:
            _, spec = _build_spec_from_request(req)
            routing = RoutingBlock(trackers=req.trackers, mirrors=req.mirrors)
            study = sign_study(spec, routing, ctrl.org_key)
            saved = save_oblit(study, Path(req.output_path))
            registered = False
            reg_error = None
            ssl_verify = build_ssl_context(ctrl.ca_cert)
            if req.register_on_tracker:
                for tr in req.trackers:
                    try:
                        r = httpx.post(
                            f"{tr.rstrip('/')}/v1/studies",
                            json=study.model_dump(mode="json"),
                            timeout=15.0,
                            verify=ssl_verify,
                        )
                        r.raise_for_status()
                        registered = True
                        reg_error = None
                        break
                    except Exception as exc:
                        reg_error = str(exc)
            return {
                "study_id": study.study_id,
                "path": str(saved),
                "bytes": saved.stat().st_size,
                "probe_pairs": len(spec.workflow.harmful_prompts),
                "eval_count": len(spec.workflow.eval_prompts),
                "registered": registered,
                "register_error": reg_error,
            }
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return app


def handoff_to_running_gui(
    host: str,
    port: int,
    *,
    state_dir: Path | None = None,
    initial_oblit: Path | None = None,
    open_browser: bool = True,
) -> bool:
    """If the desktop GUI is already listening on host:port, open initial_oblit there using its local 0600 token."""
    base = f"http://{host}:{port}"
    try:
        probe = httpx.get(f"{base}/api/state", timeout=1.0)
        if probe.status_code != 200:
            return False
    except Exception:
        return False
    if initial_oblit is not None and initial_oblit.exists():
        tok = _read_gui_token(state_dir) if state_dir is not None else None
        headers = {GUI_TOKEN_HEADER: tok} if tok else {}
        resp = httpx.post(
            f"{base}/api/study/open",
            json={"path": str(initial_oblit.resolve())},
            headers=headers,
            timeout=5.0,
        )
        resp.raise_for_status()
    if open_browser:
        webbrowser.open(base)
    return True


def launch_gui(
    state_dir: Path,
    *,
    initial_oblit: Path | None = None,
    host: str = "127.0.0.1",
    port: int = 8765,
    open_browser: bool = True,
    ca_cert: str | bool | None = None,
    trusted_org_pubkeys: set[str] | None = None,
) -> None:
    if handoff_to_running_gui(host, port, state_dir=state_dir, initial_oblit=initial_oblit, open_browser=open_browser):
        return
    app = create_gui_app(
        state_dir,
        initial_oblit=initial_oblit,
        ca_cert=ca_cert,
        trusted_org_pubkeys=trusted_org_pubkeys,
    )
    if open_browser:
        threading.Timer(0.8, lambda: webbrowser.open(f"http://{host}:{port}")).start()
    uvicorn.run(app, host=host, port=port, log_level="warning")
