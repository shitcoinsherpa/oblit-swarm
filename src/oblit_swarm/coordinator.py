"""Lean HTTPS coordinator tracker, content-addressed blob server, and signed Ed25519 worker protocol."""

from __future__ import annotations

import hashlib
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse
from pydantic import BaseModel, Field

from oblit_swarm import __version__
from oblit_swarm.security import RequestReplayGuard
from oblit_swarm.spec import OblitStudy
from oblit_swarm.store import CoordinatorStore


class WorkerRegisterRequest(BaseModel):
    pubkey: str
    host_id: str
    display_name: str
    capabilities: dict[str, Any] = Field(default_factory=dict)
    limits: dict[str, Any] = Field(default_factory=dict)


class WorkerPollRequest(BaseModel):
    study_id: str
    worker_id: str
    limits: dict[str, Any]
    cached_shards: list[str] = Field(default_factory=list)


class HeartbeatRequest(BaseModel):
    progress_pct: float = Field(ge=0.0, le=100.0)
    stage_note: str = ""


class ReleaseRequest(BaseModel):
    reason: str = ""


class SubmitReceiptRequest(BaseModel):
    worker_pubkey: str
    output_digest: str
    metrics: dict[str, Any] = Field(default_factory=dict)
    signature: str


def create_coordinator_app(
    data_dir: Path,
    *,
    mirror_dir: Path | None = None,
    stale_lease_seconds: float = 180.0,
    trusted_org_pubkeys: set[str] | None = None,
    allowed_worker_pubkeys: set[str] | None = None,
    local_studies_only: bool = False,
    max_blob_mb: int = 4096,
    max_blob_store_gb: float = 32.0,
) -> FastAPI:
    """Create the FastAPI coordinator application backed by SQLite WAL and signed Ed25519 requests."""
    store = CoordinatorStore(data_dir, stale_lease_seconds=stale_lease_seconds)
    replay_guard = RequestReplayGuard()
    trusted_orgs = (
        {k.strip().lower() for k in trusted_org_pubkeys if k.strip()} if trusted_org_pubkeys else None
    )
    worker_allowlist = (
        {k.strip().lower() for k in allowed_worker_pubkeys if k.strip()} if allowed_worker_pubkeys else None
    )
    max_blob_bytes = max(1, int(max_blob_mb)) * 1024 * 1024
    max_store_bytes = max(1, int(float(max_blob_store_gb) * (1024**3)))

    app = FastAPI(title="OBLITERATUS Swarm Coordinator", version=__version__)
    app.state.store = store
    app.state.replay_guard = replay_guard
    app.state.trusted_org_pubkeys = trusted_orgs
    app.state.mirror_dir = Path(mirror_dir) if mirror_dir else None
    app.state.local_studies_only = local_studies_only

    async def _verify_signed(
        request: Request,
        *,
        signed_extra_headers: tuple[str, ...] = (),
        empty_body: bool = False,
        enforce_worker_allowlist: bool = True,
    ) -> tuple[str, bytes]:
        raw = b"" if empty_body else await request.body()
        try:
            pubkey = replay_guard.verify(
                request.headers,
                request.method,
                request.url.path,
                raw,
                signed_extra_headers=signed_extra_headers,
            )
        except PermissionError as exc:
            raise HTTPException(status_code=401, detail=str(exc)) from exc
        if enforce_worker_allowlist and worker_allowlist is not None and pubkey not in worker_allowlist:
            raise HTTPException(status_code=403, detail="worker key is not in allowed_worker_pubkeys")
        return pubkey, raw

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "ok": True,
            "version": __version__,
            "studies": len(store.list_studies()),
            "local_studies_only": local_studies_only,
            "max_blob_mb": max_blob_mb,
        }

    # ------------------------------------------------------------------
    # Study registration & task management
    # ------------------------------------------------------------------
    @app.post("/v1/studies")
    def register_study(study: OblitStudy) -> dict[str, Any]:
        if app.state.local_studies_only:
            raise HTTPException(status_code=403, detail="remote study registration is disabled on this coordinator")
        try:
            return store.register_study(
                study,
                trusted_org_pubkeys=trusted_orgs,
            )
        except ValueError as exc:
            msg = str(exc)
            if "trusted" in msg.lower():
                raise HTTPException(status_code=403, detail=msg) from exc
            raise HTTPException(status_code=400, detail=msg) from exc

    @app.post("/v1/studies/{study_id}/tasks/{task_id}/reset")
    async def reset_task(study_id: str, task_id: str, request: Request) -> dict[str, Any]:
        pubkey, _ = await _verify_signed(request, enforce_worker_allowlist=False)
        try:
            study = store.get_study(study_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        if pubkey != study.signatures.org_pubkey.lower():
            raise HTTPException(status_code=403, detail="task reset must be signed by the study org_pubkey")
        try:
            return store.reset_task(study_id, task_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/v1/studies")
    def list_studies() -> list[dict[str, Any]]:
        return store.list_studies()

    @app.get("/v1/studies/{study_id}/status")
    def study_status(study_id: str) -> dict[str, Any]:
        try:
            return store.get_study_status(study_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/v1/studies/{study_id}/tasks/{task_id}")
    def get_task(study_id: str, task_id: str) -> dict[str, Any]:
        try:
            return store.get_task(study_id, task_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/v1/studies/{study_id}/oblit")
    def download_oblit(study_id: str) -> dict[str, Any]:
        try:
            return store.get_study(study_id).model_dump(mode="json")
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/v1/studies/{study_id}/report")
    def study_report(study_id: str) -> dict[str, Any]:
        try:
            return store.build_study_report(study_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/v1/studies/{study_id}/report.html")
    def study_report_html(study_id: str) -> HTMLResponse:
        try:
            rep = store.build_study_report(study_id)
            return HTMLResponse(
                content=rep["report_html"],
                headers={"Content-Security-Policy": "sandbox", "X-Content-Type-Options": "nosniff"},
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/v1/studies/{study_id}/report.csv")
    def study_report_csv(study_id: str) -> PlainTextResponse:
        try:
            rep = store.build_study_report(study_id)
            return PlainTextResponse(
                content=rep["results_csv"],
                media_type="text/csv",
                headers={"X-Content-Type-Options": "nosniff"},
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    # ------------------------------------------------------------------
    # Authenticated Ed25519 worker & lease endpoints
    # ------------------------------------------------------------------
    @app.post("/v1/workers/register")
    async def register_worker(request: Request) -> dict[str, Any]:
        pubkey, raw = await _verify_signed(request)
        req = WorkerRegisterRequest.model_validate_json(raw)
        if req.pubkey.strip().lower() != pubkey:
            raise HTTPException(status_code=403, detail="request signer pubkey does not match body pubkey")
        try:
            return store.register_worker(
                pubkey=pubkey,
                host_id=req.host_id,
                display_name=req.display_name,
                capabilities=req.capabilities,
                limits=req.limits,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/v1/workers/poll")
    async def poll_work(request: Request) -> dict[str, Any]:
        pubkey, raw = await _verify_signed(request)
        req = WorkerPollRequest.model_validate_json(raw)
        if req.worker_id.strip().lower() != pubkey:
            raise HTTPException(status_code=403, detail="worker_id does not match authenticated pubkey")
        try:
            task, reason = store.claim_next_task_with_reason(
                study_id=req.study_id,
                worker_id=pubkey,
                limits=req.limits,
                cached_shards=req.cached_shards,
            )
            return {"assignment": task, "ineligible_reason": reason}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/v1/leases/{lease_id}/heartbeat")
    async def lease_heartbeat(lease_id: str, request: Request) -> dict[str, Any]:
        pubkey, raw = await _verify_signed(request)
        req = HeartbeatRequest.model_validate_json(raw)
        try:
            store.verify_lease_owner(lease_id, pubkey, require_active=True)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        ok = store.heartbeat(lease_id, progress_pct=req.progress_pct, stage_note=req.stage_note)
        if not ok:
            raise HTTPException(status_code=404, detail="lease inactive or unknown")
        return {"ok": True}

    @app.post("/v1/leases/{lease_id}/release")
    async def lease_release(lease_id: str, request: Request) -> dict[str, Any]:
        pubkey, raw = await _verify_signed(request)
        req = ReleaseRequest.model_validate_json(raw)
        try:
            store.verify_lease_owner(lease_id, pubkey, require_active=False)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        store.release_lease(lease_id, reason=req.reason)
        return {"ok": True}

    @app.post("/v1/leases/{lease_id}/submit")
    def submit_receipt(lease_id: str, req: SubmitReceiptRequest) -> dict[str, Any]:
        try:
            return store.submit_receipt(
                lease_id=lease_id,
                worker_pubkey=req.worker_pubkey,
                output_digest=req.output_digest,
                metrics=req.metrics,
                signature=req.signature,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.put("/v1/blobs")
    async def upload_blob(request: Request) -> dict[str, Any]:
        pubkey, _ = await _verify_signed(
            request,
            signed_extra_headers=("x-oblit-lease-id", "x-oblit-content-sha256"),
            empty_body=True,
        )
        lease_id = str(request.headers.get("x-oblit-lease-id") or "").strip()
        expected_digest = str(request.headers.get("x-oblit-content-sha256") or "").strip().lower()
        if not lease_id:
            raise HTTPException(status_code=401, detail="X-Oblit-Lease-Id header required for blob upload")
        try:
            store.verify_lease_owner(lease_id, pubkey, require_active=True)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc

        cl_hdr = request.headers.get("content-length")
        if cl_hdr:
            try:
                if int(cl_hdr) > max_blob_bytes:
                    raise HTTPException(status_code=413, detail=f"blob exceeds max_blob_mb ({max_blob_mb} MB)")
            except ValueError:
                pass

        store_used = store.blobs.total_bytes()
        if store_used >= max_store_bytes:
            store.prune_unreferenced_blobs(min_age_seconds=0.0)
            store_used = store.blobs.total_bytes()
            if store_used >= max_store_bytes:
                raise HTTPException(status_code=507, detail="coordinator blob store quota exhausted")

        tmp = store.blobs.root / f".upload-{uuid.uuid4().hex}.tmp"
        h = hashlib.sha256()
        total = 0
        try:
            with tmp.open("wb") as f:
                async for chunk in request.stream():
                    if chunk:
                        total += len(chunk)
                        if total > max_blob_bytes:
                            raise HTTPException(status_code=413, detail=f"blob exceeds max_blob_mb ({max_blob_mb} MB)")
                        if store_used + total > max_store_bytes:
                            raise HTTPException(status_code=507, detail="coordinator blob store quota exhausted")
                        f.write(chunk)
                        h.update(chunk)
            digest = f"sha256:{h.hexdigest()}"
            if expected_digest and expected_digest != digest:
                raise HTTPException(status_code=400, detail="uploaded blob SHA-256 does not match X-Oblit-Content-Sha256")
            store.blobs.put_file(tmp, digest)
            return {"digest": digest, "bytes": total}
        finally:
            tmp.unlink(missing_ok=True)

    @app.get("/v1/blobs/{digest}")
    def download_blob(digest: str) -> FileResponse:
        try:
            path = store.blobs.path_for(digest)
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return FileResponse(path, media_type="application/octet-stream")

    @app.get("/v1/mirror/{filename}")
    def mirror_file(filename: str) -> FileResponse:
        mdir = app.state.mirror_dir
        if mdir is None:
            raise HTTPException(status_code=404, detail="mirror disabled")
        if "/" in filename or "\\" in filename or ".." in filename:
            raise HTTPException(status_code=400, detail="invalid filename")
        target = (mdir / filename).resolve()
        if not target.is_file() or not target.is_relative_to(mdir.resolve()):
            raise HTTPException(status_code=404, detail="shard not found")
        return FileResponse(target, media_type="application/octet-stream")

    return app
