"""Lean HTTPS coordinator tracker and content-addressed blob server."""

from __future__ import annotations

import hashlib
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse
from pydantic import BaseModel, Field, ValidationError
from starlette.concurrency import run_in_threadpool

from oblit_swarm import __version__
from oblit_swarm.crypto import verify_object
from oblit_swarm.research_flows import REPORT_HEADERS
from oblit_swarm.spec import OblitStudy
from oblit_swarm.store import WORKER_REQUEST_SIG_DOMAIN, CoordinatorStore

MAX_REQUEST_AGE_SECONDS = 600
DEFAULT_MAX_BLOB_BYTES = 32 * 1024**3
UPLOAD_HEADER = "X-Oblit-Upload"


class ReplayGuard:
    """Remembers request signatures until they expire, so a captured request works only once."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._expires: dict[str, float] = {}

    def claim(self, signature: str, expires_at: float) -> bool:
        """Record a verified signature; False if it was already used."""
        now = time.time()
        with self._lock:
            # Insertion order is close to expiry order, so stale entries collect at the front.
            while self._expires:
                oldest = next(iter(self._expires))
                if self._expires[oldest] >= now:
                    break
                del self._expires[oldest]
            if signature in self._expires:
                return False
            self._expires[signature] = expires_at
            return True


class SignedWorkerRequest(BaseModel):
    """Request that must prove possession of the worker's Ed25519 device key."""

    issued_at: int
    nonce: str = Field(min_length=16, max_length=64)
    signature: str = Field(pattern=r"^[0-9a-f]{128}$")

    def verify(self, action: str, pubkey: str, replays: ReplayGuard) -> None:
        if abs(time.time() - self.issued_at) > MAX_REQUEST_AGE_SECONDS:
            raise HTTPException(status_code=401, detail="worker request expired; check the system clock")
        payload = {"action": action, **self.model_dump(mode="json", exclude={"signature"}, exclude_unset=True)}
        if not verify_object(pubkey, self.signature, WORKER_REQUEST_SIG_DOMAIN, payload):
            raise HTTPException(status_code=401, detail="invalid worker request signature")
        if not replays.claim(self.signature, self.issued_at + MAX_REQUEST_AGE_SECONDS):
            raise HTTPException(status_code=401, detail="worker request was already used")


class WorkerRegisterRequest(SignedWorkerRequest):
    pubkey: str
    host_id: str
    display_name: str
    capabilities: dict[str, Any] = Field(default_factory=dict)
    limits: dict[str, Any] = Field(default_factory=dict)


class WorkerPollRequest(SignedWorkerRequest):
    study_id: str
    worker_id: str
    limits: dict[str, Any]
    cached_shards: list[str] = Field(default_factory=list)


class BlobUploadRequest(SignedWorkerRequest):
    """Sent as JSON in UPLOAD_HEADER, because the request body is the blob itself."""

    lease_id: str
    digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    size_bytes: int = Field(ge=0)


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
    local_studies_only: bool = False,
    max_blob_bytes: int = DEFAULT_MAX_BLOB_BYTES,
) -> FastAPI:
    """Create the FastAPI coordinator application backed by SQLite WAL."""
    store = CoordinatorStore(data_dir, stale_lease_seconds=stale_lease_seconds)
    replays = ReplayGuard()
    trusted = {k.strip().lower() for k in (trusted_org_pubkeys or set()) if k.strip()}
    app = FastAPI(title="OBLITERATUS Swarm Coordinator", version=__version__)
    app.state.store = store
    app.state.trusted_org_pubkeys = trusted
    app.state.mirror_dir = Path(mirror_dir) if mirror_dir else None
    app.state.local_studies_only = local_studies_only

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "ok": True,
            "version": __version__,
            "studies": len(store.list_studies()),
            "local_studies_only": local_studies_only,
            "trusted_org_pubkey_count": len(trusted),
        }

    # ------------------------------------------------------------------
    # Study registration (open to any valid Ed25519-signed .oblit;
    # optional trusted_org_pubkeys allowlist or local_studies_only mode)
    # ------------------------------------------------------------------
    @app.post("/v1/studies")
    def register_study(study: OblitStudy) -> dict[str, Any]:
        if app.state.local_studies_only:
            raise HTTPException(status_code=403, detail="remote study registration is disabled on this coordinator")
        try:
            return store.register_study(
                study,
                trusted_org_pubkeys=trusted or None,
                registered_by_email=study.spec.issued_by_email,
            )
        except ValueError as exc:
            msg = str(exc)
            if "trusted" in msg.lower():
                raise HTTPException(status_code=403, detail=msg) from exc
            raise HTTPException(status_code=400, detail=msg) from exc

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
            return HTMLResponse(content=rep["report_html"], headers=REPORT_HEADERS)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/v1/studies/{study_id}/report.csv")
    def study_report_csv(study_id: str) -> PlainTextResponse:
        try:
            rep = store.build_study_report(study_id)
            return PlainTextResponse(content=rep["results_csv"], media_type="text/csv")
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/v1/workers/register")
    def register_worker(req: WorkerRegisterRequest) -> dict[str, Any]:
        req.verify("register", req.pubkey, replays)
        try:
            return store.register_worker(
                pubkey=req.pubkey,
                host_id=req.host_id,
                display_name=req.display_name,
                capabilities=req.capabilities,
                limits=req.limits,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/v1/workers/poll")
    def poll_work(req: WorkerPollRequest) -> dict[str, Any]:
        try:
            req.verify("poll", store.get_worker_pubkey(req.worker_id), replays)
            task = store.claim_next_task(
                study_id=req.study_id,
                worker_id=req.worker_id,
                limits=req.limits,
                cached_shards=req.cached_shards,
            )
            return {"assignment": task}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/v1/leases/{lease_id}/heartbeat")
    def lease_heartbeat(lease_id: str, req: HeartbeatRequest) -> dict[str, Any]:
        ok = store.heartbeat(lease_id, progress_pct=req.progress_pct, stage_note=req.stage_note)
        if not ok:
            raise HTTPException(status_code=404, detail="lease inactive or unknown")
        return {"ok": True}

    @app.post("/v1/leases/{lease_id}/release")
    def lease_release(lease_id: str, req: ReleaseRequest) -> dict[str, Any]:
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
        try:
            upload = BlobUploadRequest.model_validate_json(request.headers.get(UPLOAD_HEADER, ""))
        except ValidationError as exc:
            raise HTTPException(status_code=401, detail=f"uploads need a signed {UPLOAD_HEADER} header") from exc

        def authorize() -> None:
            try:
                upload.verify("upload", store.get_lease_pubkey(upload.lease_id), replays)
                if upload.size_bytes > max_blob_bytes:
                    raise HTTPException(status_code=413, detail=f"blob exceeds {max_blob_bytes} bytes")
                store.authorize_upload(upload.lease_id, upload.digest)
            except KeyError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc
            except ValueError as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from exc

        await run_in_threadpool(authorize)
        tmp = store.blobs.root / f".upload-{uuid.uuid4().hex}.tmp"
        h = hashlib.sha256()
        total = 0
        try:
            with tmp.open("wb") as f:
                async for chunk in request.stream():
                    total += len(chunk)
                    if total > upload.size_bytes:
                        raise HTTPException(status_code=413, detail="blob is larger than its signed size")
                    f.write(chunk)
                    h.update(chunk)
            digest = "sha256:" + h.hexdigest()
            if digest != upload.digest:
                raise HTTPException(status_code=400, detail="blob does not match its signed digest")
            store.blobs.put_file(tmp, digest)
            return {"digest": digest, "bytes": total}
        except BaseException:  # includes cancellation when the client disconnects mid-upload
            tmp.unlink(missing_ok=True)
            raise

    @app.get("/v1/blobs/{digest:path}")
    def download_blob(digest: str) -> FileResponse:
        try:
            p = store.blobs.path_for(digest)
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return FileResponse(p, media_type="application/octet-stream")

    @app.get("/v1/mirror/{filename:path}")
    def mirror_file(filename: str) -> FileResponse:
        if app.state.mirror_dir is None:
            raise HTTPException(status_code=404, detail="mirror disabled")
        if not filename or any(c in filename for c in "/\\:") or filename in (".", ".."):
            raise HTTPException(status_code=400, detail="invalid mirror filename")
        candidate = app.state.mirror_dir / filename
        if not candidate.is_file():
            raise HTTPException(status_code=404, detail="mirror file not found")
        return FileResponse(candidate)

    return app
