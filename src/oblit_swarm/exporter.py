"""Organizer/researcher local model exporter reconstructing verified safetensors weights from coordinator edit blobs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx

from oblit_swarm.crypto import sha256_bytes
from oblit_swarm.science import run_export
from oblit_swarm.security import build_ssl_context, validate_safe_identifier
from oblit_swarm.shard_cache import ShardCache
from oblit_swarm.spec import OblitStudy, verify_study

DEFAULT_MAX_BLOB_BYTES = 4 * 1024 * 1024 * 1024


def _download_verified_blob(client: httpx.Client, base: str, digest: str, max_bytes: int = DEFAULT_MAX_BLOB_BYTES) -> bytes:
    buf = bytearray()
    with client.stream("GET", f"{base}/v1/blobs/{digest}") as resp:
        resp.raise_for_status()
        cl = resp.headers.get("content-length")
        if cl and int(cl) > max_bytes:
            raise ValueError(f"blob {digest} exceeds max size {max_bytes}")
        for chunk in resp.iter_bytes(chunk_size=1 << 20):
            buf.extend(chunk)
            if len(buf) > max_bytes:
                raise ValueError(f"blob {digest} exceeded max size {max_bytes}")
    raw = bytes(buf)
    if sha256_bytes(raw) != digest:
        raise ValueError(f"SHA-256 mismatch downloading blob {digest}")
    return raw


def export_study_from_coordinator(
    tracker: str,
    study_id: str,
    out_dir: Path,
    *,
    method: str | None = None,
    cache_dir: Path | None = None,
    local_source_dir: Path | None = None,
    hf_token: str | None = None,
    ca_cert: str | bool = True,
    trusted_org_pubkeys: set[str] | None = None,
    disk_gb: float = 100.0,
) -> dict[str, Any]:
    """Download verified winning edit blobs from coordinator and assemble a ready-to-use HF safetensors model locally."""
    base = tracker.rstrip("/")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ssl_verify = build_ssl_context(ca_cert)

    with httpx.Client(timeout=httpx.Timeout(30.0, read=180.0), verify=ssl_verify) as client:
        oblit_resp = client.get(f"{base}/v1/studies/{study_id}/oblit")
        oblit_resp.raise_for_status()
        study = OblitStudy.model_validate(oblit_resp.json())
        verify_study(study, trusted_org_pubkeys=trusted_org_pubkeys)

        if study.spec.model.config_json.get("model_format") == "gguf":
            raise ValueError("safetensors export is not supported for GGUF studies")

        winner = method
        if winner is None:
            for sel_tid in ("tournament_select", "bayesian_select"):
                r = client.get(f"{base}/v1/studies/{study_id}/tasks/{sel_tid}")
                if r.status_code == 200 and r.json().get("canonical_blob_digest"):
                    sel = json.loads(_download_verified_blob(client, base, r.json()["canonical_blob_digest"]).decode("utf-8"))
                    winner = sel.get("winner")
                    break
        if winner is None:
            r_exp = client.get(f"{base}/v1/studies/{study_id}/tasks/export")
            if r_exp.status_code == 200 and r_exp.json().get("canonical_blob_digest"):
                em = json.loads(_download_verified_blob(client, base, r_exp.json()["canonical_blob_digest"]).decode("utf-8"))
                winner = em.get("winner_method")
        if winner is None:
            winner = "concept" if study.spec.workflow.kind == "concept" else study.spec.workflow.methods[0]
        validate_safe_identifier(str(winner), "winner_method")

        edit_blobs: list[bytes] = []
        for part in study.spec.model.partitions:
            etid = f"edit:{winner}:p{part.index}"
            r_ed = client.get(f"{base}/v1/studies/{study_id}/tasks/{etid}")
            if r_ed.status_code != 200:
                raise RuntimeError(f"missing verified edit task {etid} (HTTP {r_ed.status_code})")
            info = r_ed.json()
            dig = info.get("canonical_blob_digest")
            if info.get("status") != "verified" or not dig:
                raise RuntimeError(f"edit task {etid} is not verified yet (status={info.get('status')})")
            edit_blobs.append(_download_verified_blob(client, base, dig))

    cache = ShardCache(cache_dir or (out_dir / ".shard-cache"), max_bytes=int(disk_gb * (1024**3)))
    shard_names = [s.filename for s in study.spec.model.shards]
    cache.check_task_disk_fit(study, shard_names)
    shard_map: dict[str, Path] = {}
    protected: set[Path] = set()
    for fn in shard_names:
        p = cache.ensure_shard(
            study,
            fn,
            local_source_dir=local_source_dir,
            hf_token=hf_token,
            protected=protected,
            ca_cert=ca_cert,
        )
        protected.add(p)
        shard_map[fn] = p

    tok_dir = cache.ensure_tokenizer_dir(
        study,
        local_source_dir=local_source_dir,
        hf_token=hf_token,
        ca_cert=ca_cert,
    )
    _, manifest = run_export(study, shard_map, edit_blobs, out_dir, str(winner), tokenizer_dir=tok_dir)
    manifest["output_dir"] = str(out_dir.resolve())
    return manifest
