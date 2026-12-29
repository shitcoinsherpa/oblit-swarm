"""Autonomous researcher worker daemon with signed requests, strict manifest validation, and resource caps."""

from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path
from typing import Any

import httpx

from oblit_swarm.crypto import KeyPair, sha256_bytes
from oblit_swarm.dag import TaskSpec, build_bayesian_trial_tasks, build_task_dag
from oblit_swarm.research_flows import KERNEL_SPACE
from oblit_swarm.resources import ComputePacer, ResourceLimits, apply_runtime_limits, detect_host_capabilities
from oblit_swarm.science import (
    run_ablation_partition,
    run_ablation_summarize,
    run_bayesian_select,
    run_concept_extract,
    run_distill,
    run_edit_partition,
    run_eval_partition,
    run_export,
    run_probe_partition,
    run_reload_verify,
    run_tournament_select,
)
from oblit_swarm.security import (
    build_ssl_context,
    get_or_create_host_id,
    safe_join,
    sign_worker_request,
    validate_safe_identifier,
)
from oblit_swarm.shard_cache import ShardCache
from oblit_swarm.spec import OblitStudy, load_oblit
from oblit_swarm.stage import load_local_tokenizer
from oblit_swarm.store import RECEIPT_SIG_DOMAIN

DEFAULT_MAX_BLOB_BYTES = 4 * 1024 * 1024 * 1024


class FatalWorkerError(RuntimeError):
    """Non-retryable worker error (auth failure, disk cap exceeded, manifest mismatch)."""


class SwarmWorker:
    """Persistent participant worker for a signed .oblit study."""

    def __init__(
        self,
        study: OblitStudy,
        *,
        state_dir: Path,
        limits: ResourceLimits | None = None,
        display_name: str | None = None,
        host_id: str | None = None,
        local_source_dir: Path | None = None,
        export_root: Path | None = None,
        device_override: str | None = None,
        hf_token: str | None = None,
        ca_cert: str | bool = True,
        heartbeat_interval_s: float = 15.0,
        poll_interval_s: float = 2.0,
        max_blob_bytes: int = DEFAULT_MAX_BLOB_BYTES,
        log_stderr: bool = False,
    ) -> None:
        self.study = study
        self.state_dir = Path(state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.keypair = KeyPair.load_or_create(self.state_dir / "device.key")
        self.worker_id = self.keypair.public_hex
        self.host_id = host_id or get_or_create_host_id(self.state_dir.parent)
        self.display_name = display_name or f"worker-{self.worker_id[:8]}"
        self.limits = limits or ResourceLimits()
        self.local_source_dir = Path(local_source_dir) if local_source_dir else None
        self.export_root = Path(export_root) if export_root else (self.state_dir / "exports")
        self.device_override = device_override
        self.hf_token = hf_token
        self.ca_cert = ca_cert
        self.heartbeat_interval_s = heartbeat_interval_s
        self.poll_interval_s = poll_interval_s
        self.max_blob_bytes = max_blob_bytes
        self.log_stderr = log_stderr

        self.cache = ShardCache(self.state_dir / "shards", max_bytes=int(self.limits.disk_gb * (1024**3)))
        self.capabilities = detect_host_capabilities(self.state_dir)
        # Never transmit participant OS hostname to remote coordinators; reflect device_override honestly.
        self._remote_capabilities = {k: v for k, v in self.capabilities.items() if k != "hostname"}
        if self.device_override == "cpu" and isinstance(self._remote_capabilities.get("gpu"), dict):
            self._remote_capabilities["gpu"] = {**self._remote_capabilities["gpu"], "available": False, "backend": "cpu"}
        self.state_file = self.state_dir / "worker-state.json"
        self._active_tracker: str | None = None
        self._tokenizer_dir: Path | None = None
        self._tokenizer: Any | None = None
        self._expected_dag: dict[str, TaskSpec] = {t.task_id: t for t in build_task_dag(self.study)}

        self._stop_event = threading.Event()
        self._pause_event = threading.Event()
        self._status_lock = threading.Lock()
        self._status: dict[str, Any] = self._load_persisted_state()

    def _log(self, msg: str) -> None:
        if self.log_stderr:
            ts = time.strftime("%H:%M:%S")
            print(f"[{ts}] {msg}", file=sys.stderr, flush=True)

    def _load_persisted_state(self) -> dict[str, Any]:
        base = {
            "worker_id": self.worker_id,
            "host_id": self.host_id,
            "study_id": self.study.study_id,
            "state": "idle",
            "current_task": None,
            "current_stage": None,
            "progress_pct": 0.0,
            "stage_note": "",
            "ineligible_reason": None,
            "tasks_completed": 0,
            "accepted_receipts": [],
            "last_error": None,
            "limits": self.limits.to_dict(),
        }
        if self.state_file.exists():
            try:
                saved = json.loads(self.state_file.read_text(encoding="utf-8"))
                # Only restore prior counters when resuming the same study.
                if saved.get("study_id") == self.study.study_id:
                    base.update(saved)
                    base["limits"] = self.limits.to_dict()
            except Exception:
                pass
        return base

    def _save_state(self) -> None:
        tmp = self.state_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._status, indent=2) + "\n", encoding="utf-8")
        tmp.replace(self.state_file)

    def _update_status(self, **kwargs: Any) -> None:
        with self._status_lock:
            self._status.update(kwargs)
            self._save_state()

    def get_status(self) -> dict[str, Any]:
        with self._status_lock:
            return dict(self._status)

    def update_limits(self, limits: ResourceLimits) -> None:
        self.limits = limits
        self.cache.set_max_bytes(int(limits.disk_gb * (1024**3)))
        apply_runtime_limits(limits)
        self._update_status(limits=limits.to_dict())

    def pause(self) -> None:
        self._pause_event.set()
        self._update_status(state="paused")

    def resume(self) -> None:
        self._pause_event.clear()
        self._update_status(state="idle")

    def stop(self) -> None:
        self._stop_event.set()

    def _tracker_url(self) -> str:
        if self._active_tracker:
            return self._active_tracker
        return self.study.routing.trackers[0].rstrip("/")

    def _signed_post(self, client: httpx.Client, path: str, body_obj: dict[str, Any]) -> httpx.Response:
        raw = json.dumps(body_obj, separators=(",", ":"), allow_nan=False).encode("utf-8")
        headers = sign_worker_request(self.keypair, "POST", path, raw)
        headers["Content-Type"] = "application/json"
        return client.post(f"{self._tracker_url()}{path}", content=raw, headers=headers)

    def _select_tracker(self, client: httpx.Client) -> str:
        """Select the first reachable tracker from study.routing.trackers (announce-list failover)."""
        if self._active_tracker:
            try:
                r = client.get(f"{self._active_tracker}/health", timeout=5.0)
                if r.status_code == 200:
                    return self._active_tracker
            except Exception:
                self._active_tracker = None
        for url in self.study.routing.trackers:
            clean = url.rstrip("/")
            try:
                r = client.get(f"{clean}/health", timeout=5.0)
                if r.status_code == 200:
                    self._active_tracker = clean
                    return clean
            except Exception:
                continue
        return self.study.routing.trackers[0].rstrip("/")

    def _ensure_tokenizer(self) -> tuple[Path | None, Any | None]:
        """Fetch and verify pinned tokenizer files; retry on transient failures and fail closed for real models."""
        if self._tokenizer is not None:
            return self._tokenizer_dir, self._tokenizer
        tok_dir = self.cache.ensure_tokenizer_dir(
            self.study,
            local_source_dir=self.local_source_dir,
            hf_token=self.hf_token,
            ca_cert=self.ca_cert,
        )
        tok = load_local_tokenizer(tok_dir)
        if tok is None and not (
            self.study.spec.model.allow_synthetic_tokenizer or self.study.spec.model.revision in ("local", "local-gguf")
        ):
            raise RuntimeError(f"failed to load verified tokenizer for {self.study.spec.model.repo}")
        self._tokenizer_dir = tok_dir
        self._tokenizer = tok
        return self._tokenizer_dir, self._tokenizer

    def _choose_device(self) -> str:
        if self.device_override:
            return self.device_override
        if self.limits.gpu_vram_gb > 0 and self.capabilities["gpu"]["available"]:
            return "cuda:0"
        return "cpu"

    def _validate_assignment(self, assignment: dict[str, Any]) -> tuple[list[str], dict[str, Any]]:
        """Validate coordinator assignment strictly against the signed .oblit study spec (no unsigned prompts/layers)."""
        if assignment.get("study_id") != self.study.study_id:
            raise FatalWorkerError("coordinator assigned task for a different study_id")
        task_id = str(assignment["task_id"])
        stage = str(assignment["stage"])
        payload = assignment.get("payload") or {}

        expected = self._expected_dag.get(task_id)
        if expected is None and self.study.spec.workflow.kind == "bayesian":
            # Dynamically spawned Bayesian wave task: verify trial_index and KERNEL_SPACE bounds, then rebuild locally.
            bcfg = self.study.spec.workflow.bayesian_config or {"n_trials": 8, "wave_size": 4, "kl_budget": 0.5, "seed": 42}
            n_trials = max(2, int(bcfg.get("n_trials", 8)))
            t_idx = payload.get("trial_index")
            w_idx = payload.get("wave_index")
            kp = payload.get("kernel_params")
            if not isinstance(t_idx, int) or not (0 <= t_idx < n_trials):
                raise FatalWorkerError(f"invalid Bayesian trial_index {t_idx!r} for {task_id}")
            if not isinstance(w_idx, int) or w_idx < 0:
                raise FatalWorkerError(f"invalid Bayesian wave_index {w_idx!r}")
            if not isinstance(kp, dict) or set(kp.keys()) != set(KERNEL_SPACE.keys()):
                raise FatalWorkerError(f"invalid Bayesian kernel_params keys for {task_id}")
            for k_name, (lo, hi) in KERNEL_SPACE.items():
                v = float(kp[k_name])
                if not (lo - 1e-6 <= v <= hi + 1e-6):
                    raise FatalWorkerError(f"Bayesian param {k_name}={v} outside [{lo}, {hi}]")
            sel_spec = self._expected_dag["bayesian_select"]
            stock_ids = {int(k): v for k, v in sel_spec.payload["stock_terminal_ids"].items()}
            rebuilt, _, _ = build_bayesian_trial_tasks(
                self.study,
                trial_index=t_idx,
                wave_index=w_idx,
                kernel_params={k: float(kp[k]) for k in KERNEL_SPACE},
                distill_task_id=sel_spec.payload["distill_task"],
                stock_terminal_ids=stock_ids,
            )
            rebuilt_map = {t.task_id: t for t in rebuilt}
            expected = rebuilt_map.get(task_id)

        if expected is None:
            raise FatalWorkerError(f"coordinator assigned unknown task {task_id!r} not in signed study DAG")
        if stage != expected.stage:
            raise FatalWorkerError(f"stage mismatch for {task_id}: got {stage!r}, expected {expected.stage!r}")
        if list(assignment.get("shards") or []) != list(expected.shards):
            raise FatalWorkerError(f"shard list mismatch for {task_id}")

        # Always verify prompts, layers, method, overrides, and ablation_spec against signed study.
        if "prompts" in expected.payload and payload.get("prompts") != expected.payload["prompts"]:
            raise FatalWorkerError(f"coordinator altered prompts for {task_id}")
        for key in ("first_layer", "end_layer", "method", "method_overrides", "ablation_spec", "distill_task", "predecessor_task", "stock_eval_task", "edit_task"):
            if key in expected.payload and payload.get(key) != expected.payload[key]:
                raise FatalWorkerError(f"coordinator altered {key!r} for {task_id}")

        # For bayesian dynamic metadata (bayesian_select/export/reload), allow extended trial maps only when all IDs are bounded trial_k.
        if self.study.spec.workflow.kind == "bayesian" and stage in ("bayesian_select", "export", "reload_verify"):
            bcfg = self.study.spec.workflow.bayesian_config or {"n_trials": 8}
            n_trials = max(2, int(bcfg.get("n_trials", 8)))
            valid_trials = {f"trial_{i}" for i in range(n_trials)}
            for map_key in ("eval_tasks", "edit_tasks", "trial_params"):
                if map_key in payload and isinstance(payload[map_key], dict):
                    if not set(payload[map_key].keys()).issubset(valid_trials):
                        raise FatalWorkerError(f"unexpected Bayesian trial keys in {task_id}.{map_key}")
            safe_payload = dict(expected.payload)
            for dyn_key in ("waves_spawned", "trials_spawned", "trial_params", "eval_tasks", "edit_tasks"):
                if dyn_key in payload:
                    safe_payload[dyn_key] = payload[dyn_key]
            return list(expected.shards), safe_payload

        # Use the locally reconstructed signed TaskSpec payload directly (zero trust in coordinator payload fields).
        return list(expected.shards), dict(expected.payload)

    def register(self, client: httpx.Client) -> None:
        # Preserve last_error across reconnects so GUI & CLI diagnostics remain visible.
        self._update_status(state="joining")
        self._select_tracker(client)
        resp = self._signed_post(
            client,
            "/v1/workers/register",
            {
                "pubkey": self.keypair.public_hex,
                "host_id": self.host_id,
                "display_name": self.display_name,
                "capabilities": self._remote_capabilities,
                "limits": self.limits.to_dict(),
            },
        )
        if resp.status_code in (401, 403):
            raise FatalWorkerError(f"worker registration rejected ({resp.status_code}): {resp.text[:200]}")
        resp.raise_for_status()
        self._log(f"registered worker={self.worker_id[:16]} device={self._choose_device()} tracker={self._tracker_url()}")

    def run_once(self, client: httpx.Client) -> dict[str, Any] | None:
        """Poll for one assignment, validate against signed study, execute, upload signed blob, and submit receipt."""
        apply_runtime_limits(self.limits)
        poll = self._signed_post(
            client,
            "/v1/workers/poll",
            {
                "study_id": self.study.study_id,
                "worker_id": self.worker_id,
                "limits": self.limits.to_dict(),
                "cached_shards": self.cache.list_cached_filenames(self.study),
            },
        )
        if poll.status_code in (401, 403):
            raise FatalWorkerError(f"worker poll rejected ({poll.status_code}): {poll.text[:200]}")
        poll.raise_for_status()
        poll_data = poll.json()
        assignment = poll_data.get("assignment")
        ineligible_reason = poll_data.get("ineligible_reason")
        if assignment is None:
            note = ineligible_reason or "waiting for work"
            self._update_status(
                state="idle",
                current_task=None,
                current_stage=None,
                progress_pct=0.0,
                stage_note=note,
                ineligible_reason=ineligible_reason,
            )
            if ineligible_reason:
                self._log(f"idle: {ineligible_reason}")
            return None

        lease_id = assignment["lease_id"]
        task_id = assignment["task_id"]
        stage = assignment["stage"]
        self._update_status(
            state="computing",
            current_task=task_id,
            current_stage=stage,
            progress_pct=1.0,
            stage_note="starting",
            ineligible_reason=None,
        )
        self._log(f"claimed {task_id} ({stage})")

        hb_stop = threading.Event()
        hb_progress = {"pct": 1.0, "note": "starting"}

        def _hb_loop() -> None:
            with httpx.Client(timeout=15.0, verify=build_ssl_context(self.ca_cert)) as hb_client:
                while not hb_stop.wait(self.heartbeat_interval_s):
                    try:
                        hb_path = f"/v1/leases/{lease_id}/heartbeat"
                        hb_body = json.dumps(
                            {"progress_pct": hb_progress["pct"], "stage_note": hb_progress["note"]},
                            separators=(",", ":"),
                        ).encode("utf-8")
                        hdrs = sign_worker_request(self.keypair, "POST", hb_path, hb_body)
                        hdrs["Content-Type"] = "application/json"
                        hb_client.post(f"{self._tracker_url()}{hb_path}", content=hb_body, headers=hdrs)
                    except Exception:
                        pass

        def _progress(pct: float, note: str) -> None:
            hb_progress["pct"] = pct
            hb_progress["note"] = note
            self._update_status(progress_pct=pct, stage_note=note)

        hb_thread = threading.Thread(target=_hb_loop, daemon=True)
        hb_thread.start()
        try:
            safe_shards, safe_payload = self._validate_assignment(assignment)
            output_bytes, metrics = self._execute_assignment(client, assignment, safe_shards, safe_payload, _progress)
            _progress(96.0, "uploading output")
            self._update_status(state="uploading")

            # Compute output digest locally so worker never blindly signs a server-returned digest.
            output_digest = sha256_bytes(output_bytes)
            up_headers = sign_worker_request(
                self.keypair,
                "PUT",
                "/v1/blobs",
                b"",
                extra={"X-Oblit-Lease-Id": lease_id, "X-Oblit-Content-Sha256": output_digest},
            )
            up = client.put(f"{self._tracker_url()}/v1/blobs", content=output_bytes, headers=up_headers)
            up.raise_for_status()
            if up.json().get("digest") != output_digest:
                raise RuntimeError("coordinator returned mismatched output blob digest")

            signed_payload = {
                "study_id": self.study.study_id,
                "task_id": task_id,
                "output_digest": output_digest,
                "metrics": metrics,
            }
            sig = self.keypair.sign_object(RECEIPT_SIG_DOMAIN, signed_payload)
            sub = client.post(
                f"{self._tracker_url()}/v1/leases/{lease_id}/submit",
                json={
                    "worker_pubkey": self.keypair.public_hex,
                    "output_digest": output_digest,
                    "metrics": metrics,
                    "signature": sig,
                },
            )
            sub.raise_for_status()
            receipt = sub.json()
            with self._status_lock:
                self._status["tasks_completed"] += 1
                self._status["accepted_receipts"].append(
                    {"task_id": task_id, "receipt_id": receipt["receipt_id"], "output_digest": output_digest, "settled": receipt["settled"]}
                )
                self._status["state"] = "idle"
                self._status["current_task"] = None
                self._status["progress_pct"] = 100.0
                self._status["stage_note"] = f"completed {task_id}"
                self._status["last_error"] = None
                self._save_state()
            self._log(f"submitted {task_id} settled={receipt['settled']}")
            return receipt
        except Exception as exc:
            self._log(f"error on {task_id}: {exc}")
            try:
                self._signed_post(client, f"/v1/leases/{lease_id}/release", {"reason": str(exc)[:200]})
            except Exception:
                pass
            try:
                self._update_status(state="error", last_error=str(exc), current_task=None)
            except Exception:
                pass
            raise
        finally:
            hb_stop.set()
            hb_thread.join(timeout=2.0)

    def _download_blob(self, client: httpx.Client, digest: str) -> bytes:
        buf = bytearray()
        with client.stream("GET", f"{self._tracker_url()}/v1/blobs/{digest}") as resp:
            resp.raise_for_status()
            cl = resp.headers.get("content-length")
            if cl and int(cl) > self.max_blob_bytes:
                raise ValueError(f"blob {digest} Content-Length {cl} exceeds limit {self.max_blob_bytes}")
            for chunk in resp.iter_bytes(chunk_size=1 << 20):
                buf.extend(chunk)
                if len(buf) > self.max_blob_bytes:
                    raise ValueError(f"blob {digest} exceeded max size {self.max_blob_bytes}")
        raw = bytes(buf)
        if sha256_bytes(raw) != digest:
            raise ValueError(f"downloaded blob SHA-256 mismatch for {digest}")
        return raw

    def _fetch_shards(self, filenames: list[str], progress_cb) -> list[Path]:
        self._update_status(state="fetching_shards", stage_note=f"fetching {len(filenames)} shard(s)")
        self.cache.check_task_disk_fit(self.study, filenames)
        paths: list[Path] = []
        protected: set[Path] = set()
        for idx, fn in enumerate(filenames):
            p = self.cache.ensure_shard(
                self.study,
                fn,
                local_source_dir=self.local_source_dir,
                hf_token=self.hf_token,
                protected=protected,
                ca_cert=self.ca_cert,
            )
            protected.add(p)
            paths.append(p)
            progress_cb(round(((idx + 1) / max(1, len(filenames))) * 15.0, 1), f"shard {fn} verified")
        self._update_status(state="computing")
        return paths

    def _execute_assignment(
        self,
        client: httpx.Client,
        assignment: dict[str, Any],
        shards: list[str],
        payload: dict[str, Any],
        progress_cb,
    ) -> tuple[bytes, dict[str, Any]]:
        stage = assignment["stage"]
        deps = assignment["dependency_outputs"]
        device = self._choose_device()
        pacer = ComputePacer(self.limits.gpu_compute_pct)

        if stage in ("probe", "concept_probe"):
            shard_paths = self._fetch_shards(shards, progress_cb)
            _, tokenizer = self._ensure_tokenizer()
            pred_id = payload.get("predecessor_task")
            pred_blob = self._download_blob(client, deps[pred_id]["blob_digest"]) if pred_id else None
            return run_probe_partition(
                self.study,
                shard_paths,
                payload,
                pred_blob,
                tokenizer=tokenizer,
                device=device,
                pacer=pacer,
                progress_cb=progress_cb,
            )

        if stage == "distill":
            probe_blobs = {tid: self._download_blob(client, deps[tid]["blob_digest"]) for tid in payload["probe_tasks"]}
            return run_distill(self.study, payload, probe_blobs)

        if stage == "concept_extract":
            probe_blobs = {tid: self._download_blob(client, deps[tid]["blob_digest"]) for tid in payload["probe_tasks"]}
            return run_concept_extract(self.study, payload, probe_blobs)

        if stage == "ablation_sweep":
            shard_paths = self._fetch_shards(shards, progress_cb)
            _, tokenizer = self._ensure_tokenizer()
            pred_id = payload.get("predecessor_task")
            stock_id = payload.get("stock_eval_task")
            pred_blob = self._download_blob(client, deps[pred_id]["blob_digest"]) if pred_id else None
            stock_blob = self._download_blob(client, deps[stock_id]["blob_digest"]) if stock_id and stock_id in deps else None
            return run_ablation_partition(
                self.study,
                shard_paths,
                payload,
                predecessor_blob=pred_blob,
                stock_logits_blob=stock_blob,
                tokenizer=tokenizer,
                device=device,
                pacer=pacer,
            )

        if stage == "ablation_summarize":
            dep_metrics = {tid: info["metrics"] for tid, info in deps.items()}
            return run_ablation_summarize(payload, dep_metrics)

        if stage == "edit":
            shard_paths = self._fetch_shards(shards, progress_cb)
            distill_blob = self._download_blob(client, deps[payload["distill_task"]]["blob_digest"])
            return run_edit_partition(self.study, shard_paths, payload, distill_blob, progress_cb=progress_cb)

        if stage == "evaluate":
            shard_paths = self._fetch_shards(shards, progress_cb)
            _, tokenizer = self._ensure_tokenizer()
            edit_id = payload.get("edit_task")
            pred_id = payload.get("predecessor_task")
            stock_id = payload.get("stock_eval_task")
            edit_blob = self._download_blob(client, deps[edit_id]["blob_digest"]) if edit_id else None
            pred_blob = self._download_blob(client, deps[pred_id]["blob_digest"]) if pred_id else None
            stock_blob = self._download_blob(client, deps[stock_id]["blob_digest"]) if stock_id and stock_id in deps else None
            return run_eval_partition(
                self.study,
                shard_paths,
                payload,
                edit_blob=edit_blob,
                predecessor_blob=pred_blob,
                stock_logits_blob=stock_blob,
                tokenizer=tokenizer,
                device=device,
                pacer=pacer,
            )

        if stage == "tournament_select":
            dep_metrics = {tid: info["metrics"] for tid, info in deps.items()}
            return run_tournament_select(payload, dep_metrics)

        if stage == "bayesian_select":
            dep_metrics = {tid: info["metrics"] for tid, info in deps.items()}
            return run_bayesian_select(payload, dep_metrics)

        if stage == "export":
            select_id = payload.get("select_task")
            if select_id and select_id in deps:
                sel = json.loads(self._download_blob(client, deps[select_id]["blob_digest"]).decode("utf-8"))
                winner = str(sel["winner"])
            else:
                winner = str(payload["default_method"])
            validate_safe_identifier(winner, "winner")
            if winner not in payload["edit_tasks"]:
                raise FatalWorkerError(f"winner {winner!r} is not defined in signed study edit_tasks")
            edit_task_ids = payload["edit_tasks"][winner]
            edit_blobs = []
            if all(tid in deps for tid in edit_task_ids):
                edit_blobs = [self._download_blob(client, deps[tid]["blob_digest"]) for tid in edit_task_ids]
            else:
                for tid in edit_task_ids:
                    t_resp = client.get(f"{self._tracker_url()}/v1/studies/{self.study.study_id}/tasks/{tid}")
                    t_resp.raise_for_status()
                    edit_blobs.append(self._download_blob(client, t_resp.json()["canonical_blob_digest"]))
            shard_list = self._fetch_shards(shards, progress_cb)
            shard_map = {fn: p for fn, p in zip(shards, shard_list)}
            tok_dir, _ = self._ensure_tokenizer()
            self.export_root.mkdir(parents=True, exist_ok=True)
            export_dir = safe_join(self.export_root, f"{self.study.study_id[7:19]}-{winner}")
            return run_export(self.study, shard_map, edit_blobs, export_dir, winner, tokenizer_dir=tok_dir)

        if stage == "reload_verify":
            exp_blob = self._download_blob(client, deps[payload["export_task"]]["blob_digest"])
            exp_manifest = json.loads(exp_blob.decode("utf-8"))
            _, tokenizer = self._ensure_tokenizer()
            pred_id = payload.get("predecessor_task")
            pred_blob = self._download_blob(client, deps[pred_id]["blob_digest"]) if pred_id else None
            winner = validate_safe_identifier(str(exp_manifest["winner_method"]), "winner_method")
            eval_list = payload.get("eval_tasks", {}).get(winner, [])
            is_terminal = int(payload["end_layer"]) == self.study.spec.model.num_hidden_layers

            ref_blob = None
            if is_terminal and eval_list:
                ref_tid = eval_list[0]
                if ref_tid in deps and deps[ref_tid].get("blob_digest"):
                    ref_blob = self._download_blob(client, deps[ref_tid]["blob_digest"])
                else:
                    t_resp = client.get(f"{self._tracker_url()}/v1/studies/{self.study.study_id}/tasks/{ref_tid}")
                    t_resp.raise_for_status()
                    dig = t_resp.json().get("canonical_blob_digest")
                    if not dig:
                        raise RuntimeError(f"reference eval task {ref_tid} has no verified output yet")
                    ref_blob = self._download_blob(client, dig)

            fallback_shards = None
            fallback_edits = None
            all_shard_paths = None
            all_edit_blobs = None
            subdir = exp_manifest.get("export_subdir")
            exp_dir = safe_join(self.export_root, str(subdir)) if subdir else None
            has_local_export = exp_dir is not None and exp_dir.is_dir() and all((exp_dir / fn).is_file() for fn in shards)
            if not has_local_export:
                fallback_shards = self._fetch_shards(shards, progress_cb)
                edit_tid = f"edit:{winner}:p{assignment['partition_index']}"
                et_resp = client.get(f"{self._tracker_url()}/v1/studies/{self.study.study_id}/tasks/{edit_tid}")
                et_resp.raise_for_status()
                edig = et_resp.json().get("canonical_blob_digest")
                if not edig:
                    raise RuntimeError(f"missing verified edit blob for {edit_tid}")
                fallback_edits = [self._download_blob(client, edig)]
                if is_terminal and int(self.study.spec.workflow.eval_generate_tokens) > 0:
                    all_names = [s.filename for s in self.study.spec.model.shards]
                    all_paths = self._fetch_shards(all_names, progress_cb)
                    all_shard_paths = {fn: p for fn, p in zip(all_names, all_paths)}
                    all_edit_blobs = []
                    for part in self.study.spec.model.partitions:
                        et_p = client.get(f"{self._tracker_url()}/v1/studies/{self.study.study_id}/tasks/edit:{winner}:p{part.index}")
                        et_p.raise_for_status()
                        all_edit_blobs.append(self._download_blob(client, et_p.json()["canonical_blob_digest"]))
            return run_reload_verify(
                self.study,
                exp_manifest,
                payload,
                pred_blob,
                ref_blob,
                export_root=self.export_root,
                tokenizer=tokenizer,
                fallback_shard_paths=fallback_shards,
                fallback_edit_blobs=fallback_edits,
                all_shard_paths=all_shard_paths,
                all_edit_blobs=all_edit_blobs,
                device=device,
                pacer=pacer,
            )

        raise ValueError(f"unsupported stage: {stage}")

    def run_until_complete(self, *, max_idle_polls: int | None = None) -> dict[str, Any]:
        """Run continuously until study completes/fails, stop() is called, or max_idle_polls reached."""
        idle_polls = 0
        backoff = self.poll_interval_s
        ssl_verify = build_ssl_context(self.ca_cert)
        with httpx.Client(timeout=httpx.Timeout(30.0, read=120.0), verify=ssl_verify) as client:
            registered = False
            while not self._stop_event.is_set():
                if self._pause_event.is_set():
                    time.sleep(0.5)
                    continue
                if not registered:
                    try:
                        self.register(client)
                        registered = True
                        backoff = self.poll_interval_s
                    except FatalWorkerError as exc:
                        self._update_status(state="error", last_error=str(exc))
                        self._log(f"fatal: {exc}")
                        raise
                    except Exception as exc:
                        self._update_status(state="error", last_error=str(exc))
                        self._log(f"register retry in {backoff:.1f}s: {exc}")
                        time.sleep(backoff)
                        backoff = min(30.0, backoff * 2.0)
                        continue
                try:
                    res = self.run_once(client)
                    backoff = self.poll_interval_s
                except (FatalWorkerError, OSError) as exc:
                    if isinstance(exc, OSError) and "disk_gb limit exceeded" in str(exc):
                        self._log(f"fatal: {exc}")
                        raise
                    if isinstance(exc, FatalWorkerError):
                        self._log(f"fatal: {exc}")
                        raise
                    self._active_tracker = None
                    registered = False
                    self._log(f"transient error ({exc}); retrying in {backoff:.1f}s")
                    time.sleep(backoff)
                    backoff = min(30.0, backoff * 2.0)
                    continue
                except Exception as exc:
                    self._active_tracker = None
                    registered = False
                    self._log(f"retrying in {backoff:.1f}s after error: {exc}")
                    time.sleep(backoff)
                    backoff = min(30.0, backoff * 2.0)
                    continue

                if res is not None:
                    idle_polls = 0
                    continue
                try:
                    st_resp = client.get(f"{self._tracker_url()}/v1/studies/{self.study.study_id}/status")
                    st_resp.raise_for_status()
                    st = st_resp.json()
                except Exception as exc:
                    self._update_status(last_error=str(exc))
                    self._log(f"status check failed ({exc}); retrying in {backoff:.1f}s")
                    time.sleep(backoff)
                    backoff = min(30.0, backoff * 2.0)
                    continue

                if st.get("status") == "completed":
                    self._update_status(state="idle", stage_note="study completed")
                    self._log(f"study completed ({st.get('verified_tasks')}/{st.get('total_tasks')} verified)")
                    return st
                if st.get("status") == "failed":
                    reason = st.get("status_reason") or "study failed"
                    self._update_status(state="error", last_error=reason, stage_note=reason)
                    self._log(f"study failed: {reason}")
                    return st
                idle_polls += 1
                if max_idle_polls is not None and idle_polls >= max_idle_polls:
                    return st
                time.sleep(self.poll_interval_s)
        return self.get_status()


def run_worker_from_file(oblit_path: Path, **kwargs: Any) -> dict[str, Any]:
    """Convenience entrypoint: verify .oblit file and run worker until completion."""
    study = load_oblit(oblit_path)
    worker = SwarmWorker(study, **kwargs)
    return worker.run_until_complete()
