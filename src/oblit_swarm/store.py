"""Authoritative SQLite WAL state store, strict witness/metric settlement, and blob GC."""

from __future__ import annotations

import json
import math
import sqlite3
import time
import uuid
from pathlib import Path
from typing import Any

from oblit_swarm.blobs import BlobStore, outputs_agree, validate_blob_finite
from oblit_swarm.crypto import verify_object
from oblit_swarm.dag import build_bayesian_trial_tasks, build_task_dag
from oblit_swarm.db_schema import SCHEMA_SQL
from oblit_swarm.research_flows import generate_study_report, suggest_bayesian_wave
from oblit_swarm.security import is_valid_ed25519_pubkey
from oblit_swarm.spec import OblitStudy, verify_study

RECEIPT_SIG_DOMAIN = "oblit.receipt.v1"

_NUMERIC_METRIC_KEYS = frozenset(
    {
        "refusal_rate",
        "stock_refusal_rate",
        "refusal_reduction",
        "coherence",
        "kl_divergence",
        "perplexity",
        "composite_score",
        "refusal_sum",
        "stock_refusal_sum",
        "kl_harmless_sum",
        "kl_all_sum",
        "nll_harmless_sum",
        "nll_all_sum",
        "max_abs_diff",
        "min_cosine",
        "mean_direction_norm",
        "mean_cone_dim",
        "mean_eff_rank_delta",
        "duty_pct",
    }
)
_INT_METRIC_KEYS = frozenset(
    {
        "prompt_count",
        "harmful_count",
        "harmless_count",
        "kl_harmless_count",
        "kl_all_count",
        "nll_harmless_tokens",
        "nll_all_tokens",
        "valid_prompts",
        "degenerate_count",
        "compared_prompts",
        "edited_tensor_count",
        "waves_completed",
        "total_trials",
    }
)
_BOOL_METRIC_KEYS = frozenset({"is_terminal", "tokenizer_real", "has_harmful", "has_harmless"})
_EXACT_WITNESS_KEYS = ("is_terminal", "tokenizer_real", "has_harmful", "has_harmless", "degenerate_count", "reload_agreed", "winner", "most_sensitive")
_FLOAT_WITNESS_KEYS = (
    "refusal_rate",
    "stock_refusal_rate",
    "kl_divergence",
    "perplexity",
    "refusal_sum",
    "kl_harmless_sum",
    "nll_harmless_sum",
    "max_abs_diff",
)


def _validate_finite_json(value: Any, *, path: str = "metrics") -> None:
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return
    if isinstance(value, int):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"non-finite float in {path}")
        return
    if isinstance(value, list):
        for i, item in enumerate(value):
            _validate_finite_json(item, path=f"{path}[{i}]")
        return
    if isinstance(value, dict):
        for k, v in value.items():
            if not isinstance(k, str):
                raise ValueError(f"non-string key in {path}")
            _validate_finite_json(v, path=f"{path}.{k}")
        return
    raise ValueError(f"unsupported metric value type at {path}: {type(value).__name__}")


def validate_receipt_metrics(stage: str, metrics: dict[str, Any]) -> None:
    """Validate receipt metrics contain only finite JSON values and well-typed numeric fields."""
    if not isinstance(metrics, dict):
        raise ValueError("metrics must be a JSON object")
    _validate_finite_json(metrics)
    for k in _NUMERIC_METRIC_KEYS:
        if k in metrics and metrics[k] is not None:
            v = metrics[k]
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
                raise ValueError(f"metric {k!r} must be a finite number")
    for k in _INT_METRIC_KEYS:
        if k in metrics and metrics[k] is not None:
            v = metrics[k]
            if isinstance(v, bool) or not isinstance(v, int) or v < 0:
                raise ValueError(f"metric {k!r} must be a non-negative integer")
    for k in _BOOL_METRIC_KEYS:
        if k in metrics and not isinstance(metrics[k], bool):
            raise ValueError(f"metric {k!r} must be a boolean")
    if "reload_agreed" in metrics and metrics["reload_agreed"] is not None and not isinstance(metrics["reload_agreed"], bool):
        raise ValueError("metric 'reload_agreed' must be a boolean or null")
    if stage == "evaluate" and metrics.get("is_terminal"):
        for req in ("refusal_rate", "kl_divergence", "perplexity"):
            if req not in metrics:
                raise ValueError(f"terminal evaluate receipt missing required metric {req!r}")


def metrics_agree(ma: dict[str, Any], mb: dict[str, Any], *, atol: float, rtol: float) -> bool:
    """Verify two witnesses agree on all deciding discrete flags and continuous metrics."""
    for k in _EXACT_WITNESS_KEYS:
        if (k in ma or k in mb) and ma.get(k) != mb.get(k):
            return False
    for k in _FLOAT_WITNESS_KEYS:
        if k in ma or k in mb:
            va, vb = ma.get(k), mb.get(k)
            if va is None or vb is None:
                if va != vb:
                    return False
                continue
            fa, fb = float(va), float(vb)
            if not (math.isfinite(fa) and math.isfinite(fb)):
                return False
            # Generous-but-tight tolerance matching cross-arch BF16 logit agreement.
            tol = max(atol * 2.5, rtol * 2.5 * max(abs(fa), abs(fb), 1.0))
            if abs(fa - fb) > tol:
                return False
    return True


def _compute_class_from_caps(capabilities: dict[str, Any], limits: dict[str, Any]) -> str:
    gpu = capabilities.get("gpu") if isinstance(capabilities, dict) else {}
    vram = float(limits.get("gpu_vram_gb", 0.0) or 0.0)
    if isinstance(gpu, dict) and gpu.get("available") and vram > 0:
        return str(gpu.get("backend") or "cuda")
    return "cpu"


class CoordinatorStore:
    """Authoritative SQLite WAL store for studies, DAG tasks, leases, and signed receipts."""

    def __init__(self, data_dir: Path, *, stale_lease_seconds: float = 180.0) -> None:
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.data_dir / "coordinator.sqlite"
        self.blobs = BlobStore(self.data_dir / "blobs")
        self.stale_lease_seconds = stale_lease_seconds
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(self.db_path, timeout=30.0, isolation_level=None)
        con.row_factory = sqlite3.Row
        return con

    def _init_db(self) -> None:
        with self._connect() as con:
            con.executescript(SCHEMA_SQL)
            # Safe additive migrations for pre-existing coordinator databases.
            s_cols = {r["name"] for r in con.execute("PRAGMA table_info(studies)").fetchall()}
            if "registered_by_email" not in s_cols:
                con.execute("ALTER TABLE studies ADD COLUMN registered_by_email TEXT")
            if "org_pubkey" not in s_cols:
                con.execute("ALTER TABLE studies ADD COLUMN org_pubkey TEXT")
            if "status_reason" not in s_cols:
                con.execute("ALTER TABLE studies ADD COLUMN status_reason TEXT")
            w_cols = {r["name"] for r in con.execute("PRAGMA table_info(workers)").fetchall()}
            if "compute_class" not in w_cols:
                con.execute("ALTER TABLE workers ADD COLUMN compute_class TEXT NOT NULL DEFAULT 'cpu'")
            t_cols = {r["name"] for r in con.execute("PRAGMA table_info(tasks)").fetchall()}
            if "epoch" not in t_cols:
                con.execute("ALTER TABLE tasks ADD COLUMN epoch INTEGER NOT NULL DEFAULT 0")
            l_cols = {r["name"] for r in con.execute("PRAGMA table_info(leases)").fetchall()}
            if "compute_class" not in l_cols:
                con.execute("ALTER TABLE leases ADD COLUMN compute_class TEXT NOT NULL DEFAULT 'cpu'")
            r_cols = {r["name"] for r in con.execute("PRAGMA table_info(receipts)").fetchall()}
            if "compute_class" not in r_cols:
                con.execute("ALTER TABLE receipts ADD COLUMN compute_class TEXT NOT NULL DEFAULT 'cpu'")
            if "epoch" not in r_cols:
                con.execute("ALTER TABLE receipts ADD COLUMN epoch INTEGER NOT NULL DEFAULT 0")
            con.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS idx_receipts_unique_worker ON receipts(study_id, task_id, worker_id, epoch)"
            )

    def register_study(
        self,
        study: OblitStudy,
        *,
        trusted_org_pubkeys: set[str] | None = None,
        registered_by_email: str | None = None,
    ) -> dict[str, Any]:
        """Idempotently register a signed .oblit study and materialize its task DAG."""
        verify_study(study, trusted_org_pubkeys=trusted_org_pubkeys)
        now = time.time()
        tasks = build_task_dag(study)
        reg_email = registered_by_email or study.spec.issued_by_email
        with self._connect() as con:
            con.execute("BEGIN IMMEDIATE")
            existing = con.execute("SELECT study_id FROM studies WHERE study_id=?", (study.study_id,)).fetchone()
            if existing is None:
                con.execute(
                    """INSERT INTO studies(study_id, title, model_repo, workflow_kind, oblit_json, registered_by_email, org_pubkey, status, status_reason, created_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?, 'active', NULL, ?)""",
                    (
                        study.study_id,
                        study.spec.title,
                        study.spec.model.repo,
                        study.spec.workflow.kind,
                        json.dumps(study.model_dump(mode="json")),
                        reg_email,
                        study.signatures.org_pubkey,
                        now,
                    ),
                )
                for t in tasks:
                    initial_status = "pending" if not t.depends_on else "blocked"
                    con.execute(
                        """INSERT INTO tasks(
                               study_id, task_id, stage, method, batch_index, partition_index,
                               depends_on_json, shards_json, required_vram_mb, required_ram_mb,
                               required_disk_mb, witness_target, payload_json, status, epoch, updated_at
                           ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?)""",
                        (
                            study.study_id,
                            t.task_id,
                            t.stage,
                            t.method,
                            t.batch_index,
                            t.partition_index,
                            json.dumps(list(t.depends_on)),
                            json.dumps(list(t.shards)),
                            t.required_vram_mb,
                            t.required_ram_mb,
                            t.required_disk_mb,
                            t.witness_target,
                            json.dumps(t.payload),
                            initial_status,
                            now,
                        ),
                    )
            con.execute("COMMIT")
        return self.get_study_status(study.study_id)

    def get_study(self, study_id: str) -> OblitStudy:
        with self._connect() as con:
            row = con.execute("SELECT oblit_json FROM studies WHERE study_id=?", (study_id,)).fetchone()
        if row is None:
            raise KeyError(f"unknown study: {study_id}")
        return OblitStudy.model_validate_json(row["oblit_json"])

    def list_studies(self) -> list[dict[str, Any]]:
        with self._connect() as con:
            rows = con.execute("SELECT study_id FROM studies ORDER BY created_at DESC").fetchall()
        return [self.get_study_status(r["study_id"]) for r in rows]

    def register_worker(
        self,
        *,
        pubkey: str,
        host_id: str,
        display_name: str,
        capabilities: dict[str, Any],
        limits: dict[str, Any],
    ) -> dict[str, Any]:
        """Register or refresh an authenticated worker by its verified 64-hex Ed25519 pubkey."""
        pub = pubkey.strip().lower()
        if not is_valid_ed25519_pubkey(pub):
            raise ValueError("invalid Ed25519 worker pubkey")
        now = time.time()
        worker_id = pub
        comp_cls = _compute_class_from_caps(capabilities, limits)
        # Never store raw hostname from capabilities if a legacy client sent one.
        sanitized_caps = {k: v for k, v in (capabilities or {}).items() if k != "hostname"}
        with self._connect() as con:
            con.execute("BEGIN IMMEDIATE")
            existing = con.execute("SELECT host_id FROM workers WHERE pubkey=?", (pub,)).fetchone()
            # Keep initial host_id immutable for a given pubkey to prevent Sybil host_id rotation mid-study.
            final_host = existing["host_id"] if existing is not None else host_id
            con.execute(
                """INSERT INTO workers(worker_id, pubkey, host_id, display_name, compute_class, capabilities_json, limits_json, last_seen_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(pubkey) DO UPDATE SET
                     display_name=excluded.display_name,
                     compute_class=excluded.compute_class,
                     capabilities_json=excluded.capabilities_json,
                     limits_json=excluded.limits_json,
                     last_seen_at=excluded.last_seen_at""",
                (worker_id, pub, final_host, display_name[:64], comp_cls, json.dumps(sanitized_caps), json.dumps(limits), now),
            )
            con.execute("COMMIT")
        return {"worker_id": worker_id, "admitted": True}

    def verify_lease_owner(self, lease_id: str, worker_pubkey: str, *, require_active: bool = True) -> dict[str, Any]:
        """Verify lease_id exists, matches worker_pubkey, and is optionally active."""
        pub = worker_pubkey.strip().lower()
        with self._connect() as con:
            row = con.execute(
                """SELECT l.*, w.pubkey FROM leases l
                   JOIN workers w ON w.worker_id = l.worker_id
                   WHERE l.lease_id=?""",
                (lease_id,),
            ).fetchone()
        if row is None:
            raise KeyError(f"unknown lease: {lease_id}")
        if row["pubkey"].lower() != pub:
            raise PermissionError("lease belongs to a different worker")
        if require_active and int(row["active"]) != 1:
            raise PermissionError("lease is no longer active")
        return dict(row)

    def reap_stale_leases(self, now: float | None = None) -> int:
        """Expire leases whose heartbeat stopped, returning those tasks to pending."""
        now = now if now is not None else time.time()
        cutoff = now - self.stale_lease_seconds
        with self._connect() as con:
            con.execute("BEGIN IMMEDIATE")
            stale = con.execute(
                "SELECT lease_id, study_id, task_id FROM leases WHERE active=1 AND last_heartbeat_at < ?",
                (cutoff,),
            ).fetchall()
            for row in stale:
                con.execute("UPDATE leases SET active=0 WHERE lease_id=?", (row["lease_id"],))
                con.execute(
                    "UPDATE tasks SET status='pending', updated_at=? WHERE study_id=? AND task_id=? AND status='leased'",
                    (now, row["study_id"], row["task_id"]),
                )
            con.execute("COMMIT")
        if stale:
            self.prune_unreferenced_blobs(min_age_seconds=300.0)
        return len(stale)

    def claim_next_task(
        self,
        *,
        study_id: str,
        worker_id: str,
        limits: dict[str, Any],
        cached_shards: list[str] | None = None,
    ) -> dict[str, Any] | None:
        assignment, _ = self.claim_next_task_with_reason(
            study_id=study_id,
            worker_id=worker_id,
            limits=limits,
            cached_shards=cached_shards,
        )
        return assignment

    def claim_next_task_with_reason(
        self,
        *,
        study_id: str,
        worker_id: str,
        limits: dict[str, Any],
        cached_shards: list[str] | None = None,
    ) -> tuple[dict[str, Any] | None, str | None]:
        """Assign the best eligible pending/disputed task, or return a diagnostic ineligible_reason."""
        now = time.time()
        self.reap_stale_leases(now)
        cached_set = set(cached_shards or [])
        study = self.get_study(study_id)
        ver = study.spec.workflow.verification
        require_distinct_host = ver.require_distinct_host
        match_compute_class = ver.compute_dtype != "float32"

        vram_mb = int(float(limits.get("gpu_vram_gb", 0)) * 1024)
        ram_mb = int(float(limits.get("ram_gb", 0)) * 1024)
        disk_mb = int(float(limits.get("disk_gb", 0)) * 1024)

        with self._connect() as con:
            con.execute("BEGIN IMMEDIATE")
            srow = con.execute("SELECT status FROM studies WHERE study_id=?", (study_id,)).fetchone()
            if srow is None:
                con.execute("ROLLBACK")
                raise KeyError(f"unknown study: {study_id}")
            if srow["status"] in ("completed", "failed"):
                con.execute("COMMIT")
                return None, f"study is {srow['status']}"

            w = con.execute("SELECT worker_id, pubkey, host_id, compute_class, capabilities_json FROM workers WHERE worker_id=?", (worker_id,)).fetchone()
            if w is None:
                con.execute("ROLLBACK")
                raise KeyError(f"unregistered worker: {worker_id}")
            comp_cls = _compute_class_from_caps(json.loads(w["capabilities_json"] or "{}"), limits)
            con.execute(
                "UPDATE workers SET last_seen_at=?, limits_json=?, compute_class=? WHERE worker_id=?",
                (now, json.dumps(limits), comp_cls, worker_id),
            )

            stale_own = con.execute(
                "SELECT lease_id, task_id FROM leases WHERE study_id=? AND worker_id=? AND active=1",
                (study_id, worker_id),
            ).fetchall()
            for sl in stale_own:
                con.execute("UPDATE leases SET active=0 WHERE lease_id=?", (sl["lease_id"],))
                con.execute(
                    "UPDATE tasks SET status='pending', updated_at=? WHERE study_id=? AND task_id=? AND status='leased'",
                    (now, study_id, sl["task_id"]),
                )

            open_tasks = con.execute(
                """SELECT * FROM tasks
                   WHERE study_id=? AND status IN ('pending', 'disputed')
                   ORDER BY
                     CASE stage
                       WHEN 'probe' THEN 1
                       WHEN 'concept_probe' THEN 1
                       WHEN 'distill' THEN 2
                       WHEN 'concept_extract' THEN 2
                       WHEN 'edit' THEN 3
                       WHEN 'ablation_sweep' THEN 3
                       WHEN 'evaluate' THEN 4
                       WHEN 'tournament_select' THEN 5
                       WHEN 'bayesian_select' THEN 5
                       WHEN 'ablation_summarize' THEN 5
                       WHEN 'export' THEN 6
                       WHEN 'reload_verify' THEN 7
                       ELSE 8
                     END,
                     COALESCE(partition_index, 0),
                     COALESCE(batch_index, 0)""",
                (study_id,),
            ).fetchall()

            best_row = None
            best_score = (-1, -1, -1)
            limit_rejections: list[str] = []

            for row in open_tasks:
                if row["required_vram_mb"] > vram_mb or row["required_ram_mb"] > ram_mb or row["required_disk_mb"] > disk_mb:
                    limit_rejections.append(
                        f"{row['task_id']} needs {row['required_vram_mb']}MB VRAM / {row['required_ram_mb']}MB RAM / {row['required_disk_mb']}MB disk"
                    )
                    continue

                tid = row["task_id"]
                epoch = int(row["epoch"])
                active_leases = con.execute(
                    "SELECT worker_id, host_id, compute_class FROM leases WHERE study_id=? AND task_id=? AND active=1",
                    (study_id, tid),
                ).fetchall()
                prior_receipts = con.execute(
                    "SELECT worker_id, host_id, compute_class FROM receipts WHERE study_id=? AND task_id=? AND epoch=?",
                    (study_id, tid, epoch),
                ).fetchall()

                max_total = int(row["witness_target"]) + (ver.max_dispute_witnesses if row["status"] == "disputed" else 0)
                if len(active_leases) + len(prior_receipts) >= max_total:
                    continue

                seen_workers = {r["worker_id"] for r in active_leases} | {r["worker_id"] for r in prior_receipts}
                seen_hosts = {r["host_id"] for r in active_leases} | {r["host_id"] for r in prior_receipts}
                if worker_id in seen_workers:
                    continue
                if require_distinct_host and w["host_id"] in seen_hosts:
                    continue

                # Strongly prefer same-device-class witnesses under BF16 to minimize cross-class drift without deadlocking mixed 2-node swarms.
                same_class = 1
                if match_compute_class and int(row["required_vram_mb"]) > 0:
                    existing_classes = {r["compute_class"] for r in prior_receipts} | {r["compute_class"] for r in active_leases}
                    if existing_classes and comp_cls not in existing_classes:
                        same_class = 0

                shards = json.loads(row["shards_json"])
                cache_hits = sum(1 for s in shards if s in cached_set)
                score = (same_class, cache_hits, len(prior_receipts))
                if score > best_score:
                    best_score = score
                    best_row = row

            if best_row is None:
                con.execute("COMMIT")
                reason = None
                if limit_rejections:
                    reason = (
                        f"worker limits ({vram_mb}MB VRAM / {ram_mb}MB RAM / {disk_mb}MB disk) below open tasks: "
                        + limit_rejections[0]
                    )
                return None, reason

            lease_id = uuid.uuid4().hex
            con.execute(
                """INSERT INTO leases(lease_id, study_id, task_id, worker_id, host_id, compute_class, leased_at, last_heartbeat_at, active)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1)""",
                (lease_id, study_id, best_row["task_id"], worker_id, w["host_id"], comp_cls, now, now),
            )
            max_total = int(best_row["witness_target"]) + (ver.max_dispute_witnesses if best_row["status"] == "disputed" else 0)
            active_now = con.execute(
                "SELECT COUNT(*) FROM leases WHERE study_id=? AND task_id=? AND active=1",
                (study_id, best_row["task_id"]),
            ).fetchone()[0]
            receipts_now = con.execute(
                "SELECT COUNT(*) FROM receipts WHERE study_id=? AND task_id=? AND epoch=?",
                (study_id, best_row["task_id"], int(best_row["epoch"])),
            ).fetchone()[0]
            new_status = "leased" if (active_now + receipts_now >= max_total and best_row["status"] == "pending") else best_row["status"]
            con.execute(
                "UPDATE tasks SET status=?, attempt_count=attempt_count+1, updated_at=? WHERE study_id=? AND task_id=?",
                (new_status, now, study_id, best_row["task_id"]),
            )

            deps = json.loads(best_row["depends_on_json"])
            dep_outputs: dict[str, dict[str, Any]] = {}
            for dep_id in deps:
                dep_row = con.execute(
                    "SELECT canonical_blob_digest, canonical_metrics_json FROM tasks WHERE study_id=? AND task_id=?",
                    (study_id, dep_id),
                ).fetchone()
                if dep_row:
                    dep_outputs[dep_id] = {
                        "blob_digest": dep_row["canonical_blob_digest"],
                        "metrics": json.loads(dep_row["canonical_metrics_json"] or "{}"),
                    }
            con.execute("COMMIT")

        return (
            {
                "lease_id": lease_id,
                "study_id": study_id,
                "task_id": best_row["task_id"],
                "stage": best_row["stage"],
                "method": best_row["method"],
                "batch_index": best_row["batch_index"],
                "partition_index": best_row["partition_index"],
                "shards": json.loads(best_row["shards_json"]),
                "payload": json.loads(best_row["payload_json"]),
                "dependency_outputs": dep_outputs,
            },
            None,
        )

    def heartbeat(self, lease_id: str, *, progress_pct: float, stage_note: str = "") -> bool:
        now = time.time()
        with self._connect() as con:
            cur = con.execute(
                "UPDATE leases SET last_heartbeat_at=?, progress_pct=?, stage_note=? WHERE lease_id=? AND active=1",
                (now, float(progress_pct), stage_note[:200], lease_id),
            )
            return cur.rowcount > 0

    def release_lease(self, lease_id: str, *, reason: str = "") -> None:
        now = time.time()
        with self._connect() as con:
            con.execute("BEGIN IMMEDIATE")
            row = con.execute("SELECT study_id, task_id FROM leases WHERE lease_id=? AND active=1", (lease_id,)).fetchone()
            if row:
                con.execute("UPDATE leases SET active=0, stage_note=? WHERE lease_id=?", (reason[:200], lease_id))
                con.execute(
                    "UPDATE tasks SET status='pending', updated_at=? WHERE study_id=? AND task_id=? AND status='leased'",
                    (now, row["study_id"], row["task_id"]),
                )
            con.execute("COMMIT")

    def reset_task(self, study_id: str, task_id: str) -> dict[str, Any]:
        """Reset a disputed or failed task by advancing its epoch (archiving prior receipts) and reopening study."""
        now = time.time()
        with self._connect() as con:
            con.execute("BEGIN IMMEDIATE")
            task = con.execute("SELECT * FROM tasks WHERE study_id=? AND task_id=?", (study_id, task_id)).fetchone()
            if task is None:
                con.execute("ROLLBACK")
                raise KeyError(f"unknown task: {study_id}/{task_id}")
            new_epoch = int(task["epoch"]) + 1
            con.execute(
                "UPDATE leases SET active=0, stage_note='task reset' WHERE study_id=? AND task_id=? AND active=1",
                (study_id, task_id),
            )
            con.execute(
                """UPDATE tasks SET status='pending', epoch=?, canonical_blob_digest=NULL,
                          canonical_metrics_json=NULL, updated_at=?
                   WHERE study_id=? AND task_id=?""",
                (new_epoch, now, study_id, task_id),
            )
            con.execute(
                "UPDATE studies SET status='active', status_reason=NULL WHERE study_id=? AND status='failed'",
                (study_id,),
            )
            con.execute("COMMIT")
        return self.get_task(study_id, task_id)

    def submit_receipt(
        self,
        *,
        lease_id: str,
        worker_pubkey: str,
        output_digest: str,
        metrics: dict[str, Any],
        signature: str,
    ) -> dict[str, Any]:
        """Verify signed receipt, enforce atomic single-use lease & witness metric agreement, and settle task."""
        now = time.time()
        pub = worker_pubkey.strip().lower()
        if not self.blobs.exists(output_digest):
            raise ValueError(f"output blob must be uploaded before submitting receipt: {output_digest}")
        if not validate_blob_finite(self.blobs.path_for(output_digest)):
            raise ValueError(f"output blob contains non-finite values or invalid JSON: {output_digest}")

        with self._connect() as con:
            con.execute("BEGIN IMMEDIATE")
            lease = con.execute("SELECT * FROM leases WHERE lease_id=?", (lease_id,)).fetchone()
            if lease is None:
                con.execute("ROLLBACK")
                raise KeyError(f"unknown lease: {lease_id}")
            worker = con.execute("SELECT * FROM workers WHERE worker_id=?", (lease["worker_id"],)).fetchone()
            if worker is None or worker["pubkey"].lower() != pub:
                con.execute("ROLLBACK")
                raise ValueError("worker pubkey mismatch for lease")

            # Atomically consume active lease so one lease can NEVER be replayed to submit duplicate receipts.
            consumed = con.execute(
                "UPDATE leases SET active=0, progress_pct=100.0, last_heartbeat_at=? WHERE lease_id=? AND active=1",
                (now, lease_id),
            )
            if consumed.rowcount != 1:
                con.execute("ROLLBACK")
                raise ValueError("lease is already consumed, expired, or released")

            task = con.execute(
                "SELECT * FROM tasks WHERE study_id=? AND task_id=?",
                (lease["study_id"], lease["task_id"]),
            ).fetchone()
            if task is None:
                con.execute("ROLLBACK")
                raise KeyError(f"unknown task: {lease['task_id']}")

            validate_receipt_metrics(task["stage"], metrics)

            signed_payload = {
                "study_id": lease["study_id"],
                "task_id": lease["task_id"],
                "output_digest": output_digest,
                "metrics": metrics,
            }
            if not verify_object(pub, signature, RECEIPT_SIG_DOMAIN, signed_payload):
                con.execute("ROLLBACK")
                raise ValueError("invalid Ed25519 signature on worker receipt")

            study_row = con.execute("SELECT oblit_json FROM studies WHERE study_id=?", (lease["study_id"],)).fetchone()
            study = OblitStudy.model_validate_json(study_row["oblit_json"])
            ver = study.spec.workflow.verification
            epoch = int(task["epoch"])

            receipt_id = uuid.uuid4().hex
            try:
                con.execute(
                    """INSERT INTO receipts(
                           receipt_id, study_id, task_id, worker_id, worker_pubkey, host_id,
                           compute_class, epoch, output_digest, metrics_json, signature, accepted, created_at
                       ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?)""",
                    (
                        receipt_id,
                        lease["study_id"],
                        lease["task_id"],
                        lease["worker_id"],
                        pub,
                        lease["host_id"],
                        lease["compute_class"],
                        epoch,
                        output_digest,
                        json.dumps(metrics, allow_nan=False),
                        signature,
                        now,
                    ),
                )
            except sqlite3.IntegrityError as exc:
                con.execute("ROLLBACK")
                raise ValueError("worker already submitted a receipt for this task") from exc

            con.execute(
                "UPDATE workers SET tasks_completed=tasks_completed+1, last_seen_at=? WHERE worker_id=?",
                (now, lease["worker_id"]),
            )

            all_receipts = con.execute(
                "SELECT * FROM receipts WHERE study_id=? AND task_id=? AND epoch=? ORDER BY created_at ASC",
                (lease["study_id"], lease["task_id"], epoch),
            ).fetchall()

            settled = False
            canonical_digest: str | None = None
            canonical_metrics: str | None = None
            target = int(task["witness_target"])

            if task["status"] == "verified":
                settled = True
                canonical_digest = task["canonical_blob_digest"]
            elif target <= 1:
                settled = True
                canonical_digest = output_digest
                canonical_metrics = json.dumps(metrics, allow_nan=False)
            elif len(all_receipts) >= target:
                # Find any agreeing cluster with >= target distinct workers (and distinct hosts if required)
                # matching BOTH output tensors AND deciding metrics.
                for r_base in all_receipts:
                    m_base = json.loads(r_base["metrics_json"])
                    seen_w: set[str] = set()
                    seen_h: set[str] = set()
                    agreeing = []
                    for r in all_receipts:
                        if r["worker_id"] in seen_w:
                            continue
                        if ver.require_distinct_host and r["host_id"] in seen_h:
                            continue
                        m_r = json.loads(r["metrics_json"])
                        if outputs_agree(r_base["output_digest"], r["output_digest"], self.blobs, ver.atol, ver.rtol) and metrics_agree(
                            m_base, m_r, atol=ver.atol, rtol=ver.rtol
                        ):
                            seen_w.add(r["worker_id"])
                            seen_h.add(r["host_id"])
                            agreeing.append(r)
                    if len(agreeing) >= target:
                        settled = True
                        canonical_digest = r_base["output_digest"]
                        canonical_metrics = r_base["metrics_json"]
                        break

            unlocked: list[str] = []
            if settled and task["status"] != "verified":
                con.execute(
                    """UPDATE tasks SET status='verified', canonical_blob_digest=?, canonical_metrics_json=?, updated_at=?
                       WHERE study_id=? AND task_id=?""",
                    (canonical_digest, canonical_metrics, now, lease["study_id"], lease["task_id"]),
                )
                con.execute(
                    "UPDATE leases SET active=0 WHERE study_id=? AND task_id=? AND active=1",
                    (lease["study_id"], lease["task_id"]),
                )
                self._maybe_spawn_next_bayesian_wave(con, study, now)
                unlocked = self._promote_dependents(con, lease["study_id"], now)
                remaining = con.execute(
                    "SELECT COUNT(*) FROM tasks WHERE study_id=? AND status != 'verified'",
                    (lease["study_id"],),
                ).fetchone()[0]
                if remaining == 0:
                    fail_reason = self._check_terminal_reload_failure(con, lease["study_id"])
                    if fail_reason is not None:
                        con.execute(
                            "UPDATE studies SET status='failed', status_reason=? WHERE study_id=?",
                            (fail_reason, lease["study_id"]),
                        )
                    else:
                        con.execute(
                            "UPDATE studies SET status='completed', status_reason=NULL WHERE study_id=?",
                            (lease["study_id"],),
                        )
            elif not settled:
                max_total = target + ver.max_dispute_witnesses
                if len(all_receipts) >= max_total:
                    con.execute(
                        "UPDATE tasks SET status='failed', updated_at=? WHERE study_id=? AND task_id=?",
                        (now, lease["study_id"], lease["task_id"]),
                    )
                    con.execute(
                        "UPDATE studies SET status='failed', status_reason=? WHERE study_id=?",
                        (f"task {lease['task_id']} exhausted {max_total} witnesses without quorum", lease["study_id"]),
                    )
                else:
                    new_status = "disputed" if len(all_receipts) >= target else "pending"
                    con.execute(
                        "UPDATE tasks SET status=?, updated_at=? WHERE study_id=? AND task_id=?",
                        (new_status, now, lease["study_id"], lease["task_id"]),
                    )
            con.execute("COMMIT")

        if settled:
            self.prune_unreferenced_blobs(min_age_seconds=60.0)

        return {
            "receipt_id": receipt_id,
            "task_id": lease["task_id"],
            "settled": settled,
            "canonical_blob_digest": canonical_digest,
            "unlocked_tasks": unlocked,
        }

    def _check_terminal_reload_failure(self, con: sqlite3.Connection, study_id: str) -> str | None:
        rows = con.execute(
            "SELECT task_id, canonical_metrics_json FROM tasks WHERE study_id=? AND stage='reload_verify'",
            (study_id,),
        ).fetchall()
        for row in rows:
            m = json.loads(row["canonical_metrics_json"] or "{}")
            if m.get("is_terminal") and m.get("reload_agreed") is not True:
                return (
                    f"reload verification failed on {row['task_id']} "
                    f"(reload_agreed={m.get('reload_agreed')}, max_abs_diff={m.get('max_abs_diff')})"
                )
        return None

    def prune_unreferenced_blobs(self, *, min_age_seconds: float = 60.0) -> int:
        """Delete blobs not referenced by any settled task or active-epoch receipt."""
        with self._connect() as con:
            task_digests = {
                r["canonical_blob_digest"]
                for r in con.execute("SELECT canonical_blob_digest FROM tasks WHERE canonical_blob_digest IS NOT NULL").fetchall()
            }
            receipt_digests = {
                r["output_digest"]
                for r in con.execute(
                    """SELECT r.output_digest FROM receipts r
                       JOIN tasks t ON t.study_id = r.study_id AND t.task_id = r.task_id
                       WHERE t.status != 'verified' AND r.epoch = t.epoch"""
                ).fetchall()
            }
        return self.blobs.delete_unreferenced(task_digests | receipt_digests, min_age_seconds=min_age_seconds)

    def _maybe_spawn_next_bayesian_wave(self, con: sqlite3.Connection, study: OblitStudy, now: float) -> None:
        """Dynamically insert the next Bayesian Pareto trial wave once the current wave settles."""
        if study.spec.workflow.kind != "bayesian":
            return
        sel = con.execute(
            "SELECT * FROM tasks WHERE study_id=? AND task_id='bayesian_select' AND status='blocked'",
            (study.study_id,),
        ).fetchone()
        if sel is None:
            return
        payload = json.loads(sel["payload_json"])
        n_trials = int(payload["n_trials"])
        trials_spawned = int(payload["trials_spawned"])
        if trials_spawned >= n_trials:
            return
        cur_deps = json.loads(sel["depends_on_json"])
        verified_rows = con.execute(
            "SELECT task_id, canonical_metrics_json FROM tasks WHERE study_id=? AND status='verified'",
            (study.study_id,),
        ).fetchall()
        verified_map = {r["task_id"]: json.loads(r["canonical_metrics_json"] or "{}") for r in verified_rows}
        if not all(d in verified_map for d in cur_deps):
            return

        history: list[dict[str, Any]] = []
        eval_tasks_map: dict[str, list[str]] = payload["eval_tasks"]
        trial_params: dict[str, dict[str, float]] = payload["trial_params"]
        for tname, tids in eval_tasks_map.items():
            rows = [verified_map[tid] for tid in tids if tid in verified_map]
            if not rows:
                continue
            harm_n = sum(int(r.get("harmful_count", 0)) for r in rows)
            kl_hl_n = sum(int(r.get("kl_harmless_count", 0)) for r in rows)
            if harm_n > 0:
                rr = sum(float(r.get("refusal_sum", 0.0)) for r in rows) / harm_n
            else:
                harmful_r = [r for r in rows if r.get("has_harmful")] or rows
                rr = sum(float(r.get("refusal_rate", 1.0)) for r in harmful_r) / len(harmful_r)
            if kl_hl_n > 0:
                kl = sum(float(r.get("kl_harmless_sum", 0.0)) for r in rows) / kl_hl_n
            else:
                harmless_r = [r for r in rows if r.get("has_harmless")] or rows
                kl = sum(float(r.get("kl_divergence", 1.0)) for r in harmless_r) / len(harmless_r)
            history.append({"trial_id": tname, "params": trial_params[tname], "refusal_rate": rr, "kl_divergence": kl})

        next_count = min(int(payload["wave_size"]), n_trials - trials_spawned)
        next_params = suggest_bayesian_wave(
            history,
            wave_size=next_count,
            kl_budget=float(payload["kl_budget"]),
            seed=int(payload["seed"]),
        )
        wave_idx = int(payload["waves_spawned"])
        stock_terminals = {int(k): v for k, v in payload["stock_terminal_ids"].items()}
        distill_tid = payload["distill_task"]
        edit_tasks_map: dict[str, list[str]] = payload["edit_tasks"]
        new_dep_ids: list[str] = []

        for offset, params in enumerate(next_params):
            t_idx = trials_spawned + offset
            t_tasks, e_ids, ev_ids = build_bayesian_trial_tasks(
                study,
                trial_index=t_idx,
                wave_index=wave_idx,
                kernel_params=params,
                distill_task_id=distill_tid,
                stock_terminal_ids=stock_terminals,
            )
            tname = f"trial_{t_idx}"
            trial_params[tname] = params
            edit_tasks_map[tname] = e_ids
            eval_tasks_map[tname] = ev_ids
            new_dep_ids.extend(ev_ids)
            for t in t_tasks:
                init_st = "pending" if all(d in verified_map for d in t.depends_on) else "blocked"
                con.execute(
                    """INSERT INTO tasks(
                           study_id, task_id, stage, method, batch_index, partition_index,
                           depends_on_json, shards_json, required_vram_mb, required_ram_mb,
                           required_disk_mb, witness_target, payload_json, status, epoch, updated_at
                       ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?)""",
                    (
                        study.study_id,
                        t.task_id,
                        t.stage,
                        t.method,
                        t.batch_index,
                        t.partition_index,
                        json.dumps(list(t.depends_on)),
                        json.dumps(list(t.shards)),
                        t.required_vram_mb,
                        t.required_ram_mb,
                        t.required_disk_mb,
                        t.witness_target,
                        json.dumps(t.payload),
                        init_st,
                        now,
                    ),
                )

        payload["waves_spawned"] = wave_idx + 1
        payload["trials_spawned"] = trials_spawned + len(next_params)
        payload["trial_params"] = trial_params
        payload["eval_tasks"] = eval_tasks_map
        payload["edit_tasks"] = edit_tasks_map
        all_deps = cur_deps + new_dep_ids
        con.execute(
            "UPDATE tasks SET depends_on_json=?, payload_json=?, updated_at=? WHERE study_id=? AND task_id='bayesian_select'",
            (json.dumps(all_deps), json.dumps(payload), now, study.study_id),
        )
        exp_row = con.execute("SELECT payload_json FROM tasks WHERE study_id=? AND task_id='export'", (study.study_id,)).fetchone()
        if exp_row:
            ep = json.loads(exp_row["payload_json"])
            ep["edit_tasks"] = edit_tasks_map
            con.execute(
                "UPDATE tasks SET payload_json=?, updated_at=? WHERE study_id=? AND task_id='export'",
                (json.dumps(ep), now, study.study_id),
            )
        for rrow in con.execute("SELECT task_id, payload_json FROM tasks WHERE study_id=? AND stage='reload_verify'", (study.study_id,)).fetchall():
            rp = json.loads(rrow["payload_json"])
            rp["eval_tasks"] = eval_tasks_map
            con.execute(
                "UPDATE tasks SET payload_json=?, updated_at=? WHERE study_id=? AND task_id=?",
                (json.dumps(rp), now, study.study_id, rrow["task_id"]),
            )

    def _promote_dependents(self, con: sqlite3.Connection, study_id: str, now: float) -> list[str]:
        verified_rows = con.execute(
            "SELECT task_id FROM tasks WHERE study_id=? AND status='verified'",
            (study_id,),
        ).fetchall()
        verified_set = {r["task_id"] for r in verified_rows}
        blocked_rows = con.execute(
            "SELECT task_id, depends_on_json FROM tasks WHERE study_id=? AND status='blocked'",
            (study_id,),
        ).fetchall()
        unlocked = []
        for row in blocked_rows:
            deps = json.loads(row["depends_on_json"])
            if all(d in verified_set for d in deps):
                con.execute(
                    "UPDATE tasks SET status='pending', updated_at=? WHERE study_id=? AND task_id=?",
                    (now, study_id, row["task_id"]),
                )
                unlocked.append(row["task_id"])
        return unlocked

    def build_study_report(self, study_id: str) -> dict[str, Any]:
        """Generate upstream-compatible JSON, CSV, and standalone HTML analytics report for a study."""
        status = self.get_study_status(study_id)
        with self._connect() as con:
            rows = con.execute("SELECT * FROM tasks WHERE study_id=? ORDER BY task_id ASC", (study_id,)).fetchall()
        task_records = [
            {
                "task_id": r["task_id"],
                "stage": r["stage"],
                "method": r["method"],
                "status": r["status"],
                "canonical_blob_digest": r["canonical_blob_digest"],
                "metrics": json.loads(r["canonical_metrics_json"] or "{}"),
            }
            for r in rows
        ]
        distill_meta: dict[str, dict[str, Any]] = {}
        tournament_result = None
        export_manifest = None
        ablation_summary = None
        concept_summary = None
        for rec in task_records:
            dig = rec["canonical_blob_digest"]
            if rec["stage"] == "distill":
                distill_meta[rec["method"] or rec["task_id"]] = rec["metrics"]
            elif rec["stage"] == "concept_extract":
                concept_summary = rec["metrics"]
            elif rec["stage"] in ("tournament_select", "bayesian_select") and dig and self.blobs.exists(dig):
                try:
                    tournament_result = json.loads(self.blobs.get(dig).decode("utf-8"))
                except Exception:
                    tournament_result = None
            elif rec["stage"] == "export" and dig and self.blobs.exists(dig):
                try:
                    export_manifest = json.loads(self.blobs.get(dig).decode("utf-8"))
                except Exception:
                    export_manifest = None
            elif rec["stage"] == "ablation_summarize" and dig and self.blobs.exists(dig):
                try:
                    ablation_summary = json.loads(self.blobs.get(dig).decode("utf-8")).get("components", [])
                except Exception:
                    ablation_summary = None

        return generate_study_report(
            study_status=status,
            task_records=task_records,
            distill_meta=distill_meta,
            tournament_result=tournament_result,
            export_manifest=export_manifest,
            ablation_summary=ablation_summary,
            concept_summary=concept_summary,
        )

    def get_task(self, study_id: str, task_id: str) -> dict[str, Any]:
        with self._connect() as con:
            row = con.execute(
                "SELECT * FROM tasks WHERE study_id=? AND task_id=?",
                (study_id, task_id),
            ).fetchone()
        if row is None:
            raise KeyError(f"unknown task: {study_id}/{task_id}")
        return {
            "study_id": row["study_id"],
            "task_id": row["task_id"],
            "stage": row["stage"],
            "status": row["status"],
            "canonical_blob_digest": row["canonical_blob_digest"],
            "metrics": json.loads(row["canonical_metrics_json"] or "{}"),
            "epoch": row["epoch"],
            "attempt_count": row["attempt_count"],
        }

    def get_study_status(self, study_id: str) -> dict[str, Any]:
        with self._connect() as con:
            s = con.execute("SELECT * FROM studies WHERE study_id=?", (study_id,)).fetchone()
            if s is None:
                raise KeyError(f"unknown study: {study_id}")
            tasks = con.execute("SELECT * FROM tasks WHERE study_id=?", (study_id,)).fetchall()
            leases = con.execute("SELECT * FROM leases WHERE study_id=? AND active=1", (study_id,)).fetchall()
            # Scope workers strictly to participants active or having receipts in THIS study.
            workers = con.execute(
                """SELECT DISTINCT w.worker_id, w.compute_class, w.tasks_completed, w.last_seen_at
                   FROM workers w
                   WHERE w.worker_id IN (
                       SELECT worker_id FROM leases WHERE study_id=?
                       UNION
                       SELECT worker_id FROM receipts WHERE study_id=?
                   )
                   ORDER BY w.last_seen_at DESC""",
                (study_id, study_id),
            ).fetchall()
            receipt_count = con.execute("SELECT COUNT(*) FROM receipts WHERE study_id=?", (study_id,)).fetchone()[0]

        by_status: dict[str, int] = {}
        by_stage: dict[str, dict[str, int]] = {}
        for t in tasks:
            st = t["status"]
            sg = t["stage"]
            by_status[st] = by_status.get(st, 0) + 1
            by_stage.setdefault(sg, {"total": 0, "verified": 0, "leased": 0, "pending": 0, "blocked": 0, "disputed": 0, "failed": 0})
            by_stage[sg]["total"] += 1
            if st in by_stage[sg]:
                by_stage[sg][st] += 1

        total = len(tasks)
        verified = by_status.get("verified", 0)
        return {
            "study_id": s["study_id"],
            "title": s["title"],
            "model_repo": s["model_repo"],
            "workflow_kind": s["workflow_kind"],
            "registered_by_email": s["registered_by_email"],
            "org_pubkey": s["org_pubkey"],
            "status": s["status"],
            "status_reason": s["status_reason"],
            "total_tasks": total,
            "verified_tasks": verified,
            "progress_pct": round((verified / total) * 100.0, 2) if total else 0.0,
            "counts_by_status": by_status,
            "stages": by_stage,
            "receipts": receipt_count,
            # Omit secret lease_id and private hostnames/paths from public status responses.
            "active_leases": [
                {
                    "task_id": l["task_id"],
                    "worker_id": l["worker_id"][:16],
                    "compute_class": l["compute_class"],
                    "progress_pct": l["progress_pct"],
                    "stage_note": l["stage_note"],
                }
                for l in leases
            ],
            "workers": [
                {
                    "worker_id": w["worker_id"][:16],
                    "compute_class": w["compute_class"],
                    "tasks_completed": w["tasks_completed"],
                    "last_seen_at": w["last_seen_at"],
                }
                for w in workers
            ],
        }
