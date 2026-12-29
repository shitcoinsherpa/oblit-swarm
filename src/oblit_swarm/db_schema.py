"""SQLite WAL schema definition for the authoritative coordinator state store."""

SCHEMA_SQL = """
PRAGMA journal_mode=WAL;
PRAGMA synchronous=NORMAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS studies (
    study_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    model_repo TEXT NOT NULL,
    workflow_kind TEXT NOT NULL,
    oblit_json TEXT NOT NULL,
    registered_by_email TEXT,
    org_pubkey TEXT,
    status TEXT NOT NULL DEFAULT 'active',
    status_reason TEXT,
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS workers (
    worker_id TEXT PRIMARY KEY,
    pubkey TEXT NOT NULL UNIQUE,
    host_id TEXT NOT NULL,
    display_name TEXT NOT NULL,
    compute_class TEXT NOT NULL DEFAULT 'cpu',
    capabilities_json TEXT NOT NULL,
    limits_json TEXT NOT NULL,
    last_seen_at REAL NOT NULL,
    tasks_completed INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS tasks (
    study_id TEXT NOT NULL,
    task_id TEXT NOT NULL,
    stage TEXT NOT NULL,
    method TEXT,
    batch_index INTEGER,
    partition_index INTEGER,
    depends_on_json TEXT NOT NULL,
    shards_json TEXT NOT NULL,
    required_vram_mb INTEGER NOT NULL,
    required_ram_mb INTEGER NOT NULL,
    required_disk_mb INTEGER NOT NULL,
    witness_target INTEGER NOT NULL DEFAULT 1,
    payload_json TEXT NOT NULL,
    status TEXT NOT NULL,
    canonical_blob_digest TEXT,
    canonical_metrics_json TEXT,
    epoch INTEGER NOT NULL DEFAULT 0,
    attempt_count INTEGER NOT NULL DEFAULT 0,
    updated_at REAL NOT NULL,
    PRIMARY KEY (study_id, task_id),
    FOREIGN KEY (study_id) REFERENCES studies(study_id)
);

CREATE TABLE IF NOT EXISTS leases (
    lease_id TEXT PRIMARY KEY,
    study_id TEXT NOT NULL,
    task_id TEXT NOT NULL,
    worker_id TEXT NOT NULL,
    host_id TEXT NOT NULL,
    compute_class TEXT NOT NULL DEFAULT 'cpu',
    leased_at REAL NOT NULL,
    last_heartbeat_at REAL NOT NULL,
    progress_pct REAL NOT NULL DEFAULT 0.0,
    stage_note TEXT NOT NULL DEFAULT '',
    active INTEGER NOT NULL DEFAULT 1
);

CREATE TABLE IF NOT EXISTS receipts (
    receipt_id TEXT PRIMARY KEY,
    study_id TEXT NOT NULL,
    task_id TEXT NOT NULL,
    worker_id TEXT NOT NULL,
    worker_pubkey TEXT NOT NULL,
    host_id TEXT NOT NULL,
    compute_class TEXT NOT NULL DEFAULT 'cpu',
    epoch INTEGER NOT NULL DEFAULT 0,
    output_digest TEXT NOT NULL,
    metrics_json TEXT NOT NULL,
    signature TEXT NOT NULL,
    accepted INTEGER NOT NULL DEFAULT 1,
    created_at REAL NOT NULL
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_receipts_unique_worker ON receipts(study_id, task_id, worker_id, epoch);
CREATE INDEX IF NOT EXISTS idx_tasks_status ON tasks(study_id, status);
CREATE INDEX IF NOT EXISTS idx_leases_active ON leases(study_id, task_id, active);
CREATE INDEX IF NOT EXISTS idx_receipts_task ON receipts(study_id, task_id, epoch);
"""
