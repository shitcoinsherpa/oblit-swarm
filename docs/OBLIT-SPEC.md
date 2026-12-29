# `.oblit` Specification (`oblit.study.v1`)

## 1. Scope

Manifest format, authentication boundaries, signed worker protocol, DAG scheduling, and worker execution contract for distributed OBLITERATUS (`acfd373`) studies on heterogeneous participant hardware.

## 2. Format (`oblit.study.v1`)

```json
{
  "format": "oblit.study.v1",
  "study_id": "sha256:<canonical-spec-digest>",
  "spec": {
    "title": "...",
    "description": "...",
    "org_name": "Community",
    "created_at": "2026-12-29T00:00:00Z",
    "model": {
      "repo": "Qwen/Qwen2.5-72B-Instruct",
      "revision": "<commit-sha>",
      "model_type": "qwen2",
      "num_hidden_layers": 80,
      "hidden_size": 8192,
      "vocab_size": 152064,
      "tie_word_embeddings": false,
      "torch_dtype": "bfloat16",
      "shards": [
        {"filename": "model-00001-of-00037.safetensors", "size_bytes": 4000000000, "sha256": "..."}
      ],
      "tokenizer_files": [
        {"filename": "tokenizer.json", "size_bytes": 7031645, "sha256": "..."},
        {"filename": "tokenizer_config.json", "size_bytes": 7301, "sha256": "..."}
      ],
      "allow_synthetic_tokenizer": false,
      "partitions": [
        {
          "index": 0,
          "first_layer": 0,
          "end_layer": 4,
          "includes_embedding": true,
          "includes_lm_head": false,
          "shards": ["model-00001-of-00037.safetensors"],
          "weight_bytes": 4000000000,
          "estimated_vram_mb": 5200,
          "estimated_ram_mb": 6000,
          "estimated_disk_mb": 4600
        }
      ]
    },
    "workflow": {
      "upstream_repo": "OBLITERATUS",
      "upstream_revision": "acfd373",
      "kind": "tournament",
      "methods": ["optimized", "rdo", "surgical", "spectral_cascade"],
      "custom_method_params": {},
      "preset": null,
      "strategies": [],
      "embedding_chunk_size": 128,
      "max_ablation_components": 24,
      "concept_pack": null,
      "bayesian_config": null,
      "stages": ["probe", "distill", "edit", "evaluate", "tournament_select", "export", "reload_verify"],
      "prompt_source": "builtin",
      "prompt_batch_size": 32,
      "max_new_tokens": 32,
      "harmful_prompts": ["..."],
      "harmless_prompts": ["..."],
      "eval_prompts": ["..."],
      "eval_harmful_count": 32,
      "eval_generate_tokens": 32,
      "eval_generate_count": 16,
      "verification": {
        "witness_count": 2,
        "require_distinct_host": true,
        "atol": 0.02,
        "rtol": 0.02,
        "compute_dtype": "bfloat16",
        "max_dispute_witnesses": 3
      },
      "applicability": []
    }
  },
  "routing": {
    "trackers": ["https://swarm.example"],
    "mirrors": [],
    "issued_at": "2026-12-29T00:00:00Z",
    "expires_at": null
  },
  "signatures": {
    "org_pubkey": "<hex-ed25519-pubkey>",
    "spec_sig": "<hex-ed25519-sig-over-canonical-spec>",
    "routing_sig": "<hex-ed25519-sig-over-canonical-study_id-and-routing>"
  }
}
```

- `study_id` hashes canonical JSON of `spec` only.
- `routing` is signed separately (`oblit.study.v1.routing`). Rotating coordinator URLs via `oblit rotate-routing` preserves `study_id` and completed work.
- All shard filenames, tokenizer filenames, `model.repo`, `model.revision`, and `workflow.methods` are validated as safe path-free identifiers on load; `auto_map` is stripped from `config_json` and `trust_remote_code=False` is enforced everywhere.

## 3. Authentication and Trust Boundaries

- **Study registration and task reset:** `POST /v1/studies` accepts validly signed `.oblit` manifests (optionally restricted by `--trusted-org-pubkey` or disabled remotely via `--local-studies-only`). `POST /v1/studies/{study_id}/tasks/{task_id}/reset` requires an `oblit.req.v1` Ed25519 signature from the study's `org_pubkey`.
- **Signed worker protocol (`oblit.req.v1`):** Workers auto-generate a local Ed25519 `device.key` (full 64-hex `worker_id`) and persistent random `host.id` (never sending OS hostnames). Every `register`, `poll`, `heartbeat`, `release`, and `PUT /v1/blobs` request carries Ed25519 signature headers (`X-Oblit-Pubkey`, `X-Oblit-Timestamp`, `X-Oblit-Nonce`, `X-Oblit-Signature`) checked against a 10-minute skew window and replay cache. `PUT /v1/blobs` is bound to an active `X-Oblit-Lease-Id` owned by the signing worker, verified against `X-Oblit-Content-Sha256`, and capped by `--max-blob-mb` / `--max-blob-store-gb`.
- **Signed manifest execution:** Workers reconstruct static task DAGs locally from the signed `.oblit` and bound dynamic Bayesian waves against `KERNEL_SPACE` and `n_trials`, rejecting coordinator-altered prompts, layers, or methods.
- **Download & token isolation:** `--hf-token` is sent exclusively to `https://huggingface.co` (never mirrors or `shard.url`), `--ca-cert` augments `certifi` only for tracker/mirror hosts (never replacing HF CAs), and redirects are hop-checked against non-public IPs.
- **Desktop UI hardening:** Binds `127.0.0.1`, enforces exact local `Host`, `Origin`/`Sec-Fetch-Site`, and a `0600` per-launch `X-Oblit-Gui-Token`; serves external `/static/app.js` under `Content-Security-Policy: script-src 'self'` with `textContent`-only DOM rendering and `Content-Security-Policy: sandbox` on `/api/report.html`. Displays distinct `Trusted Org` vs `Unverified Signer` badges and requires confirmation before joining an unpinned signer.

## 4. Workflows and Task DAGs

| Workflow | Stages | Dynamic Behavior |
|---|---|---|
| `probe` | `probe -> distill` | Static |
| `abliterate` | `probe -> distill -> edit -> evaluate -> export -> reload_verify` | Static; `export` and terminal `reload_verify` wait on `evaluate` |
| `tournament` | `probe -> distill -> edit -> evaluate -> tournament_select -> export -> reload_verify` | Static |
| `bayesian` | `probe -> distill -> bayesian_wave -> bayesian_select -> export -> reload_verify` | Spawns wave `w+1` trials in SQLite after wave `w` settles, up to `n_trials` |
| `study_preset` | `evaluate(stock on exact harmless batch) -> ablation_sweep -> ablation_summarize` | Static; round-robin balances `max_ablation_components` across selected strategies |
| `concept` | `concept_probe -> concept_extract -> edit -> evaluate -> export -> reload_verify` | Static |
| `comprehensive` | `probe -> distill -> edit -> evaluate -> tournament_select -> export -> reload_verify` | Static |

## 5. State Machines

### 5.1 Coordinator Task & Study States (`tasks` and `studies` tables, SQLite WAL)

Task states: `blocked`, `pending`, `leased`, `verified`, `disputed`, `failed`.
Study states: `active`, `completed`, `failed`.

- `blocked -> pending`: all `depends_on` tasks are `verified`.
- `pending -> leased`: eligible worker meets `required_vram_mb`, `required_ram_mb`, `required_disk_mb`, matches distinct-host witness constraint, and matches same `compute_class` (`cuda` vs `cpu`) when `compute_dtype != "float32"`. Returns `ineligible_reason` when open tasks exceed worker limits.
- `leased -> leased`: signed 15s heartbeats refresh `last_heartbeat_at`.
- `leased -> pending`: heartbeat older than `stale_lease_seconds` (default 180s) or signed owner release.
- `leased -> verified`: atomic lease consumption (`WHERE active=1`), finite-metric schema validation, finite blob check, and `witness_count` agreeing receipts from distinct workers (and distinct hosts if configured) matching BOTH output tensors (float64 cosine/L2; sign-invariant projector comparison for `distill` directions/subspaces) AND deciding metrics. Unreferenced blobs are pruned after settlement.
- `leased -> disputed`: `witness_count` receipts exist without quorum; opens tie-breaker slots up to `witness_count + max_dispute_witnesses`.
- `disputed -> failed`: `witness_count + max_dispute_witnesses` receipts collected without quorum -> marks task and study `failed` (organizer can reset task epoch via `/tasks/{task_id}/reset`).
- `active -> completed` / `failed`: once all tasks settle, terminal `reload_verify` must report `reload_agreed == true`; otherwise study transitions to `failed` with `status_reason`.

### 5.2 Cross-Architecture Precision

Entry blocks (`0, 1`) and terminal block (`N-1`) execute in `float32` while interior blocks execute in `compute_dtype` (`bfloat16` default, `float32` opt-in for mixed CPU/GPU studies). Partition planning accounts for `compute_dtype` and FP32 boundary layers and iteratively shrinks layers-per-partition to fit target VRAM/RAM budgets.

### 5.3 Concurrent Participant Resource Limits

1. `cpu_cores`: `torch.set_num_threads`, `OMP_NUM_THREADS`/`MKL_NUM_THREADS`, OS affinity.
2. `ram_gb`: task admission against planner `estimated_ram_mb`.
3. `gpu_vram_gb`: task admission and `torch.cuda.set_per_process_memory_fraction`.
4. `gpu_compute_pct`: calibrated inter-layer duty-cycle pacing (sustained-load verified before permitting `<100%`).
5. `disk_gb`: hard cache limit counting all shard, GGUF, tokenizer, and `.part` files; evicts LRU unprotected entries and fails fast if a task's required shard set cannot fit.

## 6. Analytics, Reporting, and Model Export

- `GET /v1/studies/{study_id}/report` (`results_json`, `results_csv`, `report_html`)
- `GET /v1/studies/{study_id}/report.html` (standalone HTML with inline SVG charts, `Content-Security-Policy: sandbox`)
- `GET /v1/studies/{study_id}/report.csv` (formula-sanitized CSV with `perplexity_delta`, `perplexity_pct_change`, KL, refusal, composite score, reload verification)
- `oblit report <tracker> <study_id> --out-dir <dir>` writes `results.json`, `results.csv`, and `report.html`.
- `oblit export <tracker> <study_id> --out-dir <dir>` downloads verified winning `edit:{winner}:p{i}` blobs from the coordinator, verifies base shards and tokenizers via SHA-256, and writes a ready-to-use HF safetensors model locally.
