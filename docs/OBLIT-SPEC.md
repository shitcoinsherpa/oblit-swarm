# `.oblit` Specification (`oblit.study.v1`)

## 1. Scope

Manifest format, trust boundaries, DAG scheduling, and worker execution contract for distributed OBLITERATUS (`acfd373`) studies on heterogeneous participant hardware.

## 2. Format (`oblit.study.v1`)

```json
{
  "format": "oblit.study.v1",
  "study_id": "sha256:<canonical-spec-digest>",
  "spec": {
    "title": "...",
    "description": "...",
    "org_name": "Community",
    "issued_by_email": null,
    "created_at": "2026-12-10T00:00:00Z",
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
        "compute_dtype": "bfloat16"
      },
      "applicability": []
    }
  },
  "routing": {
    "trackers": ["https://swarm.example"],
    "mirrors": [],
    "issued_at": "2026-12-10T00:00:00Z",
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

## 3. Trust Boundaries

- **Study registration:** `POST /v1/studies` requires valid Ed25519 `spec_sig` and `routing_sig` signatures (`400` on invalid/tampered manifests). Coordinators accept any validly signed study by default; pass `--trusted-org-pubkey` (or `OBLIT_TRUSTED_ORG_PUBKEYS`) to restrict registration to pinned signer keys (`403` otherwise), or `--local-studies-only` to disable remote registration.
- **Researcher participation:** Workers auto-generate a local Ed25519 `device.key`, verify `.oblit` signatures locally (with optional `--trusted-org-pubkey` pinning), and sign every task receipt (`oblit.receipt.v1`).
- **Manifests are untrusted:** a valid signature only identifies the signer. `shards[].filename` must be a plain `.safetensors` or `.gguf` name, `revision` and `methods[]` single path components, and `repo` `org/model` or `model`; names that Windows reserves, such as `CON`, are refused too. Anything else fails to load. The participant's Hugging Face token is sent only to `https://huggingface.co`, never to `mirrors` or `shards[].url`.
- **Worker requests:** `POST /v1/workers/register` and `/v1/workers/poll` carry `issued_at` (Unix seconds, accepted within 10 minutes of coordinator time), a fresh random `nonce` (16 to 64 characters), and `signature`, an `oblit.worker-request.v1` signature by the device key over `{"action": "register" | "poll", ...body}`: exactly the fields sent, without `signature` (`401` otherwise). Each signed request is accepted once; the record is kept in memory, so use HTTPS to stop requests from being captured at all. Lease ids authorize heartbeat and release and are returned only to the worker that holds the lease.
- **Uploads:** `PUT /v1/blobs` needs an `X-Oblit-Upload` header: JSON with `lease_id`, `digest`, `size_bytes`, `issued_at`, `nonce`, and `signature`, signed like a worker request with action `upload` by the key that holds the lease. The body must match the signed digest and size, and a lease can upload only one output. Keys are free to create, so this ties uploads to assigned work but does not stop someone who registers many workers.
- **Assignments:** workers compare each task with the one they derive from the signed study and refuse a mismatch. Bayesian trials from later waves are checked for stage, layers, shards, and prompts, but not for kernel parameters.
- **Downloads:** redirects are followed only from Hugging Face. `--ca-cert` adds a private CA for the coordinator, mirrors, and Hugging Face; public CAs stay trusted.
- **Public participant data:** study status shows `host_id`, `display_name`, and limits. By default `host_id` is a random value per user account, kept in `~/.oblit-swarm/host-id` (or in the state directory if the home folder is not writable), and `display_name` comes from the device key.
- **Witnesses:** each worker (and each host, with `require_distinct_host`) contributes at most one receipt per task. `host_id` is self-reported and keys are free to create, so a quorum does not stop one party that runs many identities; use trusted participants when results matter.
- **Desktop UI:** Before joining a study whose signer is neither a `--trusted-org-pubkey` nor the app's own key, it shows the signer, model, prompts, and hosts and asks. Exposes both Researcher and Organizer Studio tabs directly with no account login required. It accepts requests only for a loopback host, an IP address, the machine name, the `--host` it is bound to, or an `--allowed-host`, and only from its own origin. With `--host 0.0.0.0` anyone who can reach the port controls it.

## 4. Workflows and Task DAGs

| Workflow | Stages | Dynamic Behavior |
|---|---|---|
| `probe` | `probe -> distill` | Static |
| `abliterate` | `probe -> distill -> edit -> evaluate -> export -> reload_verify` | Static |
| `tournament` | `probe -> distill -> edit -> evaluate -> tournament_select -> export -> reload_verify` | Static |
| `bayesian` | `probe -> distill -> edit -> evaluate -> bayesian_select -> export -> reload_verify` | Spawns wave `w+1` trials in SQLite after wave `w` settles, up to `n_trials` |
| `study_preset` | `evaluate(stock) -> ablation_sweep -> ablation_summarize` | Static; round-robin balances `max_ablation_components` across selected strategies |
| `concept` | `concept_probe -> concept_extract -> edit -> evaluate -> export -> reload_verify` | Static |
| `comprehensive` | `probe -> distill -> edit -> evaluate -> tournament_select -> export -> reload_verify` | Static |

## 5. State Machines

### 5.1 Coordinator Task States (`tasks` table, SQLite WAL)

States: `blocked`, `pending`, `leased`, `verified`, `disputed`, `failed`.

- `blocked -> pending`: all `depends_on` tasks are `verified`.
- `pending -> leased`: eligible worker meets `required_vram_mb`, `required_ram_mb`, `required_disk_mb` and satisfies distinct-host witness constraint; prioritizes warm shard cache hits and tasks awaiting a second witness. Polling auto-releases any orphaned prior active lease from the same `worker_id`.
- `leased -> leased`: 15s progress heartbeats refresh `last_heartbeat_at`.
- `leased -> pending`: heartbeat older than `stale_lease_seconds` (default 180s) or explicit release.
- `leased -> verified`: `witness_count` agreeing receipts exist (tensor-by-tensor `safetensors.safe_open` float64 cosine/L2 check, structural check for `*_json` metadata tensors). Triggers Bayesian wave spawning (if applicable) and dependent promotion.
- `leased -> disputed`: witness outputs disagree outside tolerance; opens one tie-breaker witness slot at a time until `witness_count` receipts agree.
- `disputed -> failed`: still no agreement after 3 tie-breakers. The study becomes `failed`, no more tasks are handed out, and workers stop. A late receipt that brings agreement still settles the task.
- `failed -> pending`: the operator runs `oblit retry-failed <study_id> --data-dir <dir>`. The old receipts stay in the database but no longer count.

### 5.2 Cross-Architecture Precision

Entry blocks (`0, 1`) and terminal block (`N-1`) execute in `float32` while interior blocks execute in `compute_dtype` (`bfloat16`), preventing Ada (`cu126`) vs Blackwell (`cu130`) outlier divergence under standard and layer-0 ablation workloads within participant VRAM caps.

### 5.3 Concurrent Participant Resource Limits

1. `cpu_cores`: `torch.set_num_threads`, `OMP_NUM_THREADS`/`MKL_NUM_THREADS`, OS affinity.
2. `ram_gb`: task admission and the largest coordinator reply. Memory use during a task is not measured.
3. `gpu_vram_gb`: task admission and `torch.cuda.set_per_process_memory_fraction`.
4. `gpu_compute_pct`: CUDA MPS `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE` or calibrated inter-layer duty-cycle pacing (sustained-load verified before permitting `<100%`).
5. `disk_gb`: hard limit for the shard cache, with LRU eviction of shards and unused tokenizers before a download. Exported models are not counted.

## 6. Analytics and Reporting

- `GET /v1/studies/{study_id}/report` (`results_json`, `results_csv`, `report_html`)
- `GET /v1/studies/{study_id}/report.html` (standalone HTML with inline SVG charts)
- `GET /v1/studies/{study_id}/report.csv` (`perplexity_delta`, `perplexity_pct_change`, KL, refusal, composite score)
- `oblit report <tracker> <study_id> --out-dir <dir>` writes `results.json`, `results.csv`, and `report.html`.
