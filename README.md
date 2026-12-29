# oblit-swarm

Distributed partitioned LLM research platform for OBLITERATUS (`acfd373`). Licensed under GNU AGPL-3.0-or-later (see `LICENSE` and `NOTICE`).

Studies ship as Ed25519-signed `.oblit` manifests. Researchers open a `.oblit`, verify signer keys, cap concurrent hardware use, fetch SHA-256-pinned safetensors shards and tokenizers directly from Hugging Face or mirrors, compute bounded contiguous layer partitions, and submit signed receipts to an HTTPS SQLite coordinator.

## Roles

- **Researcher:** opens `.oblit`, verifies org signature (`--trusted-org-pubkey` pinning or explicit confirmation for unpinned signers), sets concurrent limits (CPU cores, RAM, GPU VRAM, GPU compute %, hard shard disk cap), joins, contributes compute, views live progress and reports.
- **Organizer:** configures model/workflow/dataset/methods/prompts in the CLI or Organizer Studio, signs `.oblit` with an Ed25519 key, registers on a coordinator (open by default, or restricted via `--trusted-org-pubkey` / `--local-studies-only`), distributes `.oblit`, reconstructs the finished model locally via `oblit export`, downloads JSON/CSV/HTML reports.
- **Coordinator:** runs `oblit serve` (HTTPS + SQLite WAL + quota-capped content-addressed blob store), verifies Ed25519-signed worker requests and lease-bound blob uploads, supports optional `--trusted-org-pubkey` / `--allowed-worker-pubkey` allowlists, schedules partition DAGs and dynamic Bayesian waves, verifies cross-host tensor and metric witness agreement, serves sandboxed analytics reports.

## Workflows and Methods

Pinned to upstream OBLITERATUS (`acfd373`):

- **Workflows:** `probe`, `abliterate`, `tournament`, `bayesian` (dynamic multi-wave 9-parameter tent-kernel Pareto search), `study_preset` (10 presets across `layer_removal`, `ffn_ablation`, `head_pruning`, `embedding_ablation`), `concept` (Concept Lab: control-PC denoising, CV-AUC layer selection, `norm_ratio`, Gram-Schmidt protected-concept geometry), `comprehensive`.
- **Methods (12):** `basic`, `advanced`, `aggressive`, `spectral_cascade`, `informed`, `surgical`, `inverted`, `failspy`, `gabliteration`, `heretic`, `rdo`, `optimized`.
- **Prompt datasets:** bundled 842-pair OBLITERATUS corpus (`builtin`) plus Hugging Face loaders (`advbench`, `harmbench`, `anthropic_redteam`, `wildjailbreak`) and custom prompt files, with configurable `n_prompts` (up to full corpus) and strictly held-out `eval_split`.
- **Evaluation and reporting:** partitioned next-token refusal mass, harmless KL, teacher-forced next-token cross-entropy perplexity, post-edit Marchenko-Pastur BBP spectral certification (`GREEN`/`RED`/`INCONCLUSIVE`), streaming multi-token generation grading (Arditi + extended refusal + degeneracy v3), reload verification (marks study `failed` on mismatch), `oblit export` local HF safetensors reconstruction, and `results.json` (`schema_version=1`), `results.csv`, and sandboxed `report.html`.
- **Architectures (12 verified):** `qwen2`, `qwen3`, `llama`, `mistral`, `gemma2`, `phi3`, `qwen2_moe`, `qwen3_moe`, `mixtral`, `deepseek_v2`, `deepseek_v3`, `olmoe` (dense, sliding-window, fused 3D and unfused per-expert 2D MoE safetensors).

## Install

Requires `uv` (`winget install astral-sh.uv` on Windows, or see `https://docs.astral.sh/uv/` on Linux). Installers never pipe remote install scripts to a shell and install pinned runtime versions.

### Windows x64 (native CUDA)

1. Verify `OBLITERATUS-Swarm-Setup-x64.exe` against `SHA256SUMS`.
2. Run `OBLITERATUS-Swarm-Setup-x64.exe`. Registers `.oblit` file association and provisions Python 3.12 via `uv` on first run (`torch==2.14.1+cu130` for Blackwell, `cu126` for Ada/Ampere/Turing, or `cpu`).
3. Double-click a signed `.oblit`, verify signer trust, set concurrent resource limits, click **Join Study**.

### Debian / Ubuntu amd64

1. Verify `oblit-swarm_0.2.0_amd64.deb` against `SHA256SUMS`.
2. Install: `sudo dpkg -i oblit-swarm_0.2.0_amd64.deb`.
3. Open a signed `.oblit` or run `oblit-swarm gui study.oblit`.

## Researcher CLI

```sh
# Inspect and verify org signature (prints trackers, mirrors, pinned tokenizer files, requirements)
oblit inspect study.oblit --trusted-org-pubkey <org-pubkey-hex>

# Verify sustained partial GPU pacing before using <100% GPU share
oblit verify-gpu-limits --target-pct 75

# Join headlessly (streams status/errors to stderr; JSON summary on stdout)
# Use --hf-token for gated HF models (sent only to https://huggingface.co) and --ca-cert for private coordinator CAs
oblit join study.oblit \
  --trusted-org-pubkey <org-pubkey-hex> \
  --hf-token <hf-token> --ca-cert /path/to/ca.pem \
  --cpu-cores 4 --ram-gb 12 --gpu-vram-gb 8 --gpu-compute-pct 90 --disk-gb 30
```

## Organizer / Coordinator CLI

```sh
# Start coordinator with TLS, blob caps, and optional org/worker key allowlists
oblit serve --host 0.0.0.0 --port 8443 --data-dir ./coord-data \
  --tls-cert server.crt --tls-key server.key \
  --max-blob-mb 4096 --max-blob-store-gb 32 \
  --trusted-org-pubkey <org-pubkey-hex>

# Author, sign, and register a full-corpus tournament study (bfloat16 default; use --compute-dtype float32 for mixed CPU/GPU)
oblit create https://huggingface.co/Qwen/Qwen2.5-7B-Instruct \
  --workflow tournament \
  --methods optimized,rdo,surgical,spectral_cascade \
  --dataset builtin --n-prompts all --eval-split 64 --batch-size 64 \
  --eval-generate-tokens 32 --eval-generate-count 16 \
  --tracker https://swarm.example --target-vram-mb 6144 --witness-count 2 \
  --register -o study.oblit

# Reconstruct the finished verified HF safetensors model locally
oblit export https://swarm.example <study_id> --out-dir ./exported-model \
  --trusted-org-pubkey <org-pubkey-hex>

# Rotate coordinator tracker URLs without changing study_id
oblit rotate-routing study.oblit --tracker https://new-swarm.example

# Download JSON, CSV, and HTML analytics bundle
oblit report https://swarm.example <study_id> --out-dir ./report
```

## Build and Test

```sh
pytest -v tests
python packaging/build_release.py --out ./dist/v0.2.0 --version 0.2.0
```

Pass `--iscc path/to/ISCC.exe` to compile `OBLITERATUS-Swarm-Setup-x64.exe` alongside the wheel, `.deb`, and `SHA256SUMS`. The builder secret-scans source and staged artifacts before writing outputs.

## Layout

- `src/oblit_swarm/`: `.oblit` spec, Ed25519 crypto, request/path/SSRF/TLS security guards, 842-pair prompt corpus and dataset loaders, 12 OBLITERATUS methods, post-edit BBP certification, ablation/Concept Lab/Bayesian flows, 12-architecture partitioned stage, HF partition planner, SQLite WAL coordinator, partitioned worker, local model exporter, hardened desktop GUI, CLI.
- `packaging/`: secret-scanned wheel, `.deb`, and Windows installer builder.
- `tests/`: security, dataset, 12-architecture parity, 12-method parity, workflow E2E, packaging, and GUI tests.
- `docs/OBLIT-SPEC.md`: `.oblit` schema, auth model, and state machines.
- `LICENSE`, `NOTICE`: GNU AGPL-3.0-or-later and upstream OBLITERATUS attribution.
