"""Comprehensive regression tests covering security, protocol, science, architecture parity, DAG, packaging, and docs."""

from __future__ import annotations

import http.server
import json
import math
import socket
import sys
import threading
from pathlib import Path

import httpx
import pytest
import torch
from fastapi.testclient import TestClient
from safetensors.torch import save as save_st_bytes
from safetensors.torch import save_file as save_st_file
from transformers import (
    DeepseekV2Config,
    DeepseekV2ForCausalLM,
    DeepseekV3Config,
    DeepseekV3ForCausalLM,
    Gemma2Config,
    Gemma2ForCausalLM,
    LlamaConfig,
    LlamaForCausalLM,
    MistralConfig,
    MistralForCausalLM,
    MixtralConfig,
    MixtralForCausalLM,
    OlmoeConfig,
    OlmoeForCausalLM,
    Phi3Config,
    Phi3ForCausalLM,
    Qwen2Config,
    Qwen2ForCausalLM,
    Qwen2MoeConfig,
    Qwen2MoeForCausalLM,
    Qwen3Config,
    Qwen3ForCausalLM,
    Qwen3MoeConfig,
    Qwen3MoeForCausalLM,
)

from oblit_swarm.blobs import BlobStore, outputs_agree, validate_blob_finite
from oblit_swarm.coordinator import create_coordinator_app
from oblit_swarm.crypto import KeyPair, sha256_bytes
from oblit_swarm.dag import build_task_dag
from oblit_swarm.exporter import export_study_from_coordinator
from oblit_swarm.gui import create_gui_app
from oblit_swarm.hf_planner import build_study_spec, plan_partitions, resolve_local_model
from oblit_swarm.research_flows import _pool_baseline_metrics, generate_study_report
from oblit_swarm.resources import ResourceLimits
from oblit_swarm.science import (
    _aggregate_method_metrics,
    run_eval_partition,
    run_export,
    run_reload_verify,
)
from oblit_swarm.security import (
    build_ssl_context,
    safe_join,
    sanitize_csv_cell,
    sign_worker_request,
    validate_http_url,
)
from oblit_swarm.shard_cache import ShardCache, _headers_for_url, _open_checked_stream, _verify_for_url
from oblit_swarm.spec import (
    ModelSpec,
    RoutingBlock,
    ShardSpec,
    TokenizerFileSpec,
    save_oblit,
    sign_study,
)
from oblit_swarm.stage import PartitionStage
from oblit_swarm.store import RECEIPT_SIG_DOMAIN, CoordinatorStore, metrics_agree, validate_receipt_metrics
from oblit_swarm.worker import FatalWorkerError, SwarmWorker
from oblit_swarm.workflows import SUPPORTED_ARCHITECTURES, WORKFLOW_DEFINITIONS, composite_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_e2e_swarm import _LiveCoordinator, _build_sharded_qwen2_model


def _signed_headers(kp: KeyPair, method: str, path: str, body: bytes = b"", extra: dict[str, str] | None = None) -> dict[str, str]:
    h = sign_worker_request(kp, method, path, body, extra=extra)
    if body:
        h["Content-Type"] = "application/json"
    return h


def _make_tiny_study(tmp_path: Path, *, workflow_kind: str = "probe", witness_count: int = 1, compute_dtype: str = "bfloat16", **wf_kwargs):
    model_dir = _build_sharded_qwen2_model(tmp_path / "model")
    model = resolve_local_model(model_dir, repo_name="TestOrg/TinyQwen2", target_vram_mb=512, compute_dtype=compute_dtype)
    spec = build_study_spec(
        title="Security Test Study",
        model=model,
        workflow_kind=workflow_kind,
        witness_count=witness_count,
        compute_dtype=compute_dtype,
        n_prompts=wf_kwargs.pop("n_prompts", 4),
        eval_split=wf_kwargs.pop("eval_split", 2),
        prompt_batch_size=wf_kwargs.pop("prompt_batch_size", 2),
        **wf_kwargs,
    )
    key = KeyPair.generate()
    study = sign_study(spec, RoutingBlock(trackers=["https://tracker.example"]), key)
    return model_dir, study, key


# ---------------------------------------------------------------------------
# #1 Path traversal & identifier validation, #7 auto_map stripping
# ---------------------------------------------------------------------------
def test_spec_rejects_traversal_and_strips_auto_map(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        ShardSpec(filename="../../evil.safetensors", size_bytes=16, sha256="a" * 64)
    with pytest.raises(ValueError):
        ShardSpec(filename="sub/evil.safetensors", size_bytes=16, sha256="a" * 64)
    with pytest.raises(ValueError):
        TokenizerFileSpec(filename="../tokenizer.json", size_bytes=16, sha256="a" * 64)
    with pytest.raises(ValueError):
        safe_join(tmp_path, "..", "escape")

    shards = [ShardSpec(filename="s0.safetensors", size_bytes=16, sha256="a" * 64)]
    parts = plan_partitions(num_hidden_layers=2, shards=shards, weight_map={}, target_vram_mb=512)
    with pytest.raises(ValueError):
        ModelSpec(
            repo="../../evil",
            revision="main",
            model_type="qwen2",
            num_hidden_layers=2,
            hidden_size=32,
            vocab_size=64,
            shards=shards,
            partitions=parts,
        )
    with pytest.raises(ValueError):
        ModelSpec(
            repo="Org/Model",
            revision="../rev",
            model_type="qwen2",
            num_hidden_layers=2,
            hidden_size=32,
            vocab_size=64,
            shards=shards,
            partitions=parts,
        )

    m = ModelSpec(
        repo="Org/Model",
        revision="abcdef123456",
        model_type="qwen2",
        num_hidden_layers=2,
        hidden_size=32,
        vocab_size=64,
        config_json={"model_type": "qwen2", "auto_map": {"AutoModel": "evil.Code"}, "nested": {"auto_map": "x"}},
        shards=shards,
        partitions=parts,
    )
    assert "auto_map" not in m.config_json
    assert "auto_map" not in m.config_json["nested"]

    # Unsupported architectures must be blocked at study build time (#24).
    bad_m = m.model_copy(update={"model_type": "mamba"})
    with pytest.raises(ValueError, match="unsupported model_type"):
        build_study_spec(title="Bad Arch", model=bad_m, workflow_kind="probe")


# ---------------------------------------------------------------------------
# #2 HF token scoping, #12 CA cert scoping, #13 SSRF & redirect protection
# ---------------------------------------------------------------------------
def test_hf_token_ca_cert_and_ssrf_guards(tmp_path: Path) -> None:
    tok = "hf_secret_unit_test_value"
    assert _headers_for_url("https://huggingface.co/Qwen/M/resolve/abc/s.safetensors", tok) == {
        "Authorization": f"Bearer {tok}"
    }
    assert _headers_for_url("http://huggingface.co/Qwen/M/resolve/abc/s.safetensors", tok) == {}
    assert _headers_for_url("https://evil.example/s.safetensors", tok) == {}
    assert _headers_for_url("https://huggingface.co.evil.example/s.safetensors", tok) == {}

    # Custom CA cert must never override system/certifi CAs for huggingface.co (#12).
    assert _verify_for_url("https://huggingface.co/Qwen/M/resolve/abc/s.safetensors", "/nonexistent/ca.pem") is True
    assert build_ssl_context(True) is True

    # SSRF guards (#13): link-local metadata always refused; non-public IPs refused on redirects / public mode.
    with pytest.raises(ValueError):
        validate_http_url("http://169.254.169.254/latest/meta-data/", allow_private_http=True)
    with pytest.raises(ValueError):
        validate_http_url("https://127.0.0.1/secret", allow_private_http=False)
    with pytest.raises(ValueError):
        validate_http_url("http://example.com/file", allow_private_http=False)

    # Live redirect from localhost mirror to loopback/metadata IP must be rejected by _open_checked_stream.
    class _RedirectHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(302)
            self.send_header("Location", "http://127.0.0.1:9/internal")
            self.end_headers()

        def log_message(self, *args):
            pass

    srv = http.server.HTTPServer(("127.0.0.1", 0), _RedirectHandler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        with pytest.raises(ValueError, match="refusing"):
            _open_checked_stream(
                f"http://127.0.0.1:{port}/shard.safetensors",
                headers={},
                ca_cert=True,
                timeout=httpx.Timeout(5.0),
                allow_initial_private=True,
            )
    finally:
        srv.shutdown()
        srv.server_close()


# ---------------------------------------------------------------------------
# #3 XSS & CSP, #4 DNS rebinding / Origin / Token CSRF, #5 Signer trust
# ---------------------------------------------------------------------------
def test_gui_security_headers_dns_rebinding_csrf_and_xss(tmp_path: Path) -> None:
    app = create_gui_app(tmp_path / "gui-sec")
    tok = app.state.gui_token

    # DNS rebinding Host block (#4).
    evil_host = TestClient(app, base_url="http://attacker.rebind.example:8765")
    assert evil_host.get("/api/state").status_code == 403

    # Missing X-Oblit-Gui-Token on POST -> 403.
    c_notok = TestClient(app)
    assert c_notok.post("/api/worker/pause").status_code == 403

    # Cross-origin POST even with token -> 403.
    c_tok = TestClient(app, headers={"X-Oblit-Gui-Token": tok})
    assert c_tok.post("/api/worker/pause", headers={"Origin": "https://evil.example"}).status_code == 403

    # Valid loopback GET / returns strict CSP and zero inline scripts; app.js has zero innerHTML (#3).
    home = c_tok.get("/")
    assert home.status_code == 200
    assert "script-src 'self'" in home.headers.get("content-security-policy", "")
    assert "onclick=" not in home.text and "onchange=" not in home.text and "<script>" not in home.text
    js = c_tok.get("/static/app.js")
    assert js.status_code == 200
    assert ".innerHTML" not in js.text and "insertAdjacentHTML" not in js.text

    # HTML report escapes untrusted strings and serves sandboxed CSP; CSV neutralizes formulas (#3, #27).
    _, study, key = _make_tiny_study(tmp_path / "xss", workflow_kind="probe")
    xss_spec = study.spec.model_copy(update={"title": "<script>alert(1)</script>=CMD()"})
    xss_study = sign_study(xss_spec, RoutingBlock(trackers=["https://tracker.example"]), key)
    rep = generate_study_report(
        study_status={
            "study_id": xss_study.study_id,
            "title": xss_study.spec.title,
            "model_repo": xss_study.spec.model.repo,
            "workflow_kind": "probe",
            "status": "completed",
            "verified_tasks": 1,
            "total_tasks": 1,
            "stages": {},
        },
        task_records=[],
        distill_meta={},
        ablation_summary=[{"strategy": "=1+1", "component": "<img src=x onerror=alert(1)>", "perplexity": 5.0, "perplexity_delta": 0.1, "perplexity_pct_change": 2.0, "kl_divergence": 0.01}],
    )
    assert "<script>alert(1)</script>" not in rep["report_html"]
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in rep["report_html"]
    assert "<img src=x" not in rep["report_html"]
    assert sanitize_csv_cell("=SUM(A1)") == "'=SUM(A1)"
    assert sanitize_csv_cell("+cmd") == "'+cmd"
    assert "'=1+1" in rep["results_csv"]

    coord = create_coordinator_app(tmp_path / "coord-csp")
    cc = TestClient(coord)
    cc.post("/v1/studies", json=xss_study.model_dump(mode="json"))
    r_html = cc.get(f"/v1/studies/{xss_study.study_id}/report.html")
    assert r_html.status_code == 200
    assert r_html.headers.get("content-security-policy") == "sandbox"
    assert "<script>alert(1)</script>" not in r_html.text

    # Signer trust check (#5): trusted key marked True, unknown key marked False.
    oblit_p = save_oblit(study, tmp_path / "s.oblit")
    app_trusted = create_gui_app(tmp_path / "gui-trust", trusted_org_pubkeys={key.public_hex})
    ct = TestClient(app_trusted, headers={"X-Oblit-Gui-Token": app_trusted.state.gui_token})
    opened_t = ct.post("/api/study/open", json={"path": str(oblit_p)})
    assert opened_t.status_code == 200 and opened_t.json()["signer_trusted"] is True

    opened_u = c_tok.post("/api/study/open", json={"path": str(oblit_p)})
    assert opened_u.status_code == 200 and opened_u.json()["signer_trusted"] is False


# ---------------------------------------------------------------------------
# #6 Malicious coordinator assignment validation, #8 blob digest check, #9 disk cap, #10 pinned tokenizer
# ---------------------------------------------------------------------------
def test_worker_validates_assignments_disk_cap_and_pinned_tokenizer(tmp_path: Path) -> None:
    model_dir, study, key = _make_tiny_study(tmp_path / "wval", workflow_kind="probe")
    w = SwarmWorker(
        study,
        state_dir=tmp_path / "wstate",
        limits=ResourceLimits(cpu_cores=2, ram_gb=8, gpu_vram_gb=4, disk_gb=1),
        device_override="cpu",
    )
    dag = build_task_dag(study)
    t0 = dag[0]
    good_assign = {
        "study_id": study.study_id,
        "task_id": t0.task_id,
        "stage": t0.stage,
        "shards": list(t0.shards),
        "payload": dict(t0.payload),
    }
    shards, payload = w._validate_assignment(good_assign)
    assert shards == list(t0.shards) and payload["prompts"] == t0.payload["prompts"]

    # Altered prompts -> FatalWorkerError (#6).
    tampered_prompts = {**good_assign, "payload": {**t0.payload, "prompts": [{"id": "x", "text": "evil"}]}}
    with pytest.raises(FatalWorkerError, match="prompts"):
        w._validate_assignment(tampered_prompts)

    # Altered layers -> FatalWorkerError (#6).
    tampered_layers = {**good_assign, "payload": {**t0.payload, "first_layer": 99}}
    with pytest.raises(FatalWorkerError, match="first_layer"):
        w._validate_assignment(tampered_layers)

    # Unknown task_id -> FatalWorkerError (#6).
    with pytest.raises(FatalWorkerError, match="unknown task"):
        w._validate_assignment({**good_assign, "task_id": "injected:task"})

    # Hard disk_gb cap raises OSError when incoming exceeds cap (#9).
    cache = ShardCache(tmp_path / "tiny-cache", max_bytes=64 * 1024 * 1024)
    with pytest.raises(OSError, match="disk_gb limit exceeded"):
        cache.enforce_budget(128 * 1024 * 1024)

    # Pinned tokenizer verification (#10): includes chat_template.jinja and rejects tampered SHA-256.
    tok_dir = tmp_path / "tok-model"
    _build_sharded_qwen2_model(tok_dir)
    (tok_dir / "tokenizer.json").write_text('{"version":"1.0"}', encoding="utf-8")
    (tok_dir / "chat_template.jinja").write_text("{{ message }}", encoding="utf-8")
    m_tok = resolve_local_model(tok_dir, repo_name="TestOrg/TokPin", target_vram_mb=512)
    pinned_names = {tf.filename for tf in m_tok.tokenizer_files}
    assert {"tokenizer.json", "chat_template.jinja"}.issubset(pinned_names)

    spec_tok = build_study_spec(title="Tok Pin", model=m_tok, workflow_kind="probe", n_prompts=2, eval_split=2)
    study_tok = sign_study(spec_tok, RoutingBlock(trackers=["https://tracker.example"]), key)
    out_tok = cache.ensure_tokenizer_dir(study_tok, local_source_dir=tok_dir)
    assert out_tok is not None and (out_tok / "chat_template.jinja").is_file()

    # Corrupt local tokenizer file and force re-fetch -> must fail SHA-256 check!
    (tok_dir / "chat_template.jinja").write_text("TAMPERED", encoding="utf-8")
    cache2 = ShardCache(tmp_path / "tok-cache-2", max_bytes=256 * 1024 * 1024)
    with pytest.raises(RuntimeError, match="failed to fetch verified tokenizer file"):
        cache2.ensure_tokenizer_dir(study_tok, local_source_dir=tok_dir)


# ---------------------------------------------------------------------------
# #11 Privacy, #14 error preservation, #15 compute_class, #16 default plan fit & ineligible_reason
# ---------------------------------------------------------------------------
def test_privacy_default_limits_and_compute_class_preference(tmp_path: Path) -> None:
    model_dir, study, _ = _make_tiny_study(tmp_path / "priv", workflow_kind="probe", witness_count=2)
    assert study.spec.workflow.verification.compute_dtype == "bfloat16"

    # Default plan_partitions must fit default ResourceLimits (8 GB VRAM, 12 GB RAM) (#16).
    default_lims = ResourceLimits()
    big_shards = [ShardSpec(filename=f"s{i}.safetensors", size_bytes=2_000_000_000, sha256=f"{i:064x}") for i in range(4)]
    wmap = {f"model.layers.{l}.mlp.down_proj.weight": big_shards[l // 4].filename for l in range(16)}
    parts = plan_partitions(
        num_hidden_layers=16,
        shards=big_shards,
        weight_map=wmap,
        target_vram_mb=int(default_lims.gpu_vram_gb * 1024),
        target_ram_mb=int(default_lims.ram_gb * 1024),
        compute_dtype="bfloat16",
    )
    assert all(p.estimated_vram_mb <= default_lims.gpu_vram_gb * 1024 for p in parts)
    assert all(p.estimated_ram_mb <= default_lims.ram_gb * 1024 for p in parts)

    # Privacy (#11) and ineligible_reason (#16) in CoordinatorStore.
    store = CoordinatorStore(tmp_path / "store-priv")
    store.register_study(study)
    k1 = KeyPair.generate()
    w1 = store.register_worker(
        pubkey=k1.public_hex,
        host_id="rand-host-1",
        display_name="worker-1",
        capabilities={"hostname": "secret-laptop.local", "gpu": {"available": True, "backend": "cuda"}},
        limits=ResourceLimits(cpu_cores=2, ram_gb=8, gpu_vram_gb=4, disk_gb=5).to_dict(),
    )["worker_id"]
    assert w1 == k1.public_hex

    # Too-low VRAM returns actionable ineligible_reason.
    assign, reason = store.claim_next_task_with_reason(
        study_id=study.study_id,
        worker_id=w1,
        limits={"cpu_cores": 1, "ram_gb": 0.01, "gpu_vram_gb": 0.0, "disk_gb": 0.01},
    )
    assert assign is None and reason is not None and "below open tasks" in reason

    # Claim with valid limits and confirm /status exposes neither lease_id nor hostname.
    a1 = store.claim_next_task(
        study_id=study.study_id,
        worker_id=w1,
        limits=ResourceLimits(cpu_cores=2, ram_gb=8, gpu_vram_gb=4, disk_gb=5).to_dict(),
    )
    assert a1 is not None
    status = store.get_study_status(study.study_id)
    raw_status = json.dumps(status)
    assert "secret-laptop.local" not in raw_status
    assert a1["lease_id"] not in raw_status
    assert len(status["workers"]) == 1 and "lease_id" not in status["workers"][0]
    assert len(status["active_leases"]) == 1 and "lease_id" not in status["active_leases"][0]

    # Run export manifest check: export_subdir is relative, never absolute host path (#11).
    exp_dir = tmp_path / "exp-out"
    shard_map = {s.filename: model_dir / s.filename for s in study.spec.model.shards}
    exp_bytes, exp_meta = run_export(study, shard_map, [], exp_dir, "failspy")
    exp_obj = json.loads(exp_bytes.decode("utf-8"))
    assert "export_dir" not in exp_obj and exp_obj["export_subdir"] == "exp-out"
    assert "export_dir" not in exp_meta and exp_meta["export_subdir"] == "exp-out"


# ---------------------------------------------------------------------------
# #17, #18, #19 Signed worker protocol, blob limits, lease ownership, atomic single-use receipt
# #20 Metric tampering, #21 Sign-invariant distill + witness_target, #22 Dispute failure + reset
# ---------------------------------------------------------------------------
def test_coordinator_signed_protocol_atomic_leases_metric_quorum_and_dispute_reset(tmp_path: Path) -> None:
    _, study, study_key = _make_tiny_study(tmp_path / "proto", workflow_kind="probe", witness_count=2)
    app = create_coordinator_app(
        tmp_path / "coord-proto",
        max_blob_mb=1,
        max_blob_store_gb=1.0,
    )
    tc = TestClient(app)
    assert tc.post("/v1/studies", json=study.model_dump(mode="json")).status_code == 200

    k1 = KeyPair.generate()
    k2 = KeyPair.generate()
    k3 = KeyPair.generate()
    k4 = KeyPair.generate()
    k5 = KeyPair.generate()

    # Unsigned register/poll/blob rejected with 401 (#17).
    reg_body = json.dumps(
        {"pubkey": k1.public_hex, "host_id": "h1", "display_name": "w1", "capabilities": {}, "limits": {}}
    ).encode()
    assert tc.post("/v1/workers/register", content=reg_body, headers={"Content-Type": "application/json"}).status_code == 401

    # Signed register succeeds, replay of exact same headers rejected with 401 (#17).
    h_reg = _signed_headers(k1, "POST", "/v1/workers/register", reg_body)
    assert tc.post("/v1/workers/register", content=reg_body, headers=h_reg).status_code == 200
    assert tc.post("/v1/workers/register", content=reg_body, headers=h_reg).status_code == 401

    for idx, kp in enumerate((k2, k3, k4, k5), start=2):
        rb = json.dumps(
            {"pubkey": kp.public_hex, "host_id": f"h{idx}", "display_name": f"w{idx}", "capabilities": {}, "limits": {}}
        ).encode()
        assert tc.post("/v1/workers/register", content=rb, headers=_signed_headers(kp, "POST", "/v1/workers/register", rb)).status_code == 200

    lims = ResourceLimits(cpu_cores=2, ram_gb=8, gpu_vram_gb=4, disk_gb=5).to_dict()
    pb1 = json.dumps({"study_id": study.study_id, "worker_id": k1.public_hex, "limits": lims, "cached_shards": []}).encode()
    a1 = tc.post("/v1/workers/poll", content=pb1, headers=_signed_headers(k1, "POST", "/v1/workers/poll", pb1)).json()["assignment"]
    assert a1 is not None
    lid1 = a1["lease_id"]

    # Worker 2 cannot heartbeat, release, or upload blob on Worker 1's lease (#17, #18).
    hb = json.dumps({"progress_pct": 10.0, "stage_note": "hijack"}).encode()
    assert tc.post(f"/v1/leases/{lid1}/heartbeat", content=hb, headers=_signed_headers(k2, "POST", f"/v1/leases/{lid1}/heartbeat", hb)).status_code == 403
    rel = json.dumps({"reason": "hijack"}).encode()
    assert tc.post(f"/v1/leases/{lid1}/release", content=rel, headers=_signed_headers(k2, "POST", f"/v1/leases/{lid1}/release", rel)).status_code == 403

    good_blob = save_st_bytes({"x": torch.ones(4, dtype=torch.float32)})
    good_dig = sha256_bytes(good_blob)
    assert tc.put(
        "/v1/blobs",
        content=good_blob,
        headers=_signed_headers(k2, "PUT", "/v1/blobs", b"", {"X-Oblit-Lease-Id": lid1, "X-Oblit-Content-Sha256": good_dig}),
    ).status_code == 403

    # Oversized blob rejected with 413 (#18).
    oversized = b"x" * (2 * 1024 * 1024)
    assert tc.put(
        "/v1/blobs",
        content=oversized,
        headers=_signed_headers(k1, "PUT", "/v1/blobs", b"", {"X-Oblit-Lease-Id": lid1, "X-Oblit-Content-Sha256": sha256_bytes(oversized)}),
    ).status_code == 413

    # Upload valid blob with k1, submit receipt, and confirm atomic single-use lease blocks replay (#19).
    up1 = tc.put(
        "/v1/blobs",
        content=good_blob,
        headers=_signed_headers(k1, "PUT", "/v1/blobs", b"", {"X-Oblit-Lease-Id": lid1, "X-Oblit-Content-Sha256": good_dig}),
    )
    assert up1.status_code == 200 and up1.json()["digest"] == good_dig

    m1 = {"layers": [0, 2], "prompt_count": 2, "refusal_rate": 0.1, "kl_divergence": 0.05, "perplexity": 4.0, "is_terminal": False}
    sig1 = k1.sign_object(RECEIPT_SIG_DOMAIN, {"study_id": study.study_id, "task_id": a1["task_id"], "output_digest": good_dig, "metrics": m1})
    s1 = tc.post(f"/v1/leases/{lid1}/submit", json={"worker_pubkey": k1.public_hex, "output_digest": good_dig, "metrics": m1, "signature": sig1})
    assert s1.status_code == 200 and s1.json()["settled"] is False

    # Re-submitting same lease MUST fail (#19).
    s1_dup = tc.post(f"/v1/leases/{lid1}/submit", json={"worker_pubkey": k1.public_hex, "output_digest": good_dig, "metrics": m1, "signature": sig1})
    assert s1_dup.status_code == 400

    # Worker 2 submits SAME blob digest but TAMPERED metrics -> must dispute instead of settling (#20)!
    pb2 = json.dumps({"study_id": study.study_id, "worker_id": k2.public_hex, "limits": lims, "cached_shards": []}).encode()
    a2 = tc.post("/v1/workers/poll", content=pb2, headers=_signed_headers(k2, "POST", "/v1/workers/poll", pb2)).json()["assignment"]
    assert a2["task_id"] == a1["task_id"]
    m2_bad = {**m1, "refusal_rate": 0.95}
    sig2 = k2.sign_object(RECEIPT_SIG_DOMAIN, {"study_id": study.study_id, "task_id": a2["task_id"], "output_digest": good_dig, "metrics": m2_bad})
    s2 = tc.post(f"/v1/leases/{a2['lease_id']}/submit", json={"worker_pubkey": k2.public_hex, "output_digest": good_dig, "metrics": m2_bad, "signature": sig2})
    assert s2.status_code == 200 and s2.json()["settled"] is False
    assert tc.get(f"/v1/studies/{study.study_id}/tasks/{a1['task_id']}").json()["status"] == "disputed"

    # Exhaust max_dispute_witnesses (default 3 -> total 5 receipts, all conflicting) -> task & study become failed (#22).
    for idx, kp in enumerate((k3, k4, k5), start=3):
        pb = json.dumps({"study_id": study.study_id, "worker_id": kp.public_hex, "limits": lims, "cached_shards": []}).encode()
        ak = tc.post("/v1/workers/poll", content=pb, headers=_signed_headers(kp, "POST", "/v1/workers/poll", pb)).json()["assignment"]
        assert ak is not None and ak["task_id"] == a1["task_id"]
        b_diff = save_st_bytes({"x": torch.full((4,), float(idx * 100.0))})
        d_diff = sha256_bytes(b_diff)
        tc.put(
            "/v1/blobs",
            content=b_diff,
            headers=_signed_headers(kp, "PUT", "/v1/blobs", b"", {"X-Oblit-Lease-Id": ak["lease_id"], "X-Oblit-Content-Sha256": d_diff}),
        ).raise_for_status()
        mk = {**m1, "refusal_rate": 0.2 * idx}
        sigk = kp.sign_object(RECEIPT_SIG_DOMAIN, {"study_id": study.study_id, "task_id": ak["task_id"], "output_digest": d_diff, "metrics": mk})
        tc.post(f"/v1/leases/{ak['lease_id']}/submit", json={"worker_pubkey": kp.public_hex, "output_digest": d_diff, "metrics": mk, "signature": sigk}).raise_for_status()

    t_failed = tc.get(f"/v1/studies/{study.study_id}/tasks/{a1['task_id']}").json()
    st_failed = tc.get(f"/v1/studies/{study.study_id}/status").json()
    assert t_failed["status"] == "failed"
    assert st_failed["status"] == "failed" and st_failed["status_reason"]

    # Unsigned or wrong-key task reset must be rejected; study org_pubkey signed reset succeeds (#22).
    reset_path = f"/v1/studies/{study.study_id}/tasks/{a1['task_id']}/reset"
    assert tc.post(reset_path).status_code == 401
    assert tc.post(reset_path, headers=_signed_headers(k1, "POST", reset_path, b"")).status_code == 403
    r_reset = tc.post(reset_path, headers=_signed_headers(study_key, "POST", reset_path, b""))
    assert r_reset.status_code == 200 and r_reset.json()["epoch"] == 1 and r_reset.json()["status"] == "pending"
    assert tc.get(f"/v1/studies/{study.study_id}/status").json()["status"] == "active"

    # Malformed/NaN metrics rejected by validate_receipt_metrics (#27).
    with pytest.raises(ValueError, match="non-finite"):
        validate_receipt_metrics("evaluate", {"refusal_rate": float("nan")})
    with pytest.raises(ValueError, match="finite number"):
        validate_receipt_metrics("evaluate", {"refusal_rate": "bad"})
    assert metrics_agree({"winner": "surgical"}, {"winner": "failspy"}, atol=0.02, rtol=0.02) is False


# ---------------------------------------------------------------------------
# #21 Witness targets on deciding stages & sign-invariant SVD comparison
# ---------------------------------------------------------------------------
def test_deciding_stage_witness_targets_and_sign_invariant_subspaces(tmp_path: Path) -> None:
    _, study, _ = _make_tiny_study(tmp_path / "wt", workflow_kind="tournament", methods=["failspy", "surgical"], witness_count=2)
    dag = {t.task_id: t for t in build_task_dag(study)}
    assert dag["distill:failspy"].witness_target == 2
    assert dag["eval:stock:b0:p0"].witness_target == 2
    assert dag["tournament_select"].witness_target == 2
    assert dag["reload:p1"].witness_target == 2

    bs = BlobStore(tmp_path / "sign-blobs")
    v = torch.nn.functional.normalize(torch.randn(16, dtype=torch.float32), dim=-1)
    q = torch.linalg.qr(torch.randn(16, 2), mode="reduced").Q.T.contiguous()
    d_pos = bs.put(save_st_bytes({"direction.l0": v, "subspace.l0": q}))
    d_neg = bs.put(save_st_bytes({"direction.l0": -v, "subspace.l0": -q}))
    assert outputs_agree(d_pos, d_neg, bs, atol=0.02, rtol=0.02) is True

    # Orthogonal vector still rejected!
    orth = torch.nn.functional.normalize(torch.randn(16, dtype=torch.float32) - v * 0.0, dim=-1)
    orth = torch.nn.functional.normalize(orth - torch.dot(orth, v) * v, dim=-1)
    d_orth = bs.put(save_st_bytes({"direction.l0": orth, "subspace.l0": q}))
    assert outputs_agree(d_pos, d_orth, bs, atol=0.02, rtol=0.02) is False


# ---------------------------------------------------------------------------
# #23 Real perplexity, #44/#52 Batch-size invariance, #45 abliterate DAG, #46 study_preset DAG
# #50 NaN/Inf rejection, #51 reload_agreed=False -> study failed
# ---------------------------------------------------------------------------
def test_science_correctness_batch_invariance_dags_nan_and_reload_failure(tmp_path: Path) -> None:
    # #44 & #52: batch-size invariance on _aggregate_method_metrics and _pool_baseline_metrics.
    b_full = [
        {
            "has_harmful": True, "has_harmless": True,
            "harmful_count": 3, "harmless_count": 3,
            "refusal_sum": 0.9, "stock_refusal_sum": 2.4,
            "kl_harmless_sum": 0.3, "kl_harmless_count": 3,
            "kl_all_sum": 1.2, "kl_all_count": 6,
            "nll_harmless_sum": 18.0, "nll_harmless_tokens": 12,
            "nll_all_sum": 36.0, "nll_all_tokens": 24,
            "valid_prompts": 6, "prompt_count": 6, "degenerate_count": 0,
            "spectral_certification": "GREEN",
        }
    ]
    b_uneven = [
        {
            "has_harmful": True, "has_harmless": True,
            "harmful_count": 3, "harmless_count": 1,
            "refusal_sum": 0.9, "stock_refusal_sum": 2.4,
            "kl_harmless_sum": 0.05, "kl_harmless_count": 1,
            "kl_all_sum": 0.95, "kl_all_count": 4,
            "nll_harmless_sum": 4.0, "nll_harmless_tokens": 4,
            "nll_all_sum": 22.0, "nll_all_tokens": 16,
            "valid_prompts": 4, "prompt_count": 4, "degenerate_count": 0,
            "spectral_certification": "GREEN",
        },
        {
            "has_harmful": False, "has_harmless": True,
            "harmful_count": 0, "harmless_count": 2,
            "refusal_sum": 0.0, "stock_refusal_sum": 0.0,
            "kl_harmless_sum": 0.25, "kl_harmless_count": 2,
            "kl_all_sum": 0.25, "kl_all_count": 2,
            "nll_harmless_sum": 14.0, "nll_harmless_tokens": 8,
            "nll_all_sum": 14.0, "nll_all_tokens": 8,
            "valid_prompts": 2, "prompt_count": 2, "degenerate_count": 0,
            "spectral_certification": "INCONCLUSIVE",
        },
    ]
    agg_full = _aggregate_method_metrics(b_full)
    agg_uneven = _aggregate_method_metrics(b_uneven)
    assert agg_full["refusal_rate"] == agg_uneven["refusal_rate"]
    assert agg_full["kl_divergence"] == agg_uneven["kl_divergence"]
    assert agg_full["perplexity"] == agg_uneven["perplexity"]
    assert composite_score(agg_full) == composite_score(agg_uneven)
    assert _pool_baseline_metrics(b_full) == _pool_baseline_metrics(b_uneven)

    # #45: abliterate DAG wires export after eval and terminal reload after eval.
    _, abl_study, _ = _make_tiny_study(tmp_path / "abl", workflow_kind="abliterate", methods=["failspy"])
    abl_dag = {t.task_id: t for t in build_task_dag(abl_study)}
    assert any(d.startswith("eval:failspy:") for d in abl_dag["export"].depends_on)
    assert any(d.startswith("eval:failspy:") for d in abl_dag["reload:p1"].depends_on)

    # #46: study_preset with eval_split=6, prompt_batch_size=4 matches eval:stock:b0 prompts to ablate prompts exactly.
    _, preset_study, _ = _make_tiny_study(
        tmp_path / "preset",
        workflow_kind="study_preset",
        preset="quick",
        n_prompts=8,
        eval_split=6,
        prompt_batch_size=4,
    )
    p_dag = {t.task_id: t for t in build_task_dag(preset_study)}
    stock_prompts = p_dag["eval:stock:b0:p0"].payload["prompts"]
    ablate_task = next(t for t in p_dag.values() if t.stage == "ablation_sweep")
    assert ablate_task.payload["prompts"] == stock_prompts

    # #50: NaN/Inf rejected even when both digests are equal!
    bs = BlobStore(tmp_path / "nan-blobs")
    nan_blob = save_st_bytes({"logits.eval_0": torch.tensor([1.0, float("nan"), 0.5])})
    d_nan = bs.put(nan_blob)
    assert validate_blob_finite(bs.path_for(d_nan)) is False
    assert outputs_agree(d_nan, d_nan, bs, atol=0.02, rtol=0.02) is False

    # #50 & #45: run_eval_partition and run_reload_verify reject missing/NaN references.
    model_dir, study_ev, _ = _make_tiny_study(tmp_path / "nan-ev", workflow_kind="abliterate", methods=["failspy"])
    p0_shards = [model_dir / fn for fn in study_ev.spec.model.partitions[0].shards]
    p1_shards = [model_dir / fn for fn in study_ev.spec.model.partitions[1].shards]
    prompts = [{"id": "eval_0", "text": "hello world test", "is_harmful": False}]
    b0, _ = run_eval_partition(study_ev, p0_shards, {"first_layer": 0, "end_layer": 2, "prompts": prompts}, edit_blob=None, predecessor_blob=None)
    with pytest.raises(ValueError, match="non-finite"):
        run_eval_partition(
            study_ev,
            p1_shards,
            {"first_layer": 2, "end_layer": 4, "prompts": prompts},
            edit_blob=None,
            predecessor_blob=b0,
            stock_logits_blob=nan_blob,
        )
    with pytest.raises(ValueError, match="requires settled reference"):
        run_reload_verify(
            study_ev,
            {"winner_method": "failspy", "export_subdir": "none"},
            {"first_layer": 2, "end_layer": 4, "prompts": prompts},
            predecessor_blob=b0,
            reference_eval_blob=None,
            export_root=tmp_path,
            fallback_shard_paths=p1_shards,
            fallback_edit_blobs=[],
        )

    # #51: terminal reload_verify with reload_agreed=False marks study FAILED (never completed) & reports it.
    store = CoordinatorStore(tmp_path / "store-relfail")
    store.register_study(study_ev)
    kp = KeyPair.generate()
    wid = store.register_worker(pubkey=kp.public_hex, host_id="h1", display_name="w1", capabilities={}, limits={})["worker_id"]
    with store._connect() as con:
        con.execute("BEGIN IMMEDIATE")
        con.execute("UPDATE tasks SET status='verified' WHERE study_id=? AND task_id != 'reload:p1'", (study_ev.study_id,))
        con.execute("UPDATE tasks SET status='pending' WHERE study_id=? AND task_id='reload:p1'", (study_ev.study_id,))
        con.execute("COMMIT")
    assign = store.claim_next_task(study_id=study_ev.study_id, worker_id=wid, limits=ResourceLimits(cpu_cores=2, ram_gb=8, gpu_vram_gb=4, disk_gb=5).to_dict())
    assert assign and assign["task_id"] == "reload:p1"
    ok_dig = store.blobs.put(save_st_bytes({"logits.eval_0": torch.zeros(256)}))
    fail_metrics = {"layers": [2, 4], "is_terminal": True, "reload_agreed": False, "max_abs_diff": 2.5, "min_cosine": 0.4, "compared_prompts": 1}
    sig = kp.sign_object(RECEIPT_SIG_DOMAIN, {"study_id": study_ev.study_id, "task_id": "reload:p1", "output_digest": ok_dig, "metrics": fail_metrics})
    store.submit_receipt(lease_id=assign["lease_id"], worker_pubkey=kp.public_hex, output_digest=ok_dig, metrics=fail_metrics, signature=sig)
    st = store.get_study_status(study_ev.study_id)
    assert st["status"] == "failed" and "reload verification failed" in (st["status_reason"] or "")
    rep = store.build_study_report(study_ev.study_id)
    assert rep["results_json"]["reload_verification"]["reload_agreed"] is False


# ---------------------------------------------------------------------------
# #26 Local model export from coordinator verified blobs
# ---------------------------------------------------------------------------
def test_export_study_from_coordinator_materializes_verified_model(tmp_path: Path) -> None:
    model_dir = _build_sharded_qwen2_model(tmp_path / "m-exp")
    coord = _LiveCoordinator(tmp_path / "coord-exp", mirror_dir=model_dir)
    coord.start()
    try:
        model = resolve_local_model(model_dir, repo_name="TestOrg/ExportTest", target_vram_mb=512)
        spec = build_study_spec(
            title="Export E2E",
            model=model,
            workflow_kind="abliterate",
            methods=["failspy"],
            n_prompts=4,
            eval_split=2,
            prompt_batch_size=2,
            witness_count=1,
        )
        study = sign_study(spec, RoutingBlock(trackers=[coord.url], mirrors=[f"{coord.url}/v1/mirror"]), KeyPair.generate())
        oblit = save_oblit(study, tmp_path / "exp.oblit")
        httpx.post(f"{coord.url}/v1/studies", json=study.model_dump(mode="json")).raise_for_status()

        w = SwarmWorker(
            study,
            state_dir=tmp_path / "w-exp",
            limits=ResourceLimits(cpu_cores=2, ram_gb=8, gpu_vram_gb=4, disk_gb=5),
            host_id="host-exp",
            export_root=tmp_path / "worker-exports",
            device_override="cpu",
            poll_interval_s=0.05,
        )
        final = w.run_until_complete(max_idle_polls=20)
        assert final["status"] == "completed", final

        # Export cleanly to an unrelated destination directory using only the coordinator + .oblit!
        out_dir = tmp_path / "organizer-exported-model"
        res = export_study_from_coordinator(coord.url, study.study_id, out_dir, cache_dir=tmp_path / "exp-cache")
        assert res["winner_method"] == "failspy"
        assert (out_dir / "config.json").is_file()
        assert (out_dir / "model.safetensors.index.json").is_file()
        assert res["edited_tensor_count"] > 0
        for shard in study.spec.model.shards:
            assert (out_dir / shard.filename).is_file()
    finally:
        coord.stop()


# ---------------------------------------------------------------------------
# #24 Bit-exact partitioned parity across all 12 supported architectures
# (including Gemma2 embedding scale + softcap, sliding window, fused + unfused HF MoE)
# ---------------------------------------------------------------------------
def _make_arch_model(arch: str, variant: str):
    torch.manual_seed(17)
    base = dict(vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64)
    if arch == "qwen2":
        return Qwen2ForCausalLM(Qwen2Config(**base, tie_word_embeddings=False))
    if arch == "qwen3":
        return Qwen3ForCausalLM(Qwen3Config(**base, head_dim=8, tie_word_embeddings=False))
    if arch == "llama":
        return LlamaForCausalLM(LlamaConfig(**base, tie_word_embeddings=False))
    if arch == "mistral":
        return MistralForCausalLM(MistralConfig(**base, sliding_window=2, tie_word_embeddings=False))
    if arch == "gemma2":
        return Gemma2ForCausalLM(Gemma2Config(**base, head_dim=8, sliding_window=2, final_logit_softcapping=30.0))
    if arch == "phi3":
        return Phi3ForCausalLM(Phi3Config(**base, sliding_window=2, pad_token_id=0, eos_token_id=1, tie_word_embeddings=False))
    if arch == "qwen2_moe":
        return Qwen2MoeForCausalLM(Qwen2MoeConfig(**base, moe_intermediate_size=32, shared_expert_intermediate_size=32, num_experts=4, num_experts_per_tok=2, decoder_sparse_step=1, tie_word_embeddings=False))
    if arch == "qwen3_moe":
        return Qwen3MoeForCausalLM(Qwen3MoeConfig(**base, head_dim=8, moe_intermediate_size=32, num_experts=4, num_experts_per_tok=2, decoder_sparse_step=1, tie_word_embeddings=False))
    if arch == "mixtral":
        return MixtralForCausalLM(MixtralConfig(**base, num_local_experts=4, num_experts_per_tok=2, sliding_window=2, tie_word_embeddings=False))
    if arch == "deepseek_v2":
        ds2 = {**base, "num_key_value_heads": 4}
        return DeepseekV2ForCausalLM(DeepseekV2Config(**ds2, moe_intermediate_size=32, n_routed_experts=4, n_shared_experts=1, num_experts_per_tok=2, first_k_dense_replace=1, kv_lora_rank=8, qk_nope_head_dim=4, qk_rope_head_dim=4, v_head_dim=8, tie_word_embeddings=False))
    if arch == "deepseek_v3":
        ds3 = {**base, "num_key_value_heads": 4}
        return DeepseekV3ForCausalLM(DeepseekV3Config(**ds3, moe_intermediate_size=32, n_routed_experts=4, n_shared_experts=1, num_experts_per_tok=2, n_group=2, topk_group=1, first_k_dense_replace=1, kv_lora_rank=8, q_lora_rank=8, qk_nope_head_dim=4, qk_rope_head_dim=4, v_head_dim=8, tie_word_embeddings=False))
    if arch == "olmoe":
        return OlmoeForCausalLM(OlmoeConfig(**base, num_experts=4, num_experts_per_tok=2, tie_word_embeddings=False))
    raise AssertionError(arch)


def _unfuse_moe_state_dict(sd: dict[str, torch.Tensor], arch: str) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        if k.endswith(".mlp.experts.gate_up_proj"):
            prefix = k[: -len("mlp.experts.gate_up_proj")]
            half = v.shape[1] // 2
            for e in range(v.shape[0]):
                if arch == "mixtral":
                    out[f"{prefix}block_sparse_moe.experts.{e}.w1.weight"] = v[e, :half].contiguous()
                    out[f"{prefix}block_sparse_moe.experts.{e}.w3.weight"] = v[e, half:].contiguous()
                else:
                    out[f"{prefix}mlp.experts.{e}.gate_proj.weight"] = v[e, :half].contiguous()
                    out[f"{prefix}mlp.experts.{e}.up_proj.weight"] = v[e, half:].contiguous()
        elif k.endswith(".mlp.experts.down_proj"):
            prefix = k[: -len("mlp.experts.down_proj")]
            for e in range(v.shape[0]):
                if arch == "mixtral":
                    out[f"{prefix}block_sparse_moe.experts.{e}.w2.weight"] = v[e].contiguous()
                else:
                    out[f"{prefix}mlp.experts.{e}.down_proj.weight"] = v[e].contiguous()
        elif arch == "mixtral" and k.endswith(".mlp.gate.weight"):
            prefix = k[: -len("mlp.gate.weight")]
            out[f"{prefix}block_sparse_moe.gate.weight"] = v.contiguous()
        else:
            out[k] = v.contiguous()
    return out


@pytest.mark.parametrize(
    "arch,variant",
    [(a, "fused") for a in sorted(SUPPORTED_ARCHITECTURES)]
    + [("mixtral", "unfused"), ("qwen2_moe", "unfused"), ("deepseek_v3", "unfused"), ("olmoe", "unfused")],
)
def test_all_12_architectures_partitioned_exact_parity(tmp_path: Path, arch: str, variant: str) -> None:
    model = _make_arch_model(arch, variant).eval()
    sd = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    if getattr(model.config, "tie_word_embeddings", False) and "lm_head.weight" in sd:
        del sd["lm_head.weight"]
    if variant == "unfused":
        sd = _unfuse_moe_state_dict(sd, arch)

    mdir = tmp_path / f"{arch}-{variant}"
    mdir.mkdir(parents=True)
    save_st_file(sd, str(mdir / "model.safetensors"))
    model.config.save_pretrained(mdir)

    mspec = resolve_local_model(mdir, repo_name=f"Parity/{arch}", target_vram_mb=512, compute_dtype="float32")
    spec = build_study_spec(title=f"Parity {arch}", model=mspec, workflow_kind="probe", compute_dtype="float32", n_prompts=2, eval_split=2)
    study = sign_study(spec, RoutingBlock(trackers=["https://tracker.example"]), KeyPair.generate())

    ids = torch.tensor([[3, 7, 11, 19, 5]], dtype=torch.long)
    with torch.no_grad():
        ref_logits = model(input_ids=ids).logits[0, -1].to(torch.float32)

    shard_paths = [mdir / "model.safetensors"]
    # Split 3-layer model at odd layer index (0..1, 1..3) to test real global layer_idx & sliding window / MoE routing!
    s0 = PartitionStage(study, shard_paths, 0, 1, need_logits=False, device="cpu", compute_dtype="float32")
    s1 = PartitionStage(study, shard_paths, 1, 3, need_logits=True, device="cpu", compute_dtype="float32")
    h, _ = s0.forward(ids)
    got_logits, _, nll_sum, nll_toks = s1.forward_with_nll(h, ids)
    max_diff = float((got_logits - ref_logits).abs().max().item())
    assert max_diff < 1e-4, f"{arch} ({variant}) max_abs_diff={max_diff}"
    assert nll_toks == ids.shape[1] - 1 and math.isfinite(nll_sum) and nll_sum > 0.0


# ---------------------------------------------------------------------------
# #28 License/NOTICE & #29 Docs sync with code
# ---------------------------------------------------------------------------
def test_license_notice_and_docs_match_code() -> None:
    repo = Path(__file__).resolve().parents[1]
    lic = (repo / "LICENSE").read_text(encoding="utf-8")
    notice = (repo / "NOTICE").read_text(encoding="utf-8")
    pyproject = (repo / "pyproject.toml").read_text(encoding="utf-8")
    readme = (repo / "README.md").read_text(encoding="utf-8")
    spec_doc = (repo / "docs" / "OBLIT-SPEC.md").read_text(encoding="utf-8")

    assert "GNU AFFERO GENERAL PUBLIC LICENSE" in lic
    assert "acfd373" in notice and "OBLITERATUS" in notice
    assert "AGPL-3.0-or-later" in pyproject

    for wf_key in WORKFLOW_DEFINITIONS:
        assert wf_key in readme, f"workflow {wf_key!r} missing from README.md"
        assert wf_key in spec_doc, f"workflow {wf_key!r} missing from docs/OBLIT-SPEC.md"
    for flag in ("--compute-dtype", "--hf-token", "--ca-cert", "oblit export"):
        assert flag in readme, f"{flag!r} missing from README.md"
