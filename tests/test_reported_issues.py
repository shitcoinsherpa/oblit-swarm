"""Regression tests for behavior reported in the issue tracker."""

from __future__ import annotations

import copy
import csv
import http.server
import io
import json
import socket
import threading
from collections.abc import Iterator
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
import torch
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID
from transformers import AutoConfig, AutoModelForCausalLM

from oblit_swarm import cli, shard_cache
from oblit_swarm.crypto import KeyPair, sha256_bytes
from oblit_swarm.dag import build_task_dag
from oblit_swarm.hf_planner import build_study_spec, plan_partitions
from oblit_swarm.research_flows import generate_study_report
from oblit_swarm.resources import ResourceLimits
from oblit_swarm.shard_cache import ShardCache
from oblit_swarm.spec import ModelSpec, OblitStudy, RoutingBlock, ShardSpec, describe_study, require_path_component, save_oblit, sign_study
from oblit_swarm.stage import PartitionStage
from oblit_swarm.worker import SwarmWorker
from oblit_swarm.workflows import SUPPORTED_ARCHITECTURES

MIB = 1024 * 1024


def _study(*, kind: str = "probe", model_type: str = "qwen2", size: int = 1024, title: str = "T") -> OblitStudy:
    shards = [ShardSpec(filename="s0.safetensors", size_bytes=size, sha256="a" * 64)]
    model = ModelSpec(
        repo="example/T",
        revision="abc",
        model_type=model_type,
        num_hidden_layers=2,
        hidden_size=32,
        vocab_size=64,
        shards=shards,
        partitions=plan_partitions(num_hidden_layers=2, shards=shards, weight_map={}, target_vram_mb=512),
    )
    spec = build_study_spec(title=title, model=model, workflow_kind=kind, n_prompts=5, eval_split=2, org_name="Some Org")
    return sign_study(spec, RoutingBlock(trackers=["https://tracker.example"]), KeyPair.generate())


def _self_signed_ca() -> bytes:
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "private test CA")])
    now = datetime.now(timezone.utc)
    cert = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now)
        .not_valid_after(now + timedelta(days=1))
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .sign(key, hashes.SHA256())
    )
    return cert.public_bytes(serialization.Encoding.PEM)


@pytest.fixture
def server() -> Iterator[tuple[str, dict[str, Any]]]:
    """Local HTTP server; state maps a path to (status, headers, body) and records requested paths."""
    state: dict[str, Any] = {"seen": []}

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            state["seen"].append(self.path)
            status, headers, body = state.get(self.path, (404, {}, b""))
            self.send_response(status)
            for k, v in headers.items():
                self.send_header(k, v)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            try:
                self.wfile.write(body)
            except OSError:
                pass

        def log_message(self, *args: Any) -> None:
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}", state
    srv.shutdown()
    srv.server_close()


# --- signer and join (#5, #11, #14) ---------------------------------------


def test_join_describes_the_study_and_marks_unknown_signers() -> None:
    study = _study(title="Nice\x1b[2Jstudy\nSigner:   Trusted (trusted key)")
    text = describe_study(study, trusted=False)
    assert "UNKNOWN key" in text and "tracker.example" in text and "example/T" in text
    assert "\x1b" not in text and len(text.splitlines()) == 6
    assert "UNKNOWN" not in describe_study(study, trusted=True)


def test_join_asks_before_running_a_study_from_an_unknown_signer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = save_oblit(_study(), tmp_path / "s.oblit") or tmp_path / "s.oblit"
    monkeypatch.setattr(cli.sys.stdin, "isatty", lambda: True, raising=False)
    monkeypatch.setattr("builtins.input", lambda prompt: "n")
    monkeypatch.setattr(cli, "SwarmWorker", lambda *a, **k: pytest.fail("joined without consent"))
    assert cli.main(["join", str(path), "--state-dir", str(tmp_path / "w")]) == 1


def test_default_worker_identity_does_not_reveal_the_host_name(tmp_path: Path) -> None:
    a = SwarmWorker(_study(), state_dir=tmp_path / "worker")
    b = SwarmWorker(_study(), state_dir=tmp_path / "elsewhere" / "desktop")
    assert a.host_id == b.host_id and len(a.host_id) == 32
    assert "hostname" not in a.capabilities
    assert socket.gethostname().lower() not in (a.host_id + a.display_name).lower()


def test_worker_starts_when_only_its_state_dir_is_writable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    real_open = Path.open

    def guarded(self: Path, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        if self.name == "host-id" and "x" in mode and self.parent != tmp_path / "data":
            raise PermissionError(13, "Permission denied", str(self))
        return real_open(self, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded)
    a = SwarmWorker(_study(), state_dir=tmp_path / "data")
    b = SwarmWorker(_study(), state_dir=tmp_path / "data")
    assert a.host_id == b.host_id == (tmp_path / "data" / "host-id").read_text(encoding="utf-8")


def test_join_prints_a_line_when_a_task_completes(tmp_path: Path, capsys: pytest.CaptureFixture[str], server: tuple[str, dict[str, Any]]) -> None:
    study = _study()
    w = SwarmWorker(study, state_dir=tmp_path / "w", on_status=cli._status_printer())
    task = next(a for a in _assignments(study))

    def reply(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/workers/poll":
            return httpx.Response(200, json={"assignment": {**task, "lease_id": "l"}})
        if request.url.path == "/v1/blobs":
            return httpx.Response(200, json={"digest": sha256_bytes(request.content)})
        return httpx.Response(200, json={"receipt_id": "r", "settled": True})

    w._execute_assignment = lambda *a, **k: (b"out", {})  # type: ignore[method-assign]
    with httpx.Client(transport=httpx.MockTransport(reply)) as client:
        w.run_once(client)
    assert f"[idle] completed {task['task_id']}" in capsys.readouterr().err


def test_worker_reports_errors_and_keeps_the_last_one(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[dict[str, Any]] = []
    w = SwarmWorker(_study(), state_dir=tmp_path / "w", poll_interval_s=0.01, on_status=seen.append)

    def fail(client: Any) -> None:
        if len([s for s in seen if s["state"] == "error"]) >= 2:
            w.stop()
        raise RuntimeError("certificate verify failed")

    monkeypatch.setattr(w, "run_once", fail)
    monkeypatch.setattr(w, "register", lambda client: w._update_status(state="joining"))
    w.run_until_complete()
    assert w.get_status()["last_error"] == "certificate verify failed"


# --- assignments (#6) -----------------------------------------------------


def _assignments(study: OblitStudy) -> list[dict[str, Any]]:
    keys = ("task_id", "stage", "method", "batch_index", "partition_index", "shards", "payload")
    return [json.loads(json.dumps({k: getattr(t, k) for k in keys})) for t in build_task_dag(study)]


@pytest.mark.parametrize("kind", ["abliterate", "tournament", "bayesian", "study_preset"])
def test_worker_accepts_only_assignments_from_the_signed_study(tmp_path: Path, kind: str) -> None:
    study = _study(kind=kind)
    w = SwarmWorker(study, state_dir=tmp_path / "w")
    tasks = _assignments(study)
    for task in tasks:
        w._check_assignment(task)
    with_prompts = [t for t in tasks if t["payload"].get("prompts")]
    assert with_prompts
    for task in with_prompts:
        bad = copy.deepcopy(task)
        bad["payload"]["prompts"][0]["text"] = "a prompt nobody agreed to"
        with pytest.raises(ValueError, match="signed study"):
            w._check_assignment(bad)
        with pytest.raises(ValueError, match="signed study"):
            w._check_assignment(bad | {"task_id": "eval:trial_99:b0:p0"})
    with pytest.raises(ValueError, match="signed study"):
        w._check_assignment(tasks[0] | {"stage": "export"})


# --- downloads and limits (#8, #9, #12, #13) ------------------------------


def test_coordinator_replies_are_capped(tmp_path: Path, server: tuple[str, dict[str, Any]]) -> None:
    url, state = server
    state["/ok"] = (200, {}, b"x" * 1000)
    state["/big"] = (200, {}, b"x" * (3 * MIB))
    state["/zip"] = (200, {"Content-Encoding": "gzip"}, b"x")
    w = SwarmWorker(_study(), state_dir=tmp_path / "w")
    w.limits = ResourceLimits(ram_gb=MIB / 1024**3)
    with w._coordinator_client(httpx.Timeout(10.0)) as client:
        assert len(client.get(f"{url}/ok").content) == 1000
        with pytest.raises(ValueError, match="larger"):
            client.get(f"{url}/big")
        with pytest.raises(ValueError, match="compressed"):
            client.get(f"{url}/zip")


def test_disk_limit_counts_every_cached_file_and_is_hard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(shard_cache, "_download_with_resume", lambda *a, **k: pytest.fail("downloaded past the limit"))
    cache = ShardCache(tmp_path / "s", max_bytes=64 * MIB)
    with pytest.raises(OSError, match="disk limit"):
        cache.ensure_shard(_study(size=65 * MIB), "s0.safetensors")
    for name in ("old.gguf", "old.safetensors.part"):
        (tmp_path / "s" / name).write_bytes(b"\0" * MIB)
    assert cache.total_bytes() == 2 * MIB
    cache.enforce_budget(64 * MIB)
    assert cache.total_bytes() == 0


def test_unused_tokenizers_are_evicted_whole_and_used_ones_are_kept(tmp_path: Path) -> None:
    study = _study()
    cache = ShardCache(tmp_path / "s", max_bytes=64 * MIB)
    used, unused = cache._model_dir(study) / "tokenizer", tmp_path / "s" / "other@abc" / "tokenizer"
    for folder in (used, unused):
        folder.mkdir(parents=True)
        for name in ("tokenizer.json", "tokenizer_config.json"):
            (folder / name).write_bytes(b"\0" * MIB)
    assert cache.ensure_tokenizer_dir(study) == used
    cache.enforce_budget(61 * MIB)
    assert len(list(used.iterdir())) == 2 and not list(unused.iterdir())
    with pytest.raises(OSError, match="disk limit"):
        cache.enforce_budget(63 * MIB)
    assert len(list(used.iterdir())) == 2


def test_mirror_redirects_are_not_followed(tmp_path: Path, server: tuple[str, dict[str, Any]]) -> None:
    url, state = server
    state["/m"] = (302, {"Location": "/internal"}, b"")
    state["/internal"] = (200, {}, b"router page")
    with pytest.raises(Exception, match="302"):
        shard_cache._download_with_resume(f"{url}/m", tmp_path / "x.part", 100, headers={})
    assert state["seen"] == ["/m"]


def test_private_ca_is_added_to_the_public_ones(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pem = tmp_path / "ca.pem"
    pem.write_bytes(_self_signed_ca())
    public = len(httpx.create_ssl_context().get_ca_certs())
    ctx = shard_cache.tls_context(str(pem))
    assert public > 0 and len(ctx.get_ca_certs()) == public + 1
    options: list[dict[str, Any]] = []
    monkeypatch.setattr(shard_cache.httpx, "Client", lambda **kwargs: options.append(kwargs))
    shard_cache._download_client("https://huggingface.co/x", str(pem), httpx.Timeout(1.0))
    shard_cache._download_client("https://mirror.example/x", str(pem), httpx.Timeout(1.0))
    assert [o["follow_redirects"] for o in options] == [True, False]
    assert all(len(o["verify"].get_ca_certs()) == public + 1 for o in options)


# --- planner and architectures (#16, #24, #29) ----------------------------


def test_default_partitions_fit_a_default_worker() -> None:
    # Tensor sizes of an 8B model in 16-bit: 36 layers, 5 shards.
    shards = [ShardSpec(filename=f"m{i}.safetensors", size_bytes=3_276_000_000, sha256="a" * 64) for i in range(5)]
    weight_map = {f"model.layers.{i}.x.weight": f"m{i * 5 // 36}.safetensors" for i in range(36)}
    weight_map |= {"model.embed_tokens.weight": "m0.safetensors", "lm_head.weight": "m4.safetensors"}
    parts = plan_partitions(num_hidden_layers=36, shards=shards, weight_map=weight_map)
    assert [p.first_layer for p in parts[1:]] == [p.end_layer for p in parts[:-1]] and parts[-1].end_layer == 36
    assert max(p.estimated_vram_mb for p in parts) <= 8192 and max(p.estimated_ram_mb for p in parts) <= 8192


@pytest.mark.parametrize("model_type", ["gemma2", "mixtral", "qwen3_moe", "made_up"])
def test_unsupported_architectures_are_refused_at_creation(model_type: str) -> None:
    with pytest.raises(ValueError, match="not implemented|do not load|lacks a verified"):
        _study(model_type=model_type)


def test_unsupported_model_config_cannot_run_code(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    marker = tmp_path / "ran"
    (tmp_path / "evil.py").write_text(f"open({str(marker)!r}, 'w').close()\n")
    monkeypatch.setattr("builtins.input", lambda *a: "y")
    config = {"model_type": "mixtral", "auto_map": {"AutoModelForCausalLM": f"{tmp_path}--evil.Model"}}
    spec = SimpleNamespace(model=SimpleNamespace(config_json=config, model_type="qwen2"), workflow=SimpleNamespace(kind="probe"))
    with pytest.raises(ValueError, match="do not load"):
        PartitionStage(SimpleNamespace(spec=spec), [], 0, 1)
    assert not marker.exists()


def test_missing_tokenizer_is_an_error_for_real_models(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    w = SwarmWorker(_study(), state_dir=tmp_path / "w")
    monkeypatch.setattr(w.cache, "ensure_tokenizer_dir", lambda *a, **k: None)
    with pytest.raises(RuntimeError, match="no tokenizer"):
        w._ensure_tokenizer()


def test_unknown_workflow_names_the_valid_ones() -> None:
    with pytest.raises(ValueError, match="comprehensive"):
        _study(kind="full_study")


@pytest.mark.parametrize("model_type", sorted(SUPPORTED_ARCHITECTURES))
def test_partitioned_output_matches_the_full_model(tmp_path: Path, model_type: str) -> None:
    torch.manual_seed(0)
    config = AutoConfig.for_model(
        model_type, vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=4, num_attention_heads=4,
        num_key_value_heads=2, head_dim=8, max_position_embeddings=64, pad_token_id=0, bos_token_id=1, eos_token_id=2,
    )  # fmt: skip
    model = AutoModelForCausalLM.from_config(config, attn_implementation="eager").float().eval()
    model.save_pretrained(tmp_path)
    ids = torch.tensor([[5, 9, 17, 33, 8, 60]])
    with torch.no_grad():
        full = model(ids).logits[0, -1]
    spec = SimpleNamespace(model=SimpleNamespace(config_json=config.to_dict(), model_type=model_type), workflow=SimpleNamespace(kind="probe"))
    study: Any = SimpleNamespace(spec=spec)
    files = sorted(tmp_path.glob("*.safetensors"))
    hidden, _ = PartitionStage(study, files, 0, 2, compute_dtype="float32").forward(ids)
    logits, _ = PartitionStage(study, files, 2, 4, need_logits=True, compute_dtype="float32").forward(hidden)
    assert torch.allclose(logits, full, atol=1e-5)


# --- report (#27) ---------------------------------------------------------


def test_bad_metric_types_do_not_break_the_report_or_reach_csv_as_formulas() -> None:
    formula = '=HYPERLINK("https://attacker.example")'
    report = generate_study_report(
        study_status={"title": "t", "model_repo": "m"},
        task_records=[{"task_id": "eval:stock:b0:p1", "metrics": {"is_terminal": True, "perplexity": "text", "refusal_rate": float("nan")}}],
        distill_meta={},
        tournament_result={
            "standings": [
                {"method": formula, "score": "text", "metrics": {"perplexity": "text", "kl_divergence": formula}},
                {"method": "ok", "score": 0.5, "metrics": {"perplexity": 2.0, "kl_divergence": -0.5}},
            ]
        },
    )
    rows = list(csv.reader(io.StringIO(report["results_csv"])))
    assert not any(cell.startswith("=") for row in rows for cell in row)
    assert rows[2][3] == "2.0" and rows[2][6] == "-0.5"


def test_huge_integers_and_tracker_counts_do_not_break_the_report() -> None:
    huge = json.loads("1" + "0" * 400)
    markup = "<img src=x onerror=alert(1)>"
    report = generate_study_report(
        study_status={"title": "t", "model_repo": "m", "verified_tasks": markup, "total_tasks": markup, "receipts": markup},
        task_records=[
            {"task_id": "eval:stock:b0:p1", "metrics": {"is_terminal": True, "perplexity": huge}},
            {"task_id": "reload", "stage": "reload_verify", "metrics": {"generation_eval": {"harmful_refusal": {"arditi_refusal_rate": huge}}}},
        ],
        distill_meta={"m": {"layer_norms": [huge]}},
        tournament_result={"standings": [{"method": "a", "score": huge, "metrics": {"perplexity": huge}}]},
    )
    assert "<img" not in report["report_html"]


@pytest.mark.parametrize("name", ["CON", "nul", "com1", "Aux.x"])
def test_names_reserved_by_windows_are_refused(name: str) -> None:
    with pytest.raises(ValueError, match="filename"):
        ShardSpec(filename=f"{name}.safetensors", size_bytes=1, sha256="a" * 64)
    with pytest.raises(ValueError, match="unsafe"):
        require_path_component(name, "revision")
    assert require_path_component(f"{name.replace('.', '')}sole", "revision")
