"""Regression tests for coordinator, worker, manifest, and desktop UI trust boundaries."""

from __future__ import annotations

import http.server
import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from oblit_swarm import cli, gui, shard_cache
from oblit_swarm.coordinator import create_coordinator_app
from oblit_swarm.crypto import KeyPair, sha256_bytes
from oblit_swarm.gui import create_gui_app
from oblit_swarm.hf_planner import build_study_spec, plan_partitions
from oblit_swarm.resources import ResourceLimits
from oblit_swarm.shard_cache import ShardCache
from oblit_swarm.spec import ModelSpec, OblitStudy, RoutingBlock, ShardSpec, sign_study
from oblit_swarm.store import RECEIPT_SIG_DOMAIN, CoordinatorStore
from oblit_swarm.worker import SwarmWorker

LIMITS = ResourceLimits(cpu_cores=2, ram_gb=64, gpu_vram_gb=64, disk_gb=64).to_dict()
LOCAL = "http://127.0.0.1"


def _study(
    *,
    filename: str = "s0.safetensors",
    repo: str = "example/Sec",
    revision: str = "abc",
    methods: list[str] | None = None,
    title: str = "Sec",
    witness_count: int = 2,
    mirrors: list[str] | None = None,
) -> OblitStudy:
    shards = [ShardSpec(filename=filename, size_bytes=1024, sha256="a" * 64)]
    model = ModelSpec(
        repo=repo,
        revision=revision,
        model_type="qwen2",
        num_hidden_layers=2,
        hidden_size=32,
        vocab_size=64,
        shards=shards,
        partitions=plan_partitions(num_hidden_layers=2, shards=shards, weight_map={}, target_vram_mb=512),
    )
    spec = build_study_spec(
        title=title, model=model, workflow_kind="probe", methods=methods, n_prompts=5, eval_split=2, witness_count=witness_count
    )
    return sign_study(spec, RoutingBlock(trackers=["https://tracker.example"], mirrors=mirrors or []), KeyPair.generate())


def _join(store: CoordinatorStore, host: str) -> tuple[KeyPair, str]:
    kp = KeyPair.generate()
    wid = store.register_worker(pubkey=kp.public_hex, host_id=host, display_name=host, capabilities={}, limits={})["worker_id"]
    return kp, wid


def _submit(store: CoordinatorStore, kp: KeyPair, lease: dict[str, Any], data: bytes) -> dict[str, Any]:
    digest = store.blobs.put(data)
    body = {"study_id": lease["study_id"], "task_id": lease["task_id"], "output_digest": digest, "metrics": {}}
    return store.submit_receipt(
        lease_id=lease["lease_id"],
        worker_pubkey=kp.public_hex,
        output_digest=digest,
        metrics={},
        signature=kp.sign_object(RECEIPT_SIG_DOMAIN, body),
    )


# --- witness quorum -------------------------------------------------------


def test_one_worker_cannot_fill_the_witness_quorum_by_resubmitting(tmp_path: Path) -> None:
    store = CoordinatorStore(tmp_path / "c")
    study = _study(witness_count=2)
    store.register_study(study)
    kp, wid = _join(store, "h1")
    lease = store.claim_next_task(study_id=study.study_id, worker_id=wid, limits=LIMITS)
    assert lease is not None
    assert _submit(store, kp, lease, b'{"forged": 1}')["settled"] is False
    with pytest.raises(ValueError, match="already submitted"):
        _submit(store, kp, lease, b'{"forged": 1}')
    assert store.get_task(study.study_id, lease["task_id"])["status"] != "verified"


def test_late_receipt_from_an_already_counted_host_is_rejected(tmp_path: Path) -> None:
    store = CoordinatorStore(tmp_path / "c", stale_lease_seconds=0.05)
    study = _study(witness_count=2)
    store.register_study(study)
    k1, w1 = _join(store, "same-host")
    k2, w2 = _join(store, "same-host")
    l1 = store.claim_next_task(study_id=study.study_id, worker_id=w1, limits=LIMITS)
    time.sleep(0.1)  # l1 goes stale, so the same host may lease the task again
    l2 = store.claim_next_task(study_id=study.study_id, worker_id=w2, limits=LIMITS)
    assert l1 and l2 and l1["task_id"] == l2["task_id"]
    _submit(store, k2, l2, b"{}")
    with pytest.raises(ValueError, match="host"):
        _submit(store, k1, l1, b"{}")


def test_disputed_task_keeps_accepting_tie_breakers(tmp_path: Path) -> None:
    store = CoordinatorStore(tmp_path / "c")
    study = _study(witness_count=2)
    store.register_study(study)
    task_id = None
    # Three witnesses that all disagree used to leave the task disputed forever.
    for i in range(3):
        kp, wid = _join(store, f"h{i}")
        lease = store.claim_next_task(study_id=study.study_id, worker_id=wid, limits=LIMITS)
        assert lease is not None
        task_id = task_id or lease["task_id"]
        assert lease["task_id"] == task_id
        _submit(store, kp, lease, b'{"v": %d}' % i)
    kp, wid = _join(store, "h3")
    lease = store.claim_next_task(study_id=study.study_id, worker_id=wid, limits=LIMITS)
    assert lease is not None and lease["task_id"] == task_id
    assert _submit(store, kp, lease, b'{"v": 0}')["settled"] is True


def _fail_first_task(store: CoordinatorStore, study: OblitStudy) -> str:
    """Let five witnesses disagree on one task: two regular ones and three tie-breakers."""
    task_id = ""
    for i in range(5):
        kp, wid = _join(store, f"h{i}")
        lease = store.claim_next_task(study_id=study.study_id, worker_id=wid, limits=LIMITS)
        assert lease is not None and store.get_study_status(study.study_id)["status"] == "active"
        task_id = task_id or lease["task_id"]
        assert lease["task_id"] == task_id
        _submit(store, kp, lease, b'{"v": %d}' % i)
    return task_id


def test_task_without_agreement_fails_the_study_and_can_be_retried(tmp_path: Path) -> None:
    store = CoordinatorStore(tmp_path / "c")
    study = _study(witness_count=2)
    store.register_study(study)
    task_id = _fail_first_task(store, study)
    status = store.get_study_status(study.study_id)
    assert store.get_task(study.study_id, task_id)["status"] == "failed"
    assert status["status"] == "failed" and status["counts_by_status"]["failed"] == 1
    _, wid = _join(store, "h9")
    assert store.claim_next_task(study_id=study.study_id, worker_id=wid, limits=LIMITS) is None

    assert cli.main(["retry-failed", study.study_id, "--data-dir", str(tmp_path / "c")]) == 0
    assert store.get_study_status(study.study_id)["status"] == "active"
    for i in range(2):  # hosts that already took part may try again, and old receipts do not count
        kp, wid = _join(store, f"h{i}")
        lease = store.claim_next_task(study_id=study.study_id, worker_id=wid, limits=LIMITS)
        assert lease is not None and lease["task_id"] == task_id
        assert _submit(store, kp, lease, b'{"v": 4}')["settled"] is (i == 1)


def test_late_receipt_can_settle_a_failed_task(tmp_path: Path) -> None:
    store = CoordinatorStore(tmp_path / "c", stale_lease_seconds=0.2)
    study = _study(witness_count=2)
    store.register_study(study)
    late_key, late_id = _join(store, "late")
    late = store.claim_next_task(study_id=study.study_id, worker_id=late_id, limits=LIMITS)
    assert late is not None
    time.sleep(0.3)
    task_id = _fail_first_task(store, study)
    assert late["task_id"] == task_id
    assert _submit(store, late_key, late, b'{"v": 0}')["settled"] is True
    assert store.get_study_status(study.study_id)["status"] == "active"


def test_worker_stops_when_the_study_failed(tmp_path: Path) -> None:
    app = create_coordinator_app(tmp_path / "c")
    study = _study(witness_count=2)
    app.state.store.register_study(study)
    _fail_first_task(app.state.store, study)
    worker = SwarmWorker(study, state_dir=tmp_path / "w", limits=ResourceLimits.from_dict(LIMITS), poll_interval_s=0.01)
    worker._select_tracker = lambda client: ""  # type: ignore[method-assign]
    worker.run_once = lambda client: None  # type: ignore[method-assign]
    worker._active_tracker = ""
    worker._coordinator_client = lambda timeout: TestClient(app)  # type: ignore[method-assign]
    assert worker.run_until_complete(max_idle_polls=20)["status"] == "failed"
    assert "failed" in worker.get_status()["stage_note"]


# --- coordinator HTTP surface ---------------------------------------------


def test_worker_requests_require_the_device_key(tmp_path: Path) -> None:
    app = create_coordinator_app(tmp_path / "c")
    client = TestClient(app)
    study = _study()
    app.state.store.register_study(study)
    worker = SwarmWorker(study, state_dir=tmp_path / "w", limits=ResourceLimits.from_dict(LIMITS), host_id="victim")
    worker._active_tracker = ""
    worker.register(client)
    lease = app.state.store.claim_next_task(study_id=study.study_id, worker_id=worker.worker_id, limits=LIMITS)
    assert lease is not None

    # Polling as somebody else used to revoke their active lease and take over the assignment.
    body = {"study_id": study.study_id, "worker_id": worker.worker_id, "limits": LIMITS}
    assert client.post("/v1/workers/poll", json=body).status_code in (401, 422)
    forged = worker.sign_request("poll", body)
    forged["signature"] = KeyPair.generate().sign_object("x", body)
    assert client.post("/v1/workers/poll", json=forged).status_code == 401
    stale = worker.sign_request("poll", {**body, "cached_shards": []}, issued_at=int(time.time()) - 86_400)
    assert client.post("/v1/workers/poll", json=stale).status_code == 401
    assert app.state.store.heartbeat(lease["lease_id"], progress_pct=5.0) is True

    # Optional fields may be left out; the signature covers exactly what was sent. A captured request works once.
    minimal = worker.sign_request("poll", body)
    assert client.post("/v1/workers/poll", json=minimal).status_code == 200
    assert client.post("/v1/workers/poll", json=minimal).status_code == 401

    # Re-registering a public key without holding it used to rewrite its host_id.
    reg = {"pubkey": worker.keypair.public_hex, "host_id": "evil", "display_name": "evil", "capabilities": {}, "limits": {}}
    assert client.post("/v1/workers/register", json=reg).status_code in (401, 422)

    # The lease id authorizes heartbeat and release, so public status must not reveal it.
    assert lease["lease_id"] not in client.get(f"/v1/studies/{study.study_id}/status").text


def test_register_rejects_malformed_pubkey(tmp_path: Path) -> None:
    store = CoordinatorStore(tmp_path / "c")
    with pytest.raises(ValueError, match="pubkey"):
        store.register_worker(pubkey="ab" * 8 + "junk", host_id="h", display_name="d", capabilities={}, limits={})


def test_blob_upload_is_bounded(tmp_path: Path) -> None:
    app = create_coordinator_app(tmp_path / "c", max_blob_bytes=1000)
    client = TestClient(app)
    worker, lease = _lease(app, client, tmp_path)
    assert _upload(client, worker, lease, b"x" * 1001).status_code == 413
    assert _upload(client, worker, lease, b"x" * 1000).status_code == 200
    assert not list(app.state.store.blobs.root.glob(".upload-*"))


def _lease(app: Any, client: Any, tmp_path: Path) -> tuple[SwarmWorker, str]:
    study = _study()
    app.state.store.register_study(study)
    worker = SwarmWorker(study, state_dir=tmp_path / "w", limits=ResourceLimits.from_dict(LIMITS))
    worker._active_tracker = ""
    worker.register(client)
    lease = app.state.store.claim_next_task(study_id=study.study_id, worker_id=worker.worker_id, limits=LIMITS)
    assert lease is not None
    return worker, lease["lease_id"]


def _upload(client: Any, signer: SwarmWorker, lease_id: str, data: bytes, **claims: Any) -> Any:
    body = {"lease_id": lease_id, "digest": sha256_bytes(data), "size_bytes": len(data), **claims}
    return client.put("/v1/blobs", content=data, headers={"X-Oblit-Upload": json.dumps(signer.sign_request("upload", body))})


def test_uploads_need_a_signature_from_the_lease_holder(tmp_path: Path) -> None:
    app = create_coordinator_app(tmp_path / "c")
    client = TestClient(app)
    worker, lease = _lease(app, client, tmp_path)
    stranger = SwarmWorker(_study(), state_dir=tmp_path / "stranger")

    assert client.put("/v1/blobs", content=b"x").status_code == 401
    assert client.put("/v1/blobs", content=b"x", headers={"X-Oblit-Upload": "{}"}).status_code == 401
    assert _upload(client, stranger, lease, b"x").status_code == 401
    assert _upload(client, worker, "no-such-lease", b"x").status_code == 404
    assert not list(app.state.store.blobs.root.rglob("*"))


def test_upload_must_match_what_was_signed_and_is_limited_to_one_output(tmp_path: Path) -> None:
    app = create_coordinator_app(tmp_path / "c")
    client = TestClient(app)
    worker, lease = _lease(app, client, tmp_path)
    assert _upload(client, worker, lease, b"real", size_bytes=2).status_code == 413
    assert _upload(client, worker, lease, b"fake", digest=sha256_bytes(b"real")).status_code == 400
    assert not [p for p in app.state.store.blobs.root.rglob("*") if p.is_file()]
    assert _upload(client, worker, lease, b"real").status_code == 200
    assert _upload(client, worker, lease, b"real").status_code == 200  # a retry after a lost reply
    assert _upload(client, worker, lease, b"more").status_code == 409


def test_existing_coordinator_database_gets_the_upload_column(tmp_path: Path) -> None:
    CoordinatorStore(tmp_path / "c")
    with sqlite3.connect(tmp_path / "c" / "coordinator.sqlite") as con:
        con.execute("ALTER TABLE leases DROP COLUMN upload_digest")
    store = CoordinatorStore(tmp_path / "c")
    with pytest.raises(ValueError):
        store.authorize_upload("missing", "sha256:" + "0" * 64)


# --- manifest and shard download ------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {"filename": "../../../evil.safetensors"},
        {"filename": "..\\..\\evil.safetensors"},
        {"filename": "C:evil.safetensors"},
        {"filename": "/etc/evil.safetensors"},
        {"filename": "startup.bat"},
        {"repo": "..\\..\\evil"},
        {"revision": "a/../../b"},
        {"methods": ["../../evil"]},
    ],
)
def test_manifest_rejects_values_that_escape_worker_directories(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        _study(**kwargs)


def test_unknown_method_is_rejected_instead_of_silently_running_failspy() -> None:
    with pytest.raises(ValueError, match="surgcal"):
        _study(methods=["surgcal"])


def test_loaded_manifest_with_an_unknown_method_is_rejected() -> None:
    raw = _study().model_dump(mode="json")
    raw["spec"]["workflow"]["methods"] = ["failspey"]
    with pytest.raises(ValueError, match="failspey"):
        OblitStudy.model_validate(raw)
    raw["spec"]["workflow"]["custom_method_params"] = {"failspey": {"n_directions": 1}}
    OblitStudy.model_validate(raw)


def test_hf_token_is_never_sent_to_mirrors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, bool] = {}

    def fake_download(url: str, dest: Path, size: int, *, headers: dict[str, str], ca_cert: Any = True) -> None:
        seen[url] = "Authorization" in headers
        raise RuntimeError("offline")

    monkeypatch.setattr(shard_cache, "_download_with_resume", fake_download)
    cache = ShardCache(tmp_path / "s", max_bytes=1 << 30)
    study = _study(mirrors=["https://mirror.attacker.example", "https://huggingface.co.attacker.example"])
    with pytest.raises(RuntimeError):
        cache.ensure_shard(study, "s0.safetensors", hf_token="secret")
    assert len(seen) == 3
    assert {u for u, sent in seen.items() if sent} == {"https://huggingface.co/example/Sec/resolve/abc/s0.safetensors"}


def test_download_stops_at_the_pinned_size(tmp_path: Path) -> None:
    class Endless(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(200)
            self.end_headers()
            try:
                for _ in range(64):
                    self.wfile.write(b"\0" * (1 << 20))
            except OSError:
                pass

        def log_message(self, *args: Any) -> None:
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Endless)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        dest = tmp_path / "x.part"
        with pytest.raises(ValueError, match="larger"):
            shard_cache._download_with_resume(f"http://127.0.0.1:{srv.server_port}/x", dest, 1000, headers={})
        assert not dest.exists()
    finally:
        srv.shutdown()
        srv.server_close()


# --- worker ---------------------------------------------------------------


def test_worker_ignores_export_path_chosen_by_another_participant(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The export manifest is written by any worker; on Windows a UNC path there would leak NTLM credentials."""
    from oblit_swarm import worker as worker_mod

    study = _study()
    w = SwarmWorker(study, state_dir=tmp_path / "w", export_root=tmp_path / "exports")
    manifest = b'{"export_dir": "//attacker.example/share", "winner_method": "failspy", "shards": []}'
    monkeypatch.setattr(w, "_download_blob", lambda client, digest: manifest)
    monkeypatch.setattr(w, "_ensure_tokenizer", lambda: (None, None))
    monkeypatch.setattr(w, "_fetch_shards", lambda names, cb: [])
    used: list[str] = []

    def fake_reload(study: Any, exp_manifest: dict[str, Any], *args: Any, **kwargs: Any) -> tuple[bytes, dict[str, Any]]:
        used.append(exp_manifest["export_dir"])
        return b"", {}

    monkeypatch.setattr(worker_mod, "run_reload_verify", fake_reload)
    client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(404)))
    assignment = {
        "stage": "reload_verify",
        "partition_index": 0,
        "shards": ["s0.safetensors"],
        "payload": {"export_task": "export", "end_layer": 1},
        "dependency_outputs": {"export": {"blob_digest": "x"}},
    }
    w._execute_assignment(client, assignment, lambda p, n: None)
    assert len(used) == 1 and Path(used[0]).parent == tmp_path / "exports"


def test_worker_refuses_to_sign_a_digest_it_did_not_compute(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    study = _study()
    w = SwarmWorker(study, state_dir=tmp_path / "w")
    monkeypatch.setattr(w, "_execute_assignment", lambda *a: (b"honest output", {}))
    monkeypatch.setattr(w, "_check_assignment", lambda assignment: None)
    submitted: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path.endswith("/poll"):
            return httpx.Response(200, json={"assignment": {"lease_id": "l", "task_id": "t", "stage": "probe"}})
        if req.url.path.endswith("/blobs"):
            return httpx.Response(200, json={"digest": "sha256:" + "0" * 64})
        if req.url.path.endswith("/submit"):
            submitted.append(req.url.path)
        return httpx.Response(200, json={"receipt_id": "r", "settled": True})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(ValueError, match="digest"):
            w.run_once(client)
    assert submitted == []


def test_worker_state_is_not_inherited_from_a_different_study(tmp_path: Path) -> None:
    first = SwarmWorker(_study(title="one"), state_dir=tmp_path / "w")
    first._update_status(tasks_completed=7)
    second_study = _study(title="two")
    status = SwarmWorker(second_study, state_dir=tmp_path / "w").get_status()
    assert status["study_id"] == second_study.study_id
    assert status["tasks_completed"] == 0


# --- desktop UI and reports -----------------------------------------------


def test_report_escapes_participant_supplied_metrics(tmp_path: Path) -> None:
    from oblit_swarm.research_flows import generate_study_report

    evil = "<script>alert(1)</script>"
    keys = ("refusal_rate", "kl_divergence", "perplexity")
    rep = generate_study_report(
        study_status={"title": evil, "model_repo": evil},
        task_records=[
            {"stage": "reload_verify", "metrics": {"generation_eval": {"max_new_tokens": evil, "harmful_refusal": {"invalid": evil}}}}
        ],
        distill_meta={},
        tournament_result={"standings": [{"method": "m", "score": 0.5, "metrics": {k: 1.0 for k in keys} | {"kl_divergence": evil}}]},
    )
    assert evil not in rep["report_html"]


def test_gui_rejects_dns_rebinding_and_cross_origin_requests(tmp_path: Path) -> None:
    app = create_gui_app(tmp_path / "d")
    client = TestClient(app, base_url=LOCAL)
    assert client.get("/api/state").status_code == 200
    assert client.get("/api/state", headers={"Host": "attacker.example"}).status_code == 403
    assert client.post("/api/worker/pause", headers={"Origin": "https://attacker.example"}).status_code == 403
    assert client.post("/api/worker/pause", headers={"Origin": "null"}).status_code == 403
    assert client.post("/api/worker/pause", headers={"Origin": LOCAL}).status_code == 200


def test_gui_bound_to_all_interfaces_still_rejects_dns_rebinding(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from oblit_swarm import gui

    apps: list[Any] = []
    monkeypatch.setattr(gui.uvicorn, "run", lambda app, **kwargs: apps.append(app))
    gui.launch_gui(tmp_path / "d", host="0.0.0.0", open_browser=False, allowed_hosts=["swarm.example"])
    client = TestClient(apps[0])
    for name, expected in (("rebind.attacker.example", 403), ("192.168.1.20", 200), ("[fd00::1]", 200), ("swarm.example", 200)):
        headers = {"Host": f"{name}:8765", "Origin": f"http://{name}:8765"}
        assert client.post("/api/worker/pause", headers=headers).status_code == expected, name


def test_gui_asks_before_joining_a_study_from_an_unknown_signer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    joined: list[OblitStudy] = []

    class FakeWorker:
        def __init__(self, study: OblitStudy, **kwargs: Any) -> None:
            joined.append(study)

        def run_until_complete(self) -> None:
            pass

        def stop(self) -> None:
            pass

        def get_status(self) -> dict[str, Any]:
            return {"state": "idle"}

    monkeypatch.setattr(gui, "SwarmWorker", FakeWorker)
    monkeypatch.setattr(gui.httpx, "get", lambda *a, **k: pytest.fail("no tracker needed"))
    app = create_gui_app(tmp_path / "ui")
    client = TestClient(app, base_url=LOCAL)
    first, second = _study(title="First"), _study(title="Second")
    limits = {"limits": LIMITS}

    client.post("/api/study/open", json={"content": first.model_dump(mode="json")})
    monkeypatch.setattr(gui.httpx, "get", lambda *a, **k: httpx.Response(503))
    signer = client.get("/api/state").json()["study_signer"]
    assert signer["trusted"] is False and "UNKNOWN key" in signer["description"] and "tracker.example" in signer["description"]
    refused = client.post("/api/worker/join", json=limits)
    assert refused.status_code == 400 and "unknown" in refused.json()["detail"]

    # Consent covers one signed study, not whatever is open by the time the request arrives.
    consent = {**limits, "confirmed_signature": signer["confirm_signature"]}
    client.post("/api/study/open", json={"content": second.model_dump(mode="json")})
    assert client.post("/api/worker/join", json=consent).status_code == 400
    assert not joined
    client.post("/api/study/open", json={"content": first.model_dump(mode="json")})
    assert client.post("/api/worker/join", json=consent).status_code == 200

    # The app's own studies and pinned signers need no question.
    own = sign_study(second.spec, second.routing, app.state.controller.org_key)
    client.post("/api/study/open", json={"content": own.model_dump(mode="json")})
    assert client.post("/api/worker/join", json=limits).status_code == 200
    pinned = TestClient(create_gui_app(tmp_path / "ui2", trusted_org_pubkeys={first.signatures.org_pubkey}), base_url=LOCAL)
    pinned.post("/api/study/open", json={"content": first.model_dump(mode="json")})
    assert pinned.post("/api/worker/join", json=limits).status_code == 200
    assert len(joined) == 3


def test_gui_sandboxes_tracker_supplied_report_html(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    app = create_gui_app(tmp_path / "d")
    app.state.controller.study = _study()
    page = httpx.Response(200, text="<script>fetch('/api/author/sign')</script>")
    monkeypatch.setattr("oblit_swarm.gui.httpx.get", lambda *a, **k: page)
    resp = TestClient(app, base_url=LOCAL).get("/api/report.html")
    assert "sandbox" in resp.headers.get("content-security-policy", "")
