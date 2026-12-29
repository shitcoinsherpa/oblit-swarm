"""Tests for clean release builder, secret scanning, and desktop GUI guardrails."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

from fastapi.testclient import TestClient

from oblit_swarm.crypto import KeyPair
from oblit_swarm.gui import create_gui_app
from oblit_swarm.hf_planner import build_study_spec, plan_partitions
from oblit_swarm.spec import ModelSpec, RoutingBlock, ShardSpec, save_oblit, sign_study


def _load_build_release_module():
    mod_path = Path(__file__).resolve().parents[1] / "packaging" / "build_release.py"
    spec = importlib.util.spec_from_file_location("build_release", mod_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_secret_scanner_blocks_embedded_tokens_and_passes_clean_src(tmp_path: Path) -> None:
    br = _load_build_release_module()
    src_root = Path(__file__).resolve().parents[1] / "src"
    assert br.scan_tree_for_secrets(src_root) == []

    dirty = tmp_path / "dirty"
    dirty.mkdir()
    (dirty / "leaked.py").write_text("TOKEN = 'hf_" + "A" * 30 + "'\n", encoding="utf-8")
    findings = br.scan_tree_for_secrets(dirty)
    assert len(findings) == 1 and "hf_token" in findings[0]


def test_gui_serves_dashboard_and_gates_unverified_partial_gpu(tmp_path: Path) -> None:
    app = create_gui_app(tmp_path / "desktop")
    # Simulate a CUDA host whose partial compute limit has not been verified yet.
    app.state.controller.capabilities["gpu"]["available"] = True
    app.state.controller.capabilities["gpu"]["partial_compute_verified"] = False

    client = TestClient(app, headers={"X-Oblit-Gui-Token": app.state.gui_token})
    html = client.get("/")
    assert html.status_code == 200 and "OBLITERATUS Swarm" in html.text

    shards = [ShardSpec(filename="s0.safetensors", size_bytes=1024, sha256="a" * 64)]
    parts = plan_partitions(num_hidden_layers=2, shards=shards, weight_map={}, target_vram_mb=512)
    model = ModelSpec(
        repo="TestOrg/Test",
        revision="abc",
        model_type="qwen2",
        num_hidden_layers=2,
        hidden_size=32,
        vocab_size=64,
        shards=shards,
        partitions=parts,
    )
    study = sign_study(
        build_study_spec(title="Gate Test", model=model, workflow_kind="probe"),
        RoutingBlock(trackers=["https://tracker.example"]),
        KeyPair.generate(),
    )
    oblit_path = save_oblit(study, tmp_path / "gate.oblit")
    assert client.post("/api/study/open", json={"path": str(oblit_path)}).status_code == 200

    # Untrusted signer must be rejected until explicitly acknowledged.
    untrusted = client.post(
        "/api/worker/join",
        json={"limits": {"cpu_cores": 2, "ram_gb": 8, "gpu_vram_gb": 4, "gpu_compute_pct": 100, "disk_gb": 10}},
    )
    assert untrusted.status_code == 400
    assert "untrusted" in untrusted.json()["detail"].lower()

    # Partial GPU share (<100%) must fail until sustained-load verification succeeds.
    rejected = client.post(
        "/api/worker/join",
        json={
            "allow_untrusted_signer": True,
            "limits": {"cpu_cores": 2, "ram_gb": 8, "gpu_vram_gb": 4, "gpu_compute_pct": 50, "disk_gb": 10},
        },
    )
    assert rejected.status_code == 400
    assert "verify partial GPU" in rejected.json()["detail"]


def test_build_release_produces_valid_deb_and_checksums(tmp_path: Path) -> None:
    repo = Path(__file__).resolve().parents[1]
    out = tmp_path / "release"
    script = repo / "packaging" / "build_release.py"
    subprocess.run([sys.executable, str(script), "--repo", str(repo), "--out", str(out)], check=True)
    deb = out / "oblit-swarm_0.2.0_amd64.deb"
    assert deb.is_file()
    contents = subprocess.check_output(["dpkg-deb", "--contents", str(deb)], text=True)
    assert "/usr/bin/oblit-swarm" in contents
    assert "/usr/share/mime/packages/oblit-swarm.xml" in contents
    assert "/usr/share/applications/oblit-swarm.desktop" in contents
    assert "/usr/share/doc/oblit-swarm/copyright" in contents
    assert "/usr/share/doc/oblit-swarm/NOTICE" in contents
    assert (out / "SHA256SUMS").is_file()
    assert (out / "oblit-swarm-windows.iss").is_file()
    ps1 = (out / "windows-stage" / "launch-oblit.ps1").read_text(encoding="utf-8")
    assert "torch==2.14.1+cu130" in ps1 and "torch==2.14.1+cu126" in ps1 and "torch==2.14.1+cpu" in ps1
    assert "irm https://astral.sh/uv/install.ps1 | iex" not in ps1
    assert "unsafe-best-match" not in ps1
    assert "transformers==5.27.0" in ps1


def test_gui_handoff_opens_oblit_with_spaces_in_running_instance(tmp_path: Path) -> None:
    import socket
    import threading
    import time
    import uvicorn
    from oblit_swarm.gui import handoff_to_running_gui

    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()

    app = create_gui_app(tmp_path / "desktop")
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    t = threading.Thread(target=server.run, daemon=True)
    t.start()
    try:
        for _ in range(40):
            if server.started:
                break
            time.sleep(0.05)

        shards = [ShardSpec(filename="s0.safetensors", size_bytes=1024, sha256="b" * 64)]
        parts = plan_partitions(num_hidden_layers=2, shards=shards, weight_map={}, target_vram_mb=512)
        model = ModelSpec(
            repo="TestOrg/HandoffTest",
            revision="def",
            model_type="qwen2",
            num_hidden_layers=2,
            hidden_size=32,
            vocab_size=64,
            shards=shards,
            partitions=parts,
        )
        study = sign_study(
            build_study_spec(title="Handoff With Spaces", model=model, workflow_kind="probe"),
            RoutingBlock(trackers=["https://tracker.example"]),
            KeyPair.generate(),
        )
        spaced_dir = tmp_path / "My Studies Folder"
        spaced_dir.mkdir()
        oblit_path = save_oblit(study, spaced_dir / "My Alpha Study.oblit")

        assert (
            handoff_to_running_gui(
                "127.0.0.1",
                port,
                initial_oblit=oblit_path,
                open_browser=False,
                state_dir=tmp_path / "desktop",
            )
            is True
        )
        assert app.state.controller.study is not None
        assert app.state.controller.study.study_id == study.study_id
    finally:
        server.should_exit = True
        t.join(timeout=5.0)

