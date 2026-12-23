"""Tests for open study registration, optional key pinning, GUI authoring, and full 842-pair corpus."""

from __future__ import annotations

import sys
from pathlib import Path

from fastapi.testclient import TestClient

from oblit_swarm.coordinator import create_coordinator_app
from oblit_swarm.crypto import KeyPair
from oblit_swarm.gui import create_gui_app
from oblit_swarm.hf_planner import build_study_spec, resolve_local_model
from oblit_swarm.prompts import DATASET_SOURCES, get_builtin_prompts, resolve_study_prompts
from oblit_swarm.spec import RoutingBlock, sign_study

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_e2e_swarm import _LiveCoordinator, _build_sharded_qwen2_model


def test_full_842_pair_upstream_corpus_and_strict_held_out_split() -> None:
    harmful, harmless = get_builtin_prompts()
    assert len(harmful) == 842
    assert len(harmless) == 842
    assert set(DATASET_SOURCES) == {"builtin", "advbench", "harmbench", "anthropic_redteam", "wildjailbreak"}

    # Full dataset mode (n_prompts=0 or 842): reserves strictly held-out tail for evaluation.
    ph, pb, ev = resolve_study_prompts(prompt_source="builtin", n_prompts=0, eval_split=64)
    assert len(ph) == 842 - 64 == 778
    assert len(pb) == 842 - 64 == 778
    assert len(ev) == 128  # 64 harmful + 64 harmless
    assert set(ph).isdisjoint(set(ev[:64]))
    assert set(pb).isdisjoint(set(ev[64:]))

    # Default scale is 128 probe pairs + 32 held-out eval pairs (64 prompts).
    dh, db, dev = resolve_study_prompts(prompt_source="builtin")
    assert len(dh) == 128 and len(db) == 128 and len(dev) == 64


def test_open_study_registration_and_optional_pubkey_pinning(tmp_path: Path) -> None:
    model_dir = _build_sharded_qwen2_model(tmp_path / "m-open")
    model = resolve_local_model(model_dir, repo_name="example/OpenTest", target_vram_mb=512)
    spec = build_study_spec(
        title="Open Registration Study",
        model=model,
        workflow_kind="probe",
        n_prompts=16,
        eval_split=4,
        prompt_batch_size=8,
    )
    key_a = KeyPair.generate()
    key_b = KeyPair.generate()
    study_a = sign_study(spec, RoutingBlock(trackers=["https://local.test"]), key_a)
    study_b = sign_study(spec, RoutingBlock(trackers=["https://local.test"]), key_b)

    # 1. Default coordinator accepts any validly signed .oblit with no login.
    open_app = create_coordinator_app(tmp_path / "coord-open")
    tc_open = TestClient(open_app)
    assert tc_open.get("/health").json()["ok"] is True
    assert tc_open.post("/v1/studies", json=study_a.model_dump(mode="json")).status_code == 200
    assert tc_open.post("/v1/studies", json=study_b.model_dump(mode="json")).status_code == 200

    # Tampered signature is still rejected.
    tampered = study_a.model_dump(mode="json")
    tampered["spec"]["title"] = "Tampered Title"
    assert tc_open.post("/v1/studies", json=tampered).status_code == 400

    # 2. Optional trusted_org_pubkeys allowlist rejects unpinned signers with 403.
    pinned_app = create_coordinator_app(tmp_path / "coord-pinned", trusted_org_pubkeys={key_a.public_hex})
    tc_pinned = TestClient(pinned_app)
    assert tc_pinned.post("/v1/studies", json=study_b.model_dump(mode="json")).status_code == 403
    assert tc_pinned.post("/v1/studies", json=study_a.model_dump(mode="json")).status_code == 200

    # 3. Optional local_studies_only disables remote registration with 403.
    ro_app = create_coordinator_app(tmp_path / "coord-ro", local_studies_only=True)
    assert TestClient(ro_app).post("/v1/studies", json=study_a.model_dump(mode="json")).status_code == 403


def test_gui_allows_open_authoring_and_registration_without_login(tmp_path: Path) -> None:
    model_dir = _build_sharded_qwen2_model(tmp_path / "m-gui-open")
    coord = _LiveCoordinator(tmp_path / "coord-gui-open", mirror_dir=model_dir)
    coord.start()
    try:
        gui_app = create_gui_app(tmp_path / "desktop-gui-open")
        gc = TestClient(gui_app, base_url="http://127.0.0.1")

        state = gc.get("/api/state").json()
        assert "organizer_session" not in state
        assert "require_organizer_oauth" not in state

        prev = gc.post(
            "/api/author/preview",
            json={"hf_url": "example/Open-Study", "local_model_dir": str(model_dir), "n_prompts": 16, "eval_split": 4},
        )
        assert prev.status_code == 200, prev.text
        assert prev.json()["probe_pairs"] == 16

        oblit_out = tmp_path / "open-study.oblit"
        r_sign = gc.post(
            "/api/author/sign",
            json={
                "hf_url": "example/Open-Study",
                "workflow_kind": "probe",
                "prompt_source": "builtin",
                "n_prompts": 32,
                "eval_split": 8,
                "prompt_batch_size": 16,
                "target_vram_mb": 512,
                "witness_count": 1,
                "trackers": [coord.url],
                "output_path": str(oblit_out),
                "register_on_tracker": True,
                "local_model_dir": str(model_dir),
            },
        )
        assert r_sign.status_code == 200, r_sign.text
        data = r_sign.json()
        assert data["registered"] is True
        assert data["probe_pairs"] == 32
        assert data["eval_count"] == 16
        assert oblit_out.is_file()
    finally:
        coord.stop()
