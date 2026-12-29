"""Tests for 842-pair OBLITERATUS corpus, open study registration, optional key allowlists, and unlocked Organizer Studio."""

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

    ph, pb, ev = resolve_study_prompts(prompt_source="builtin", n_prompts=0, eval_split=64)
    assert len(ph) == 842 - 64 == 778
    assert len(pb) == 842 - 64 == 778
    assert len(ev) == 128
    assert set(ph).isdisjoint(set(ev[:64]))
    assert set(pb).isdisjoint(set(ev[64:]))

    dh, db, dev = resolve_study_prompts(prompt_source="builtin")
    assert len(dh) == 128 and len(db) == 128 and len(dev) == 64


def test_open_registration_and_optional_trusted_org_pubkey_gate(tmp_path: Path) -> None:
    model_dir = _build_sharded_qwen2_model(tmp_path / "m-open")
    model = resolve_local_model(model_dir, repo_name="TestOrg/OpenStudy", target_vram_mb=512)
    org_key = KeyPair.generate()
    other_key = KeyPair.generate()

    spec = build_study_spec(
        title="Open Study",
        model=model,
        workflow_kind="probe",
        n_prompts=16,
        eval_split=4,
        prompt_batch_size=8,
    )
    study = sign_study(spec, RoutingBlock(trackers=["https://local.test"]), org_key)

    # Default open coordinator accepts any validly signed study without OAuth.
    open_app = create_coordinator_app(tmp_path / "coord-open")
    tc_open = TestClient(open_app)
    r_ok = tc_open.post("/v1/studies", json=study.model_dump(mode="json"))
    assert r_ok.status_code == 200, r_ok.text

    # Coordinator with trusted_org_pubkeys allowlist rejects unpinned signers and accepts pinned ones.
    pinned_app = create_coordinator_app(tmp_path / "coord-pinned", trusted_org_pubkeys={other_key.public_hex})
    tc_pinned = TestClient(pinned_app)
    assert tc_pinned.post("/v1/studies", json=study.model_dump(mode="json")).status_code == 403

    study_trusted = sign_study(spec, RoutingBlock(trackers=["https://local.test"]), other_key)
    assert tc_pinned.post("/v1/studies", json=study_trusted.model_dump(mode="json")).status_code == 200

    # Coordinator with local_studies_only rejects remote registration.
    local_app = create_coordinator_app(tmp_path / "coord-local", local_studies_only=True)
    assert TestClient(local_app).post("/v1/studies", json=study.model_dump(mode="json")).status_code == 403


def test_gui_organizer_studio_unlocked_and_registers_study(tmp_path: Path) -> None:
    model_dir = _build_sharded_qwen2_model(tmp_path / "m-gui-open")
    coord = _LiveCoordinator(tmp_path / "coord-gui-open", mirror_dir=model_dir)
    coord.start()
    try:
        gui_app = create_gui_app(tmp_path / "desktop-gui-open")
        gc = TestClient(gui_app, headers={"X-Oblit-Gui-Token": gui_app.state.gui_token})

        prev = gc.post(
            "/api/author/preview",
            json={"hf_url": "TestOrg/Unlocked", "local_model_dir": str(model_dir), "n_prompts": 16, "eval_split": 4},
        )
        assert prev.status_code == 200, prev.text

        oblit_out = tmp_path / "issued-open.oblit"
        r_sign = gc.post(
            "/api/author/sign",
            json={
                "hf_url": "TestOrg/Unlocked-Study",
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
    finally:
        coord.stop()
