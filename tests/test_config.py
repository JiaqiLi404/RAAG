"""The retrieval configs: ``extends:`` inheritance, the method roots and their overlays, and the guides built from
them.

``RAAG_CONFIG`` unset resolves to ``config/revised.yaml`` (guided at beta 10, linear fusion, the policy's finishing
turn); ``contact`` (the improved method) is revised with the contact split; ``default`` (rerank) and ``guided``
(REG, beta 30) are the paper's original method. Overlays keep their own values, the guides take every value their
config sets, and an explicit ``RAAG_FUSE_MODE`` wins in both directions.

    pytest tests/test_config.py
"""
from __future__ import annotations

import textwrap
import types
from pathlib import Path

import pytest

from config import available_configs, load_config, load_retrieval_config, resolve_config_path

SWITCH_ENV = ("RAAG_CONFIG", "RAAG_FUSE_MODE", "RAAG_REG_BETA", "RAAG_POLICY_FINISHES")
ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for name in SWITCH_ENV:
        monkeypatch.delenv(name, raising=False)


def _write(path: Path, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(body), encoding="utf-8")


def _beta(cfg):
    return (cfg["localize"]["guide"].get("guided_decode") or {}).get("beta")


def _fuse_mode(cfg=None):
    """The fusion form a localize guide built the way raag.method.episode.make_guides builds it would use."""
    from raag.method.localize_guide import LocalizeGuide

    stub = types.SimpleNamespace(robot=None, chunk_len=8, reference="obj")
    mode = ((cfg or {}).get("localize", {}).get("guide", {}) or {}).get("fuse_mode")
    return LocalizeGuide(stub, stub, stub, fuse_mode=mode).fuse_mode


# ---------------------------------------------------------------------------------------------- extends
def test_extends_merges_parents_then_child(tmp_path):
    _write(tmp_path / "_base" / "suite.yaml", """
        pipeline:
          output_dir: outputs/${model.tag}/${env.task_suite_name}
        env:
          task_suite_name: libero_10
          dataset_path: root/${env.task_suite_name}
        method:
          subdir: raag
        """)
    _write(tmp_path / "_base" / "model.yaml", """
        model:
          tag: pi0_5
          model_type: openpi
        """)
    _write(tmp_path / "leaf.yaml", """
        extends:
          - _base/suite.yaml
          - _base/model.yaml
        """)
    cfg = load_config(tmp_path / "leaf.yaml")
    # cross-parent interpolation resolves after the full merge
    assert cfg.pipeline.output_dir == "outputs/pi0_5/libero_10"
    assert cfg.env.dataset_path == "root/libero_10"
    assert cfg.model.tag == "pi0_5"
    assert cfg.method.subdir == "raag"
    assert "extends" not in cfg


def test_child_overrides_parent_and_suite_override_propagates(tmp_path):
    _write(tmp_path / "_base" / "suite_10.yaml", """
        env:
          task_suite_name: libero_10
          dataset_path: root/${env.task_suite_name}
        """)
    _write(tmp_path / "_base" / "suite_goal.yaml", """
        extends:
          - suite_10.yaml
        env:
          task_suite_name: libero_goal
        """)
    _write(tmp_path / "leaf.yaml", """
        extends:
          - _base/suite_goal.yaml
        model:
          tag: pi0
        """)
    cfg = load_config(tmp_path / "leaf.yaml")
    assert cfg.env.task_suite_name == "libero_goal"
    assert cfg.env.dataset_path == "root/libero_goal"
    assert cfg.model.tag == "pi0"


def test_circular_extends_raises(tmp_path):
    _write(tmp_path / "a.yaml", "extends:\n  - b.yaml\n")
    _write(tmp_path / "b.yaml", "extends:\n  - a.yaml\n")
    with pytest.raises(ValueError, match="circular extends"):
        load_config(tmp_path / "a.yaml")


def test_missing_parent_raises(tmp_path):
    _write(tmp_path / "leaf.yaml", "extends:\n  - _base/nope.yaml\n")
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "leaf.yaml")


# ---------------------------------------------------------------------------------------------- the methods
def test_unset_config_is_the_revised_method():
    assert resolve_config_path().name == "revised.yaml"
    cfg, path = load_retrieval_config()
    assert path.name == "revised.yaml"
    assert _beta(cfg) == 10.0
    assert _fuse_mode(cfg) == "linear"


def test_contact_is_revised_with_the_contact_split():
    contact, _ = load_retrieval_config("contact")
    revised, _ = load_retrieval_config("revised")
    assert contact["grasp"].pop("executor") == "auto" and revised["grasp"].pop("executor") == "memory"
    assert contact["grasp"]["guide"].pop("moved_check") is True
    assert revised["grasp"]["guide"].pop("moved_check") is False
    assert contact == revised


@pytest.mark.parametrize("name, beta", [("default", None), ("guided", 30.0),
                                        ("maniskill/ablation/guided_no_gate", 30.0),
                                        ("maniskill/key/noorient", 30.0),
                                        ("simpler/rerank", None)])
def test_root_methods_and_overlays_keep_their_values(name, beta):
    cfg, _ = load_retrieval_config(name)
    assert _beta(cfg) == beta
    assert _fuse_mode(cfg) == ""


def test_contact_alternates_for_the_rl_policies_and_leaves_the_base_to_the_memory_grasp():
    grasp = load_retrieval_config("contact")[0]["grasp"]
    alternating = {name for name, c in grasp["policy_competence"].items() if c >= grasp["competence_min"]}
    assert alternating == {"oft-grpo", "oft-ppo"}


def test_revised_is_guided_at_beta_10_with_linear_fusion(monkeypatch):
    revised, _ = load_retrieval_config("revised")
    monkeypatch.setenv("RAAG_REG_BETA", "10")
    guided10, _ = load_retrieval_config("guided")
    assert revised["localize"]["guide"].pop("fuse_mode") == "linear"
    assert revised.pop("episode") == {"policy_finishes": True}
    assert revised == guided10


def test_simpler_revised_is_rerank_plus_linear_fusion_and_the_stall_rescue():
    revised, path = load_retrieval_config("simpler/revised")
    assert path.parent.name == "simpler"
    assert _fuse_mode(revised) == "linear"
    rerank, _ = load_retrieval_config("simpler/rerank")
    assert rerank["localize"]["guide"]["stall_rescue"] is False
    assert revised["localize"]["guide"].pop("stall_rescue") is True
    rerank["localize"]["guide"].pop("stall_rescue")
    revised["localize"]["guide"].pop("fuse_mode")
    assert revised.pop("episode") == {"policy_finishes": True}
    assert revised == rerank


@pytest.mark.parametrize("name, on", [("revised", True), ("contact", True), ("simpler/revised", True),
                                      ("default", False), ("guided", False), ("simpler/rerank", False),
                                      ("maniskill/ablation/guided_no_gate", False),
                                      ("maniskill/ablation/servo_novla_revised", False)])
def test_the_policy_finishes_in_the_improved_method_only(name, on, monkeypatch):
    from raag.method.episode import policy_finishes

    cfg, _ = load_retrieval_config(name)
    assert policy_finishes(cfg) is on
    monkeypatch.setenv("RAAG_POLICY_FINISHES", "0")   # as the launchers' arms without the finishing turn
    assert policy_finishes(cfg) is False
    monkeypatch.setenv("RAAG_POLICY_FINISHES", "1")
    assert policy_finishes(cfg) is True


def test_explicit_environment_wins_both_ways(monkeypatch):
    monkeypatch.setenv("RAAG_FUSE_MODE", "linear")
    assert _fuse_mode(load_retrieval_config("guided")[0]) == "linear"
    monkeypatch.setenv("RAAG_FUSE_MODE", "off")
    assert _fuse_mode(load_retrieval_config("revised")[0]) == "off"


def test_an_unknown_fuse_mode_is_an_error(monkeypatch):
    monkeypatch.setenv("RAAG_FUSE_MODE", "lineer")
    with pytest.raises(ValueError, match="fuse_mode"):
        _fuse_mode(load_retrieval_config("revised")[0])


def test_loading_a_config_writes_nothing_to_the_environment():
    import os

    load_retrieval_config("revised")
    assert "RAAG_FUSE_MODE" not in os.environ


def test_no_config_means_fusion_off():
    assert _fuse_mode() == ""


# ---------------------------------------------------------------------------------------------- the guides
@pytest.mark.parametrize("name", available_configs())
def test_every_config_value_reaches_its_guide(name):
    """A key the constructor does not take fails here, and a value that does not arrive would silently run the
    constructor's default instead."""
    from raag.method.episode import make_guides

    cfg, _ = load_retrieval_config(name)
    stub = types.SimpleNamespace(robot=None, chunk_len=8, name="oft-base")
    idx = types.SimpleNamespace(reference="obj", endpoint_distance=cfg["localize"]["index"]["endpoint_distance"])
    lg, gg, tg = make_guides(stub, stub, idx, types.SimpleNamespace(), types.SimpleNamespace(reference="tgt"), cfg)
    for key, value in cfg["grasp"]["guide"].items():
        assert getattr(gg, key) == value, key
    for key, value in cfg["transport"]["guide"].items():
        assert getattr(tg, key) == value, key
    verify = cfg["transport"]["grasp_verification"]
    assert (tg.verify_grasp, tg.verify_after_steps, tg.max_relative_drift, tg.failed_release_steps) == (
        verify["enabled"], verify["verify_after_steps"], verify["max_relative_drift"], verify["failed_release_steps"])
    lcfg = cfg["localize"]["guide"]
    assert (lg.k, lg.w_pos, lg.w_q, lg.stuck_margin, lg.use_gate, lg.stall_rescue) == (
        lcfg["k_samples"], lcfg["w_pos"], lcfg["w_q"], lcfg["stuck_margin"], lcfg["use_gate"], lcfg["stall_rescue"])
    assert (lg.orient_w, lg.orient_elong_min, lg.orient_servo_steps, lg.handoff_ceiling) == (
        lcfg["orient_w"], lcfg["orient_elong_min"], lcfg["orient_servo_steps"], lcfg["handoff_ceiling"])
    assert lg.H == (lcfg["mem_h"] or 8) and lg.guided_decode == lcfg["guided_decode"]
