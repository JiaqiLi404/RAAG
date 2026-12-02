"""The builds of the ManiSkill OpenVLA-OFT policies: the base policy's LoRA is merged once, by rlinf's own build (its
``lora_path``), and the RL checkpoints take none.

    pytest tests/test_oft_policy.py
"""
from __future__ import annotations

import types

import pytest

from raag import paths
from raag.policies import oft


@pytest.fixture
def built(monkeypatch):
    """The rlinf configs the builder was asked to build; the models it returns cannot be merged any further."""
    cfgs = []

    def build(cfg):
        cfgs.append(cfg)
        return types.SimpleNamespace(cfg=cfg)

    monkeypatch.setattr(oft, "_build_model", build)
    return cfgs


def test_the_base_policys_lora_is_merged_once(built):
    model = oft.build_oft_base("oft-base")
    (cfg,) = built
    assert cfg.model_path == paths.path("OFT_BASE_MAIN")
    assert cfg.lora_path == paths.path("OFT_BASE_LORA")
    assert cfg.is_lora is False   # with is_lora, rlinf's get_model loads the adapter once more
    assert model.cfg is cfg       # and nothing is merged on top of what the build returns


@pytest.mark.parametrize("name, key", [("oft-grpo", "OFT_GRPO"), ("oft-ppo", "OFT_PPO")])
def test_the_rl_checkpoints_take_no_lora(built, name, key):
    oft.build_oft_base(name)
    (cfg,) = built
    assert cfg.model_path == paths.path(key)
    assert cfg.lora_path is None
    assert cfg.is_lora is False


def test_an_unknown_policy_is_refused(built):
    with pytest.raises(ValueError, match="unsupported"):
        oft.build_oft_base("oft-sft")
    assert built == []
