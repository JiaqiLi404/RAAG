"""Policy bindings: one PolicyAdapter per frozen VLA, selected by name.

    oft-base | oft-ppo | oft-grpo          OpenVLA-OFT on ManiSkill (``raag.policies.oft``)
    simpler-openvla | simpler-spatialvla   the SIMPLER policies (``raag.policies.simpler``)

Imports are lazy (OFT and the SimplerEnv stack live in separate venvs). Call ``.load()`` on the result.
"""
from __future__ import annotations

POLICY_NAMES = ("oft-base", "oft-ppo", "oft-grpo", "simpler-openvla", "simpler-spatialvla")


def make_policy(name, **kw):
    """The named PolicyAdapter; kwargs go to its constructor."""
    if name.startswith("oft"):
        from raag.policies.oft import OFTPolicy
        return OFTPolicy(init=name, **kw)
    if name == "simpler-openvla":
        from raag.policies.simpler import SimplerOpenVLAPolicy
        return SimplerOpenVLAPolicy(init=name, **kw)
    if name == "simpler-spatialvla":
        from raag.policies.simpler import SimplerSpatialVLAPolicy
        return SimplerSpatialVLAPolicy(init=name, **kw)
    raise ValueError(f"unknown policy '{name}' (known: {', '.join(POLICY_NAMES)})")
