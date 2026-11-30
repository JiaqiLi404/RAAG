"""Environment bindings: one SceneAdapter per environment, selected by name.

    maniskill   ManiSkill3 PutOnPlateInScene25 (``raag.envs.maniskill``)
    simpler     the SIMPLER bridge tasks on the original simpler_env stack (``raag.envs.simpler``)

LIBERO runs as its own client/server harness (``raag.envs.libero``): the frozen policies are served from their own
environments and RAAG acts as a client of the policy server, so it does not go through a SceneAdapter.

Imports are lazy: selecting one environment never loads another's simulator.
"""
from __future__ import annotations

SCENE_NAMES = ("maniskill", "simpler")


def scene_class(name):
    """The SceneAdapter class of an environment (callers construct one scene per condition and read the class's
    ``eval_conditions()``)."""
    if name == "maniskill":
        from raag.envs.maniskill.scene import ManiSkillScene
        return ManiSkillScene
    if name == "simpler":
        from raag.envs.simpler import SimplerEnvScene
        return SimplerEnvScene
    raise ValueError(f"unknown scene '{name}' (known: {', '.join(SCENE_NAMES)})")


def make_scene(name, **kw):
    """Construct (but do not ``.make()``) the named SceneAdapter; kwargs go to its constructor (e.g. env_id,
    num_envs, and the annotation knobs from ``raag.method.episode.scene_kwargs``)."""
    return scene_class(name)(**kw)
