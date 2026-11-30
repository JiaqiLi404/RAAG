"""raag.method.episode on stub stages (no simulator): the frozen policy's turns (the hand-off and the finishing turn) and
the RAAG_METHOD dispatch.

    pytest tests/test_episode.py
"""
from __future__ import annotations

import types

import numpy as np
import pytest

from raag.method.lockstep import Step, Vla

OPEN = 1.0


class _Scene:
    """Succeeds once ``succeed_at`` steps have been taken (never by default)."""

    robot = None

    def __init__(self, succeed_at=None):
        self.t, self.succeed_at = 0, succeed_at

    def annotate(self, obs, i=0):
        return types.SimpleNamespace(grip_open=0.074, eef_pose=np.array([0, 0, 0.1, 1, 0, 0, 0], float))

    def rgb_frame(self, obs, i=0):
        return None

    def success(self, i=0):
        return self.succeed_at is not None and self.t >= self.succeed_at


def _drive(gen, scene, limit=1000):
    """Run a generator: every Vla gets one 8-step open-gripper chunk, every Step advances the scene's clock."""
    chunk = np.zeros((8, 7), np.float32)
    chunk[:, 6] = OPEN
    try:
        req = next(gen)
        while scene.t < limit:
            if isinstance(req, Vla):
                req = gen.send([chunk])
            else:
                assert isinstance(req, Step)
                scene.t += 1
                req = gen.send(scene.t)
    except StopIteration as stop:
        return stop.value
    gen.close()
    return "limit"


def _stage(result):
    def run_gen(obs, *args, **kwargs):
        return result(obs)
        yield  # noqa: B901 - a generator that returns at once
    return types.SimpleNamespace(run_gen=run_gen)


def _guides(transport_status="released"):
    guide = _stage(lambda obs: {"status": "reached", "obs": obs, "target": {}, "metrics": [], "frames": []})
    guide.policy = types.SimpleNamespace(name="oft-base")
    gguide = _stage(lambda obs: {"status": "closed", "obs": obs, "metrics": [], "frames": []})
    gguide.moved_check, gguide.index = False, types.SimpleNamespace(still_drift=None)
    tguide = _stage(lambda obs: {"stage": "transport", "status": transport_status, "success": False, "obs": obs,
                                 "metrics": [], "frames": [], "loops": []})
    return guide, gguide, tguide


def _cfg(policy_finishes):
    return {"transport": {"grasp_verification": {"max_attempts": 1}}, "localize": {"guide": {"max_steps": 64}},
            "grasp": {"guide": {"max_steps": 24}, "executor": "memory"},
            "episode": {"policy_finishes": policy_finishes}}


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for name in ("RAAG_METHOD", "RAAG_HANDOFF_AFTER_LOCALIZE", "RAAG_HANDOFF_CLOSED_START", "RAAG_SKIP_LOCALIZE",
                 "RAAG_MEM_SELECT", "RAAG_POLICY_FINISHES"):
        monkeypatch.delenv(name, raising=False)


def test_policy_alone_stops_at_success_or_its_cap():
    from raag.method.episode import policy_alone_gen

    scene = _Scene(succeed_at=10)
    live = {"steps": 0, "obs": None, "frames": []}
    assert _drive(policy_alone_gen(scene, live, collect_frames=False, max_steps=96), scene) is True
    assert live["steps"] == 10 and live["obs"] == 10
    scene = _Scene()
    live = {"steps": 0, "obs": None, "frames": []}
    assert _drive(policy_alone_gen(scene, live, collect_frames=False, max_steps=20), scene) is False
    assert live["steps"] == 20
    scene = _Scene()   # no cap: it runs until the driver ends the episode
    assert _drive(policy_alone_gen(scene, {"steps": 0, "obs": None, "frames": []}, collect_frames=False),
                  scene, limit=300) == "limit"


def test_the_hand_off_gives_the_policy_96_steps(monkeypatch):
    from raag.method.episode import episode_gen

    monkeypatch.setenv("RAAG_HANDOFF_AFTER_LOCALIZE", "1")
    scene = _Scene()
    out = _drive(episode_gen(scene, *_guides(), _cfg(False), obs=0, collect_frames=False), scene)
    tt = out[3]
    assert scene.t == 96 and list(tt) == ["status", "success", "steps", "obs", "metrics", "frames", "loops", "attempt"]
    assert (tt["status"], tt["success"], tt["steps"]) == ("handoff_maxsteps", False, 96)
    scene = _Scene(succeed_at=30)
    tt = _drive(episode_gen(scene, *_guides(), _cfg(False), obs=0, collect_frames=False), scene)[3]
    assert (tt["status"], tt["success"], tt["steps"]) == ("handoff", True, 30)


def test_the_policy_finishes_once_raags_routine_has_ended():
    from raag.method.episode import episode_gen

    scene = _Scene(succeed_at=12)
    out = _drive(episode_gen(scene, *_guides("released"), _cfg(True), obs=0, collect_frames=False), scene)
    tt, attempts = out[3], out[4]
    assert (tt["stage"], tt["status"], tt["success"], tt["steps"], tt["after"]) == (
        "finish", "policy_success", True, 12, "released")
    assert len(attempts) == 2 and attempts[-1]["transport"] is tt
    scene = _Scene(succeed_at=12)
    out = _drive(episode_gen(scene, *_guides("released"), _cfg(False), obs=0, collect_frames=False), scene)
    assert out[3]["status"] == "released" and scene.t == 0


def test_a_method_arm_returns_before_the_finishing_turn(monkeypatch):
    """RAAG_METHOD arms end the episode themselves; raag.method.episode looks the generator up at call time, so a
    monkeypatch of raag.comparisons.baselines (analysis.bench_efficiency's timers) reaches it."""
    import raag.comparisons.baselines
    from raag.method.episode import episode_gen

    calls = []

    def fake_rtcache_gen(scene, obs, env_i=0, collect_frames=True):
        calls.append(obs)
        return None, {"status": "rtcache"}, None, {"status": "maxsteps", "success": False}, []
        yield  # noqa: B901 - a generator that returns at once

    monkeypatch.setattr(raag.comparisons.baselines, "rtcache_gen", fake_rtcache_gen)
    monkeypatch.setenv("RAAG_METHOD", "rtcache")
    scene = _Scene(succeed_at=5)
    out = _drive(episode_gen(scene, *_guides(), _cfg(True), obs=0, collect_frames=False), scene)
    assert calls == [0] and out[3] == {"status": "maxsteps", "success": False} and scene.t == 0
