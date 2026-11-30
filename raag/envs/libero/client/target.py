"""The current target at every request, which RAAG's client (raag.envs.libero.client.raag) retrieves its memory for.

The plan: the task's goal predicates that put one thing on or in another (a task that also opens, turns or puts into
something jointed has none; RAAG's pplan=1 keeps its moves). Of the moves not yet done: while the hand holds one's
thing (raag.envs.libero.things.held_thing), where that thing goes; otherwise the nearest of their things to the hand.
A thing let go with its seen middle over the destination's seen points is placed; a target seen too little is none.
"""

from __future__ import annotations

import numpy as np

from raag.envs.libero.client.base import PolicyClient

SUPPORT = ("on", "in")      # goal predicates that move one thing onto or into another
OVER = 0.02                 # m: a thing let go within this of the destination's seen extent (x, y) is where it goes


def entity_of(names: list[str], arg) -> int | None:
    """A goal predicate's argument -> the entity it names; a region (plate_1_..._region) -> the thing it belongs to."""
    s = str(arg)
    if s in names:
        return names.index(s)
    hits = [i for i, n in enumerate(names) if "/" not in n and s.startswith(n + "_")]
    return max(hits, key=lambda i: len(names[i])) if hits else None


def goal_moves(sim, names: list[str]) -> list[tuple[int, int]]:
    """The task's goal predicates that put one thing on or in another, in their order: (thing, where it goes)."""
    out = []
    for pred in sim.inner.parsed_problem["goal_state"]:
        if str(pred[0]).lower() in SUPPORT and len(pred) == 3:
            a, b = entity_of(names, pred[1]), entity_of(names, pred[2])
            if a is not None and b is not None:
                out.append((a, b))
    return out


def all_moves(sim, names: list[str]) -> bool:
    """Every goal predicate of the task puts one thing on or in another (and names things the scene has)."""
    return len(goal_moves(sim, names)) == len(sim.inner.parsed_problem["goal_state"])


def into_jointed(sim, names: list[str]) -> bool:
    """An "in" goal predicate's destination has jointed parts (a drawer, a door): it must be opened first."""
    for pred in sim.inner.parsed_problem["goal_state"]:
        if str(pred[0]).lower() == "in" and len(pred) == 3:
            b = entity_of(names, pred[2])
            if b is not None and any(n.startswith(names[b] + "/") for n in names):
                return True
    return False


def task_plan(sim, names: list[str]) -> list[tuple[int, int]]:
    """The moves the client follows: the goal's, when every goal predicate is a move and none goes into something
    jointed; else none (the policy alone)."""
    return goal_moves(sim, names) if all_moves(sim, names) and not into_jointed(sim, names) else []


class TargetPolicy(PolicyClient):
    """openpi's LIBERO client that reads the current target from the simulator at every request: attach() with every
    task's simulator, _target() the target and its seen points."""

    def __init__(self, host: str, port: int, *, replan_steps: int, connect_timeout_s: float):
        super().__init__(host, port, replan_steps=replan_steps, connect_timeout_s=connect_timeout_s)
        self._sim = self._geo = None
        self._plan: list[tuple[int, int]] = []

    # ------------------------------------------------------------------ the task
    def attach(self, sim) -> None:
        """(eval_libero, with every new task's simulator) The geometry to read and the task's supported predicates."""
        from raag.envs.libero.things import Things

        self._sim, self._geo = sim, Things(sim)
        self._plan = task_plan(sim, [e["name"] for e in self._geo.ents])

    def reset(self, instruction: str, seed: int | None = None) -> None:
        super().reset(instruction, seed)
        self._done, self._held_i, self._last = set(), None, None

    def _letgo(self, i: int, Po: np.ndarray, Pd: np.ndarray, h: np.ndarray, placed: bool) -> None:
        """(observation only) The plan's move i let go - its thing's and destination's seen points, the hand, whether
        it was counted done. Nothing here; RAAG's trace keeps it."""

    # ------------------------------------------------------------------ the current target
    def _cameras(self, cam: np.ndarray, geom: np.ndarray, depth: np.ndarray) -> np.ndarray:
        """The camera matrices (world -> pixel, raag.envs.libero.things.CAMERAS order) the seen points are lifted
        with: the simulator's own, as they are now (RAAG's calib= may re-fit the front one from this frame's robot
        pixels, geom, and depth)."""
        return cam

    def _views(self) -> tuple[int, ...]:
        """Which cameras' pictures the seen points come from (raag.envs.libero.things.CAMERAS indices): both."""
        return (0, 1)

    def _perceive(self, img: np.ndarray, ent: np.ndarray, depth=None, cam=None) -> np.ndarray:
        """Which entity each pixel is taken to show: the simulator's segmentation as it is. (A subclass may put a
        segmenter's choice in its place: RAAG's seg=sam3id.)"""
        return ent

    def _target(self) -> dict | None:
        """The current target this request and what it is seen as (the hand, the target's seen points about their
        middle o, what the hand holds), or None (no target: a task left as it is, its predicates done, or the target
        seen too little)."""
        from raag.envs.libero.things import (
            SEEN_MIN,
            frame_view,
            held_thing,
            seen_points,
            thing_mask,
        )

        if self._sim is None or not self._plan or len(self._done) >= len(self._plan):
            return None
        sim, geo = self._sim, self._geo
        img, depth, ent, cam, geom = frame_view(sim.inner.sim, geo.own)
        ent = self._perceive(img, ent, depth, cam)                      # (which entity each pixel is taken to show)
        cam, views = self._cameras(cam, geom, depth), self._views()     # (the cameras first: calib= readies the front)

        def pts(k: int) -> np.ndarray:
            m = {c: thing_mask(ent[c], depth[c], k) for c in views}
            return np.concatenate([seen_points(depth[c], cam[c], m[c]) if m[c].any() else np.zeros((0, 9))
                                   for c in views])

        h, R, w = sim.eef_pos(), sim.eef_rotation(), sim.finger_gap()
        closing = self._last is not None and self._last[6] > 0          # (the last command carried out)
        free = {k: pts(k) for k in range(geo.K) if geo.kinds[k] == "free"}
        hd = held_thing(free, geo.kinds, R, h, w, closing)
        undone = [i for i in range(len(self._plan)) if i not in self._done]
        held_i = next((i for i in undone if self._plan[i][0] == hd), None)
        if held_i is None and self._held_i is not None and not closing:   # let go
            obj, dst = self._plan[self._held_i]
            Po, Pd = free.get(obj, np.zeros((0, 9))), (free[dst] if dst in free else pts(dst))
            placed = self._over(Po, Pd)
            self._letgo(self._held_i, Po, Pd, h, placed)
            if placed:
                self._done.add(self._held_i)
                undone.remove(self._held_i)
            self._held_i = None
        if held_i is not None:                                         # holding one's thing: where it goes
            self._held_i = held_i
            i = held_i
        else:                                                          # the nearest thing still to be put away
            near = [(float(np.linalg.norm(np.median(free[self._plan[j][0]][:, :3], axis=0) - h)), j) for j in undone
                    if len(free.get(self._plan[j][0], ())) >= SEEN_MIN]
            if not near:
                return None
            i = min(near)[1]
        obj, dst = self._plan[i]
        return self._seen(i, obj, dst if hd == obj else obj, hd, free, pts, h, R, w)

    def _seen(self, i: int, obj, target: int, hd: int, free: dict, pts, h, R, w) -> dict | None:
        """_target's answer once the target is chosen (None: the target seen too little)."""
        from raag.envs.libero.things import SEEN_MIN

        Pt = free[target] if target in free else pts(target)
        if len(Pt) < SEEN_MIN:
            return None
        return {"step": i, "obj": obj, "target": target, "held": hd, "free": free, "o": np.median(Pt[:, :3], axis=0),
                "h": h, "R": R, "w": w}

    @staticmethod
    def _over(Po: np.ndarray, Pd: np.ndarray) -> bool:
        """The thing's seen middle within OVER of the destination's seen extent in x and y, and not below its lowest
        seen point."""
        if len(Po) < 1 or len(Pd) < 1:
            return False
        m = np.median(Po[:, :3], axis=0)
        lo, hi = Pd[:, :3].min(0), Pd[:, :3].max(0)
        return bool(np.all(m[:2] > lo[:2] - OVER) and np.all(m[:2] < hi[:2] + OVER) and m[2] > lo[2])
