"""Find the grasp and the release in a demonstration, from the gripper signal alone.

The SO101 gripper channel is an absolute finger position whose closed width is the object's
width, and an episode starts and ends with the gripper shut, so no fixed threshold finds the
grasp. The order of events does: the last sustained opening is the release and the last
sustained closing before it is the grasp, with runs measured as a fraction of the signal's range.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Share of the signal's range a run must cover to count as sustained.
MOVE_FRAC = 0.15
# Per-step motion below this share of the range counts as holding still.
FLAT_FRAC = 0.02


@dataclass
class GraspSpan:
    """The single grasp in one demonstration."""

    close_f: int       # first frame of the carry: the fingers have finished closing
    release_f: int     # first frame of the release: the fingers have started opening
    open_before: float # widest the gripper got before the grasp
    plateau: float     # median openness while carrying -- the object's width
    post_min: float    # narrowest while carrying

    @property
    def carry(self) -> int:
        return self.release_f - self.close_f

    def drop(self) -> float:
        return (self.open_before - self.post_min) / (abs(self.open_before) + 1e-9)

    def post_ratio(self) -> float:
        return self.post_min / (abs(self.open_before) + 1e-9)

    def is_physical_grasp(self, robot=None) -> bool:
        """The scale-free grasp test of `raag.memory.collect._physical_grasp`, same thresholds."""
        from raag.core.embodiment import SO101, profile

        r = robot or (profile() if profile().name == "so101" else SO101)
        return self.drop() >= r.grasp_drop_min and self.post_ratio() >= r.grasp_post_ratio_min


def _sustained_runs(signal: np.ndarray) -> list[tuple[int, int, int]]:
    """(direction, start, end) for each stretch that moves the signal meaningfully."""
    span = float(signal.max() - signal.min())
    if span <= 0:
        return []
    steps = np.diff(signal)
    flat = FLAT_FRAC * span
    direction = np.where(np.abs(steps) < flat, 0, np.sign(steps)).astype(int)

    runs, index = [], 0
    while index < len(direction):
        sign = direction[index]
        end = index
        while end < len(direction) and direction[end] == sign:
            end += 1
        if sign and abs(steps[index:end].sum()) > MOVE_FRAC * span:
            runs.append((sign, index, end))
        index = end
    return runs


def find_grasp(gripper: np.ndarray) -> GraspSpan | None:
    """Locate the grasp in one episode's gripper trace, or None if it has no clean one.

    Args:
        gripper: (T,) openness per frame, larger = more open.
    """
    signal = np.asarray(gripper, dtype=float).reshape(-1)
    if signal.size < 8:
        return None
    runs = _sustained_runs(signal)
    openings = [r for r in runs if r[0] > 0]
    if not openings:
        return None
    release = openings[-1]
    closings = [r for r in runs if r[0] < 0 and r[2] <= release[1]]
    if not closings:
        return None

    close_f, release_f = int(closings[-1][2]), int(release[1])
    if release_f - close_f < 4:
        return None
    carrying = signal[close_f:release_f]
    return GraspSpan(
        close_f=close_f,
        release_f=release_f,
        open_before=float(signal[:close_f].max()),
        plateau=float(np.median(carrying)),
        post_min=float(carrying.min()),
    )
