"""The front camera re-fitted from the robot's own parts (calib=stale_pose, calib=auto's re-fit).

Inputs a deployed robot has: forward kinematics, the front picture's robot pixels by part, the front depth and the
stale calibration. Each part seen whole gives one correspondence: the middle of its pixels lifted with the stale
camera against its anchor (raag.envs.libero.bank.cameras anchors) carried by forward kinematics. Both cameras share their
intrinsics, so the true lift is a rigid motion T of the stale one: Kabsch over the episode's correspondences, the worst
left out, and the camera M_stale inv(T). Until the points are off one line the caller keeps to the wrist camera.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from raag.envs.libero.things import camera_centre

KEEP_MAD = 0.02        # m: an anchor's frames agree this well (bank.cameras anchors); calib=auto's tolerance
MIN_PIX = 40           # a part's pixels with depth, for its middle
EDGE = 2               # px: a part touching the picture's border is cut off - its middle is not the anchor's
MAX_PAIRS = 600        # correspondences kept (the oldest dropped)
SPREAD = 0.03          # m: the correspondences' spread across the line through them, for a pose (else degenerate)


def whole(rows: np.ndarray, cols: np.ndarray, H: int, W: int) -> bool:
    """A part's pixels (rows, cols) many enough (MIN_PIX) and off the picture's border (EDGE): seen whole."""
    return bool(len(rows) >= MIN_PIX and rows.min() >= EDGE and cols.min() >= EDGE and rows.max() < H - EDGE
                and cols.max() < W - EDGE)


def lift(depth: np.ndarray, M: np.ndarray, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """Pixels (rows, cols) with their depth, lifted to world points with the camera M (world -> pixel, 4 x 4)."""
    z = depth[rows, cols].astype(np.float64)
    U = np.stack([cols * z, rows * z, z, np.ones_like(z)])
    return (np.linalg.inv(M) @ U)[:3].T


def kabsch(A: np.ndarray, B: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """R, t with B ~ R A + t (least squares, a proper rotation)."""
    a, b = A.mean(0), B.mean(0)
    H = (A - a).T @ (B - b)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T)) or 1.0
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    return R, b - R @ a


def robust_kabsch(A: np.ndarray, B: np.ndarray, rounds: int = 3) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """kabsch, refitted twice without the correspondences off by more than max(3 x median, 2 cm); the kept ones."""
    keep = np.ones(len(A), bool)
    R, t = kabsch(A, B)
    for _ in range(rounds - 1):
        r = np.linalg.norm(A @ R.T + t - B, axis=1)
        k = r <= max(3.0 * float(np.median(r[keep])), 0.02)
        if k.sum() < 3 or np.array_equal(k, keep):
            break
        keep = k
        R, t = kabsch(A[keep], B[keep])
    return R, t, keep


def spread(A: np.ndarray) -> float:
    """The points' RMS distance from the best line through them (m): a rigid fit needs them off one line."""
    if len(A) < 3:
        return 0.0
    s = np.linalg.svd(A - A.mean(0), compute_uv=False)
    return float(s[1] / np.sqrt(len(A)))


class Anchors:
    """robot_anchors.npz (raag.envs.libero.bank.cameras anchors): per body name its anchor (body frame, m)."""

    def __init__(self, path: str | Path):
        Z = np.load(path, allow_pickle=True)
        self.names = [str(x) for x in Z["names"]]
        self.local = np.asarray(Z["local"], np.float64)            # (n, 3)
        self.idx = {n: i for i, n in enumerate(self.names)}


class SelfCalib:
    """One episode's re-calibration of the front camera from the robot's own parts."""

    def __init__(self, anchors: Anchors):
        self.A = anchors
        self.cs: list = []                      # stale-lifted middles
        self.ws: list = []                      # their anchors by forward kinematics
        self.T = None                           # 4 x 4: stale lift -> world
        self.info: dict = {}
        self._bodies = None

    def _body_map(self, mj):
        if self._bodies is None:
            m = mj.model
            names = [m.body_id2name(int(b)) or "" for b in range(m.nbody)]
            self._bodies = (np.asarray(m.geom_bodyid), names)
        return self._bodies

    def update(self, mj, geom: np.ndarray, depth: np.ndarray, M_stale: np.ndarray) -> np.ndarray | None:
        """This frame's robot parts -> the re-fitted front camera (world -> pixel), or None (none yet).
        geom: the front picture's geom per pixel (-1 none); depth: its depth (m)."""
        gb, names = self._body_map(mj)
        H, W = geom.shape
        ok = (geom >= 0) & (depth < 3.0)
        body = np.where(ok, gb[np.clip(geom, 0, len(gb) - 1)], -1)
        xpos, xmat = mj.data.body_xpos, mj.data.body_xmat
        for b in np.unique(body[body >= 0]):
            i = self.A.idx.get(names[b])
            if i is None:
                continue
            rows, cols = np.nonzero(body == b)
            if not whole(rows, cols, H, W):
                continue
            self.cs.append(lift(depth, M_stale, rows, cols).mean(0))
            self.ws.append(xpos[b] + xmat[b].reshape(3, 3) @ self.A.local[i])
        del self.cs[:-MAX_PAIRS], self.ws[:-MAX_PAIRS]
        A, B = np.asarray(self.cs), np.asarray(self.ws)
        if len(A) < 3 or spread(A) < SPREAD:
            return None
        R, t, keep = robust_kabsch(A, B)
        self.T = np.eye(4)
        self.T[:3, :3], self.T[:3, 3] = R, t
        r = np.linalg.norm(A[keep] @ R.T + t - B[keep], axis=1)
        self.info = {"n": int(len(A)), "kept": int(keep.sum()), "res": float(np.median(r))}
        return M_stale @ np.linalg.inv(self.T)

    def stale_residual(self) -> float | None:
        """(m) The median distance between the robot's parts as the STALE camera lifts them and where
        forward kinematics puts their anchors, over this episode's correspondences so far: about the anchors' own
        scatter while the stale calibration still holds, far more once the camera has moved. None: no part seen yet."""
        if not self.cs:
            return None
        return float(np.median(np.linalg.norm(np.asarray(self.cs) - np.asarray(self.ws), axis=1)))


def cam_error(M_fit: np.ndarray, M_true: np.ndarray) -> tuple[float, float]:
    """(degrees, m) between two cameras of the same intrinsics: the turn and the distance of their centres."""
    E = np.linalg.inv(M_true) @ M_fit                                 # (rigid when the intrinsics agree)
    ang = float(np.degrees(np.arccos(np.clip((np.trace(E[:3, :3]) - 1.0) / 2.0, -1.0, 1.0))))
    return ang, float(np.linalg.norm(camera_centre(M_fit) - camera_centre(M_true)))


def point_error(M_fit: np.ndarray, M_true: np.ndarray, P: np.ndarray) -> float:
    """(m) How far a point truly at P is lifted from its own pixel and depth with M_fit instead of M_true."""
    X = np.linalg.inv(M_fit) @ (M_true @ np.append(np.asarray(P, np.float64), 1.0))
    return float(np.linalg.norm(X[:3] / X[3] - P))
