"""Segmentation of a recorded trajectory from deployable signals (no object 3-D): its soft phase, its gripper close
onsets and whether the fingers physically closed onto something.

  close_f   the frame the first sustained gripper-close command takes effect (grasp -> transport);
  release_f the frame of the first reopen after it;
  alpha     per frame before close_f, the horizontal approach's completion in [0, 1] from d_xy (the object's ground
            estimate minus the gripper's xy); 1 from close_f on. ``w_topk`` (alpha before close_f, 0 after) and
            ``dxy`` are stored with it in the bank.
"""
from __future__ import annotations

import numpy as np

from raag.core.embodiment import profile
from raag.core.geometry import dxy_world
from raag.method.localize import D_LO

BLUE, YELLOW, GREEN, GREY = (0, 0, 255), (255, 220, 0), (0, 200, 0), (128, 128, 128)


def _smooth(x, k=3):
    x = np.asarray(x, float)
    if len(x) < k or k < 2:
        return x
    p = k // 2
    return np.convolve(np.pad(x, p, mode="edge"), np.ones(k) / k, mode="valid")  # edge-pad, no zero drag


def soft_phase(obs_list, actions, is_close_cmd, d_hi=0.12, d_lo=D_LO):
    n = len(obs_list)
    T = len(actions)

    # d_xy = |object ground xy - gripper xy|; nan where the object is not seen
    dxy = np.full(n, np.nan)
    for f, o in enumerate(obs_list):
        g = getattr(o, "obj_ground_xy", None)
        if g is not None and np.all(np.isfinite(g)):
            dxy[f] = dxy_world(g, o.eef_pose)

    cc = np.array([bool(is_close_cmd(a)) for a in actions], bool) if T else np.zeros(0, bool)
    close_act = T   # ACTION index of the (sustained) close command
    for t in range(T - 1):
        if cc[t] and cc[t + 1]:
            close_act = t
            break
    if close_act == T and T and cc.any():
        close_act = int(np.where(cc)[0][0])
    close_f = min(close_act + 1, n)   # FRAME where close takes effect (action t -> frame t+1)

    release_f = n
    for t in range(close_act, T):     # first reopen AFTER the close action
        if not cc[t]:
            release_f = min(t + 1, n)
            break

    # forward-fill nan d_xy (object briefly invisible), smooth, map to alpha
    filled = np.empty(n)
    last = d_hi
    for f in range(n):
        if np.isfinite(dxy[f]):
            last = dxy[f]
        filled[f] = last
    ds = _smooth(filled)
    alpha = np.clip((d_hi - ds) / (d_hi - d_lo + 1e-9), 0.0, 1.0)
    alpha[close_f:] = 1.0          # post-close = transport

    w_topk = alpha.copy()
    w_topk[close_f:] = 0.0

    return {
        "alpha": alpha.astype(np.float32),
        "w_topk": w_topk.astype(np.float32),
        "dxy": np.nan_to_num(dxy, nan=-1.0).astype(np.float32),
        "close_f": int(close_f),
        "release_f": int(release_f),
    }


def frame_color(f, ph):
    """blue->yellow by alpha during approach/grasp (pre-close); green in transport; grey after release."""
    if f >= ph["release_f"]:
        return GREY
    if f >= ph["close_f"]:
        return GREEN
    a = float(ph["alpha"][f])
    return tuple(int(round((1 - a) * b + a * y)) for b, y in zip(BLUE, YELLOW))


def n_close_onsets(acts, is_close_cmd):
    """Gripper close onsets (open -> close transitions) over the executed actions; a clean memory has exactly one."""
    n, prev = 0, False
    for a in acts:
        cur = bool(is_close_cmd(a))
        if cur and not prev:
            n += 1
        prev = cur
    return n


def physical_grasp(obs_list, close_f, robot=None):
    """Whether the fingers closed onto something after close_f, from the finger width alone: (ok, drop,
    post_min_ratio), the drop from the pre-close median and the post-close minimum as ratios to it, against the
    robot's grasp_drop_min and grasp_post_ratio_min."""
    g = np.array([float(o.grip_open) for o in obs_list], float)
    if close_f >= len(g):
        return False, 0.0, 1.0
    pre = float(np.median(g[:max(close_f, 1)]))
    post_min = float(np.min(g[close_f:]))
    drop = (pre - post_min) / (abs(pre) + 1e-9)
    post_ratio = post_min / (abs(pre) + 1e-9)
    r = robot or profile()
    return (drop >= r.grasp_drop_min) and (post_ratio >= r.grasp_post_ratio_min), drop, post_ratio
