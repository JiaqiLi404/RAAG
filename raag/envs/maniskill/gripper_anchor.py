"""Fit the gripper's visual anchor and test camera self-correction offline (ManiSkill PutOnPlate25).

The anchor is the point, fixed in the TCP frame, whose image projection is the centroid of the gripper's
segmentation mask. It is a robot constant, fitted once from frames with a known camera. At run time the
gripper's 3D position is known from forward kinematics, so the gap between the anchor's projection under
the camera pose RAAG believes and the gripper mask actually observed measures the calibration error at
the gripper. Shifting the object's and receptacle's mask centroids by that gap before back-projecting
them makes their positions consistent with the gripper's, which is what the gripper-object relation needs.

No policy is loaded: the arm is servoed toward random points around the object (ground-truth object
positions are used ONLY to generate motion and to score the correction, never by the correction).

  python -m raag.envs.maniskill.gripper_anchor --out gripper_anchor.json [--ne 4] [--steps 60] [--conds 4]
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from raag.core import image as IU

# gripper-mask centroids closer than this to the image border are biased (part of the gripper is cut
# off): such frames are used neither for the fit nor at run time (raag.envs.maniskill.scene)
EDGE_MIN_PX = 80


def _quat2mat(q):
    w, x, y, z = (float(v) for v in q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def perturb(E, deg, cm, rng):
    """Camera pose off by exactly deg degrees (random axis) and cm centimetres (random direction)."""
    R, t = E[:, :3], E[:, 3]
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis) + 1e-12
    ang = np.deg2rad(deg)
    Kx = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    dR = np.eye(3) + np.sin(ang) * Kx + (1 - np.cos(ang)) * (Kx @ Kx)
    d = rng.normal(size=3)
    dt = d / (np.linalg.norm(d) + 1e-12) * cm / 100.0
    Rc, C = R.T, -R.T @ t
    Rc2, C2 = Rc @ dR, C + Rc @ dt
    out = np.zeros((3, 4))
    out[:, :3] = Rc2.T
    out[:, 3] = -Rc2.T @ C2
    return out


def anchor_world(rec, c):
    return np.asarray(rec["tcp"], float) + _quat2mat(rec["q"]) @ np.asarray(c, float)


def fit_anchor(recs):
    from scipy.optimize import least_squares

    def res(c):
        out = []
        for r in recs:
            uv = IU.project(np.asarray(r["K"]), np.asarray(r["E"]), anchor_world(r, c))
            out += [uv[0] - r["grip_px"][0], uv[1] - r["grip_px"][1]] if uv else [0.0, 0.0]
        return np.asarray(out)

    sol = least_squares(res, np.array([0.0, 0.0, 0.03]), loss="soft_l1", f_scale=3.0)
    r = res(sol.x).reshape(-1, 2)
    return sol.x, np.linalg.norm(r, axis=1)


def correction_px(rec, c, E_believed):
    uv = IU.project(np.asarray(rec["K"]), E_believed, anchor_world(rec, c))
    if uv is None:
        return None
    return np.array([uv[0] - rec["grip_px"][0], uv[1] - rec["grip_px"][1]])


def evaluate(recs, c, deg, cm, trials=3, seed=0):
    """Object / receptacle back-projection error vs the exact-calibration estimate, with and without the
    gripper-anchored shift, binned by the TCP-object distance."""
    rng = np.random.default_rng(seed)
    rows = []
    for r in recs:
        K, E = np.asarray(r["K"]), np.asarray(r["E"])
        for _ in range(trials):
            Eb = perturb(E, deg, cm, rng) if deg or cm else E
            w = correction_px(r, c, Eb)
            for key in ("obj_px", "tgt_px"):
                px = r.get(key)
                if px is None:
                    continue
                ref = IU.backproject_to_plane(K, E, px[0], px[1], r["table_z"])
                raw = IU.backproject_to_plane(K, Eb, px[0], px[1], r["table_z"])
                cor = None if w is None else IU.backproject_to_plane(K, Eb, px[0] + w[0], px[1] + w[1],
                                                                      r["table_z"])
                if ref is None or raw is None or cor is None:
                    continue
                d = r["d_obj"] if key == "obj_px" else r["d_tgt"]
                rows.append((key, d, float(np.linalg.norm(raw - ref)), float(np.linalg.norm(cor - ref))))
    return rows


def summarize(rows, title):
    print(f"\n== {title}  (errors in cm vs the exact-calibration estimate; median / 90th pct)")
    bins = [(0, 0.05), (0.05, 0.10), (0.10, 0.20), (0.20, 1.0)]
    for key in ("obj_px", "tgt_px"):
        for lo, hi in bins:
            sel = [(a, b) for k, d, a, b in rows if k == key and lo <= d < hi]
            if not sel:
                continue
            a = np.array([x[0] for x in sel]) * 100
            b = np.array([x[1] for x in sel]) * 100
            print(f"   {key[:3]} gripper {lo * 100:3.0f}-{hi * 100:3.0f} cm away  n={len(sel):5d}  "
                  f"uncorrected {np.median(a):5.2f} / {np.percentile(a, 90):5.2f}   "
                  f"corrected {np.median(b):5.2f} / {np.percentile(b, 90):5.2f}")


def collect(ne, steps, n_conds, seed):
    from raag.envs.maniskill.scene import ManiSkillScene

    rng = np.random.default_rng(seed)
    recs = []
    conds = ManiSkillScene.eval_conditions()
    pick = [conds[0]] + [conds[k] for k in rng.choice(np.arange(1, len(conds)), n_conds - 1, replace=False)]
    for cond in pick:
        scene = ManiSkillScene.make_for_condition(cond, num_envs=ne)
        obs = scene.reset_batch(None, [int(s) for s in rng.integers(0, 10_000, ne)], cond["split"])
        goals = [None] * ne
        grip = [1.0] * ne
        for t in range(steps):
            acts = []
            for i in range(ne):
                ro = scene.annotate(obs, i)
                if t % 12 == 0 or goals[i] is None:
                    base = np.asarray(ro.sim_obj_xyz if rng.random() < 0.7 else ro.sim_tgt_xyz, float)[:3]
                    off = rng.normal(size=3) * np.array([0.05, 0.05, 0.0])
                    off[2] = rng.uniform(0.0, 0.15)
                    goals[i] = base + off
                    grip[i] = 1.0 if rng.random() < 0.7 else -1.0
                a = np.asarray(scene.servo_action(goals[i], None, i=i), np.float32).reshape(-1)
                a[-1] = grip[i]
                acts.append(a)
                gm = ro.grip_mask
                if gm is None or int(gm.sum()) < 40:
                    continue
                gp = IU.mask_centroid_pixel(gm)
                op = IU.mask_centroid_pixel(ro.obj_mask) if ro.obj_mask is not None else None
                tp = IU.mask_centroid_pixel(ro.tgt_mask) if ro.tgt_mask is not None else None
                tcp = np.asarray(ro.eef_pose, float)[:3]
                recs.append({
                    "cond": cond["label"], "t": t, "K": scene._K_v[i].tolist(), "E": scene._E_v[i].tolist(),
                    "tcp": tcp.tolist(), "q": np.asarray(ro.eef_pose, float)[3:7].tolist(),
                    "grip_open": float(ro.grip_open), "grip_px": list(gp), "grip_n": int(gm.sum()),
                    "img_hw": [int(gm.shape[0]), int(gm.shape[1])],
                    "obj_px": list(op) if op else None, "tgt_px": list(tp) if tp else None,
                    "d_obj": float(np.linalg.norm(np.asarray(ro.sim_obj_xyz, float)[:3] - tcp)),
                    "d_tgt": float(np.linalg.norm(np.asarray(ro.sim_tgt_xyz, float)[:3] - tcp)),
                    "table_z": float(scene.table_z)})
            obs = scene.step_batch(np.stack(acts))
        try:
            scene.env.close()
        except Exception:
            pass
        print(f"[anchor] {cond['label']}: {len(recs)} gripper frames so far", flush=True)
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--ne", type=int, default=4)
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--conds", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--recs", default=None, help="reuse a saved record file instead of simulating")
    args = ap.parse_args()
    if os.environ.get("RAAG_CALIB_NOISE") or os.environ.get("RAAG_SELF_CALIB"):
        raise SystemExit("fit the anchor with the exact camera: unset RAAG_CALIB_NOISE / RAAG_SELF_CALIB")
    if args.recs:
        recs = json.load(open(args.recs))
    else:
        recs = collect(args.ne, args.steps, args.conds, args.seed)
        json.dump(recs, open(args.out.replace(".json", "_records.json"), "w"))
    def edge(r):
        h, w = r.get("img_hw", (480, 640))
        x, y = r["grip_px"]
        return min(x, y, w - x, h - y)

    n_all = len(recs)
    recs = [r for r in recs if edge(r) >= EDGE_MIN_PX]
    print(f"[anchor] {len(recs)}/{n_all} frames keep the gripper >= {EDGE_MIN_PX} px from the image border")
    rng = np.random.default_rng(1)
    idx = rng.permutation(len(recs))
    fit_set = [recs[k] for k in idx[: len(idx) // 2]]
    test_set = [recs[k] for k in idx[len(idx) // 2:]]
    c, _ = fit_anchor(fit_set)
    rt = []
    for rec in test_set:
        w = correction_px(rec, c, np.asarray(rec["E"]))
        if w is not None:
            rt.append(float(np.linalg.norm(w)))
    rt = np.array(rt)
    print(f"[anchor] {len(recs)} frames; anchor in TCP frame = {np.round(c, 4).tolist()} m; "
          f"held-out reprojection residual median {np.median(rt):.1f} px, 90th {np.percentile(rt, 90):.1f} px")
    for lo, hi in ((0.0, 0.05), (0.05, 1.0)):
        sel = np.array([np.linalg.norm(correction_px(x, c, np.asarray(x["E"])))
                        for x in test_set if lo <= x["grip_open"] < hi])
        if len(sel):
            print(f"   grip_open {lo:.2f}-{hi:.2f}: n={len(sel)} residual median {np.median(sel):.1f} px")
    json.dump({"anchor_tcp": [float(x) for x in c], "n_frames": len(recs), "edge_min_px": EDGE_MIN_PX,
               "residual_px_median": float(np.median(rt)), "residual_px_p90": float(np.percentile(rt, 90))},
              open(args.out, "w"), indent=1)
    for deg, cm in ((0, 0), (2, 2), (5, 5)):
        summarize(evaluate(test_set, c, deg, cm), f"camera off by {deg} deg + {cm} cm")


if __name__ == "__main__":
    main()
