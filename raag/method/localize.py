"""Retrieval for localize (and, with the receptacle as reference, for transport): the memory frame closest to the
current observation, and the endpoint relation of its trajectory.

The fused retrieval distance D over the reference segment's frames (localize: the approach before the close;
transport: the carry from the close to the release):

  d_xyz  = R_gripper^T (reference_ground_xyz - eef_xyz)   the reference point in the gripper frame
  IoU    = object footprint overlap (phi16 + bbox): size and shape
  elong  = object elongation mismatch
  orient = gripper-vs-object table-plane angle, weighted by elongation (round objects -> 0)
  height = gripper world height

Each term is scaled by the bank's spread and weighted (``weights``). The best frame's trajectory is the match; its
endpoint is the first frame within ``endpoint_distance`` of the grasp pose (localize) or of the receptacle
(transport).
"""
from __future__ import annotations

import os

import numpy as np

from raag.core.geometry import dxy_world, dxyz_of, rel_orient, table_z_of

DEFAULT_WEIGHTS = {"dxyz": 1.0, "iou": 0.4, "height": 0.0, "orient": 0.0, "elong": 0.0}



def _resize_nn(a, fh, fw):
    h, w = a.shape
    ri = np.linspace(0, h - 1, fh).round().astype(int)
    ci = np.linspace(0, w - 1, fw).round().astype(int)
    return a[ri][:, ci]


def _footprint(phi16, bbox_wh, ref, N=32):
    """Render the object footprint into an N x N window at its size relative to `ref` (size+shape)."""
    out = np.zeros((N, N), bool)
    w, h = float(bbox_wh[0]), float(bbox_wh[1])
    if not (np.isfinite(w) and np.isfinite(h)) or ref <= 1e-9:
        return out
    fw = int(max(1, min(N, round(N * w / ref))))
    fh = int(max(1, min(N, round(N * h / ref))))
    small = _resize_nn(np.asarray(phi16) > 0, fh, fw)
    y0, x0 = (N - fh) // 2, (N - fw) // 2
    out[y0:y0 + fh, x0:x0 + fw] = small
    return out



D_LO = 0.05    # default endpoint distance (m), and soft_phase's distance of full alignment (alpha = 1)


def gripper_grasp_dist(eef, close_f):
    """Per-frame 3-D distance from the gripper to its grasp pose (its position at ``close_f``): the metric of the
    localize endpoint / grasp start."""
    eef = np.asarray(eef, float)
    if eef.size == 0:
        return np.zeros(0)
    cf = int(np.clip(int(close_f), 0, len(eef) - 1))
    return np.linalg.norm(eef[:, :3] - eef[cf, :3], axis=1)


def grasp_endpoint(metric, n, thresh=D_LO):
    """The first frame (index < n) whose metric is below ``thresh``, else the metric's argmin; negative values
    (unknown) are skipped. Used for the localize endpoint, the grasp index's first frame and the transport
    endpoint."""
    seg = np.asarray(metric, float)[:max(int(n), 1)].copy()
    seg[seg < 0] = np.inf
    if not np.any(np.isfinite(seg)):
        return 0
    below = np.where(seg < thresh)[0]
    return int(below[0]) if len(below) else int(np.argmin(seg))


class LocalizeIndex:
    """Index over the memory bank's reference-segment frames (``reference`` "obj": the approach; "tgt": the carry).
    ``accept_tau`` / ``margin`` only set the ``accept`` flag a match reports."""

    def __init__(self, memory_bank, reference="obj", weights=None, N=32, endpoint_distance=D_LO,
                 accept_tau=None, margin=1.15, s_q=0.5, s_iou=0.3):
        self.bank = memory_bank
        self.reference = reference     # "obj": localize, approach pre-close | "tgt": transport, carry close..release
        # retrieval key (RAAG_LOCALIZE_KEY, localize only): "relational" (the fused distance) or "emb" (the
        # policy's crop-embedding cosine)
        self.key = (os.environ.get("RAAG_LOCALIZE_KEY") or "relational") if reference == "obj" else "relational"
        if self.key not in ("relational", "emb"):
            raise ValueError(f"RAAG_LOCALIZE_KEY={self.key!r}: relational | emb")
        self.weights = dict(DEFAULT_WEIGHTS, **(weights or {}))
        self.N = N
        self.endpoint_distance = endpoint_distance
        self.accept_tau = accept_tau
        self.margin = margin
        raw, ref, embs = [], 1e-6, []
        for si in range(len(memory_bank)):
            d = memory_bank.load(si)
            emb_si = None
            if self.key == "emb":
                ep = self.bank.paths[si][:-4] + "_emb.npy"
                emb_si = np.load(ep) if os.path.exists(ep) else None
            ground, phi, bbox, vis, lo, hi = self._traj_ref(d)
            eef = np.asarray(d["eef_pose"], float)
            ground_z = table_z_of(d)
            # per-frame object table-plane orientation (localize only; transport takes elong 0)
            ot = np.asarray(d["obj_table_theta"], float).reshape(-1) if "obj_table_theta" in d \
                else np.full(len(eef), np.nan)
            el = np.asarray(d["obj_elong"], float).reshape(-1) if "obj_elong" in d else np.zeros(len(eef))
            foot_phi, foot_bbox = None, None
            if self.reference == "tgt":   # transport: the footprint is the carried object's, from its first clean view
                ophi = d["obj_phi"]
                obbox = np.asarray(d["obj_bbox"], float)
                ovis = np.asarray(d["obj_vis"])
                f0 = next((i for i in range(len(ovis)) if ovis[i] and np.all(np.isfinite(obbox[i]))), 0)
                foot_phi, foot_bbox = ophi[f0], obbox[f0]
            for fi in range(lo, min(hi, len(eef))):       # reference's segment frames
                if not vis[fi] or not np.all(np.isfinite(ground[fi])):
                    continue
                pf, bf = (foot_phi, foot_bbox) if self.reference == "tgt" else (phi[fi], bbox[fi])
                oth, oel = (np.nan, 0.0) if self.reference == "tgt" else (float(ot[fi]), float(el[fi]))
                raw.append((si, fi, dxyz_of(eef[fi], ground[fi], ground_z), eef[fi, 3:7].astype(float),
                            pf, bf, float(eef[fi, 2]), oth, oel))
                if self.key == "emb":
                    # the embedding dim is the bank's own (a sample without embeddings gets a zero row)
                    dim = emb_si.shape[1] if emb_si is not None else (embs[0].shape[0] if embs else 0)
                    embs.append(emb_si[fi] if (emb_si is not None and fi < len(emb_si))
                                else np.zeros(dim, np.float32))
                if np.all(np.isfinite(bf)):
                    ref = max(ref, float(np.max(bf)))
        self.ref = ref
        self.frame_ref = [(si, fi) for (si, fi, *_r) in raw]
        if self.key == "emb" and embs:
            E = np.asarray(embs, np.float32)
            self.emb = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)
        else:
            self.emb = None
        self.d_xyz = np.asarray([r[2] for r in raw], float).reshape(-1, 3)
        self.q = np.asarray([r[3] for r in raw], float).reshape(-1, 4)
        self.z = np.asarray([r[6] for r in raw], float).reshape(-1) if raw else np.zeros(0)   # absolute eef world-z
        self.obj_theta = np.asarray([r[7] for r in raw], float).reshape(-1) if raw else np.zeros(0)
        self.elong = np.asarray([r[8] for r in raw], float).reshape(-1) if raw else np.zeros(0)
        # per-frame gripper-vs-object relative table angle (NaN where the object orientation is absent)
        self.rel_theta = np.asarray([rel_orient(q, th) for q, th in zip(self.q, self.obj_theta)], float) \
            if raw else np.zeros(0)
        self.foot = np.asarray([_footprint(r[4], r[5], ref, N) for r in raw], bool) if raw \
            else np.zeros((0, N, N), bool)
        s = np.std(self.d_xyz, axis=0) if raw else np.ones(3)
        self.s_dxyz = np.where(s > 1e-6, s, 1.0)   # per-axis spread of d_xyz
        self.s_q, self.s_iou = s_q, s_iou
        zmad = float(np.median(np.abs(self.z - np.median(self.z)))) if len(self.z) else 0.0
        self.s_z = zmad if zmad > 1e-6 else 1.0    # gripper-height scale (MAD)
        self.s_orient = float(np.pi / 2.0)         # orientation-angle scale (max axis difference) -> term in [0,1]

    def _traj_ref(self, d):
        """(ground_xy[T], phi[T], bbox[T], vis[T], lo, hi): the reference's per-frame fields and the segment
        [lo, hi) to index (obj: the approach [0, close_f); tgt: the carry [close_f, release_f))."""
        cf = int(d["close_f"])
        rf = int(d["release_f"]) if "release_f" in d else cf
        n = len(np.asarray(d["eef_pose"], float))
        if self.reference == "tgt":
            tvis = np.asarray(d["tgt_vis"])
            g = np.asarray(d["tgt_ground_xy"], float)
            return g, d["tgt_phi"], d["tgt_bbox"], tvis, cf, min(rf, n)
        return (np.asarray(d["obj_ground_xy"], float), d["obj_phi"], d["obj_bbox"],
                np.asarray(d["obj_vis"]), 0, min(cf, n))

    def _ref_obs(self, relobs):
        """(ground_xy, phi, bbox) of the current observation: the reference's ground and the object's footprint
        (for transport the caller passes the first frame's object footprint)."""
        if self.reference == "tgt":
            return getattr(relobs, "tgt_ground_xy", None), relobs.obj_phi, relobs.obj_bbox
        return getattr(relobs, "obj_ground_xy", None), relobs.obj_phi, relobs.obj_bbox

    def __len__(self):
        return len(self.frame_ref)

    def _scores(self, relobs, exclude_sample=None, allowed=None):
        """Per-frame fused distance D + breakdown + iou. ``allowed`` (bank sample ids; None: all) restricts the
        trajectories (the memory-selection ablations and the own-configuration exclusion): any other trajectory's
        frames score +inf."""
        D, comp, iou = self._scores_all(relobs, exclude_sample)
        if allowed is not None:
            if getattr(self, "_frame_sample", None) is None or len(self._frame_sample) != len(self.frame_ref):
                self._frame_sample = np.asarray([sj for (sj, _f) in self.frame_ref], int)
            keep = np.isin(self._frame_sample, np.asarray(sorted(allowed), int))
            D = np.where(keep, np.asarray(D, float), np.inf)
        return D, comp, iou

    def _scores_all(self, relobs, exclude_sample=None):
        """Per-frame fused distance D + per-component breakdown + iou (shared by match / match_topk)."""
        if self.key == "emb" and self.emb is not None and getattr(relobs, "crop_emb", None) is not None:
            qe = np.asarray(relobs.crop_emb, np.float32)
            qe = qe / (np.linalg.norm(qe) + 1e-9)
            D = 1.0 - self.emb @ qe          # appearance (crop-embedding) cosine distance, localize only
            if exclude_sample is not None:
                D = np.array([np.inf if sj == exclude_sample else float(dv)
                              for (sj, _f), dv in zip(self.frame_ref, D)])
            return D, {"emb": np.asarray(D, float)}, np.zeros(len(D))
        ground, phi, bbox = self._ref_obs(relobs)
        dxyz_c = dxyz_of(relobs.eef_pose, ground if ground is not None else [np.nan, np.nan], table_z_of(relobs))
        q_c = np.asarray(relobs.eef_pose, float)[3:7]
        foot_c = _footprint(phi, bbox, self.ref, self.N)
        dd = np.linalg.norm((self.d_xyz - dxyz_c) / self.s_dxyz, axis=1)
        dz = np.abs(self.z - float(np.asarray(relobs.eef_pose, float)[2])) / self.s_z   # absolute gripper height
        inter = np.logical_and(self.foot, foot_c).sum(axis=(1, 2)).astype(float)
        union = np.logical_or(self.foot, foot_c).sum(axis=(1, 2)).astype(float)
        iou = np.where(union > 0, inter / np.maximum(union, 1.0), 0.0)
        cur_el = float(getattr(relobs, "obj_elong", 0.0) or 0.0)
        d_elong = np.abs(self.elong - cur_el)
        # orientation: gripper-vs-object relative table angle, weighted by min(elong) (round object -> 0)
        cur_rel = rel_orient(q_c, getattr(relobs, "obj_table_theta", None))
        if np.isfinite(cur_rel) and self.weights.get("orient", 0.0) > 0:
            dth = np.abs((cur_rel - self.rel_theta + np.pi / 2.0) % np.pi - np.pi / 2.0)
            dth = np.where(np.isfinite(self.rel_theta), dth, 0.0)
            d_orient = np.minimum(cur_el, self.elong) * dth / self.s_orient
        else:
            d_orient = np.zeros(len(self.rel_theta))
        w = self.weights
        comp = {"dxyz": w["dxyz"] * dd, "iou": w["iou"] * (1.0 - iou) / self.s_iou,
                "height": w.get("height", 0.0) * dz, "orient": w.get("orient", 0.0) * d_orient,
                "elong": w.get("elong", 0.0) * d_elong}
        tot = comp["dxyz"] + comp["iou"] + comp["height"] + comp["orient"] + comp["elong"]
        D = np.where(np.isfinite(tot), tot, np.inf)
        if exclude_sample is not None:   # leave one trajectory out
            D = np.array([np.inf if sj == exclude_sample else dv for (sj, _f), dv in zip(self.frame_ref, D)])
        return D, comp, iou

    def row_scores(self, i):
        """The fused distance (as `_scores_all`) from indexed frame i, as the query, to every indexed frame (for
        calibrate_tau)."""
        w = self.weights
        dd = np.linalg.norm((self.d_xyz - self.d_xyz[i]) / self.s_dxyz, axis=1)
        dz = np.abs(self.z - self.z[i]) / self.s_z
        inter = np.logical_and(self.foot, self.foot[i]).sum(axis=(1, 2)).astype(float)
        union = np.logical_or(self.foot, self.foot[i]).sum(axis=(1, 2)).astype(float)
        iou = np.where(union > 0, inter / np.maximum(union, 1.0), 0.0)
        d_elong = np.abs(self.elong - self.elong[i])
        if np.isfinite(self.rel_theta[i]) and w.get("orient", 0.0) > 0:
            dth = np.abs((self.rel_theta[i] - self.rel_theta + np.pi / 2.0) % np.pi - np.pi / 2.0)
            dth = np.where(np.isfinite(self.rel_theta), dth, 0.0)
            d_orient = np.minimum(self.elong[i], self.elong) * dth / self.s_orient
        else:
            d_orient = np.zeros(len(self.rel_theta))
        return (w["dxyz"] * dd + w["iou"] * (1.0 - iou) / self.s_iou + w.get("height", 0.0) * dz
                + w.get("orient", 0.0) * d_orient + w.get("elong", 0.0) * d_elong)

    def calibrate_tau(self, q=95.0, n_query=2000, seed=0):
        """tau_ret (the retrieval-confidence scale of RAAG_CG): q-th percentile of leave-one-trajectory-out
        retrieval distances among the memory's own frames (each sampled frame scored against every frame of
        the OTHER trajectories). Cached."""
        cached = getattr(self, "tau_ret", None)
        if cached is not None:
            return cached
        n = len(self)
        traj = np.asarray([sj for sj, _f in self.frame_ref])
        rng = np.random.default_rng(seed)
        out = []
        for i in rng.choice(n, size=min(int(n_query), n), replace=False):
            D = self.row_scores(int(i))
            D = np.where(np.isfinite(D) & (traj != traj[i]), D, np.inf)
            if np.isfinite(D.min()):
                out.append(float(D.min()))
        self.tau_ret = float(np.percentile(out, q))
        print(f"[cg] tau_ret={self.tau_ret:.3f} (reference={self.reference}, {len(out)} leave-one-trajectory-out "
              f"queries of {n} frames, {q:.0f}th pct)", flush=True)
        return self.tau_ret

    def match(self, relobs, accept_tau=None, margin=1.15, exclude_sample=None, allowed=None):
        """{sample, frame, dist, margin, accept}: the best frame's trajectory and timestep, its distance, the ratio
        of the best other trajectory's distance to it, and whether that ratio reaches ``margin`` (and the distance
        is below ``accept_tau``)."""
        if len(self) == 0:
            return {"sample": -1, "frame": -1, "dist": float("inf"), "margin": 0.0, "accept": False}
        D, _, _ = self._scores(relobs, exclude_sample, allowed=allowed)
        order = np.argsort(D)
        best = int(order[0])
        if allowed is not None and not np.isfinite(D[best]):
            # every frame of the allowed trajectories is unusable: report no match rather than let
            # argsort over +inf hand back a trajectory outside the allowed set
            return {"sample": -1, "frame": -1, "dist": float("inf"), "margin": 0.0, "accept": False}
        sj, fi = self.frame_ref[best]
        second = next((int(i) for i in order[1:] if self.frame_ref[i][0] != sj), None)
        conf = float(D[second] / max(D[best], 1e-6)) if second is not None else float("inf")
        accept = (accept_tau is None or D[best] < accept_tau) and conf >= margin
        return {"sample": sj, "frame": fi, "dist": float(D[best]), "margin": conf, "accept": bool(accept)}

    def match_topk(self, relobs, k=5, exclude_sample=None, allowed=None):
        """Top-k DISTINCT trajectories (each: best frame + per-component score breakdown) for viz/inspection."""
        D, comp, iou = self._scores(relobs, exclude_sample, allowed=allowed)
        out, seen = [], set()
        for ki in np.argsort(D):
            sj, fi = self.frame_ref[int(ki)]
            if sj in seen:
                continue
            seen.add(sj)
            out.append({"sample": int(sj), "frame": int(fi), "D": float(D[ki]), "iou": float(iou[int(ki)]),
                        "comp": {c: float(comp[c][int(ki)]) for c in comp}})
            if len(out) >= k:
                break
        return out

    def retrieve_target(self, relobs, **kw):
        """Match the best trajectory and return its endpoint relation (d_xyz*, q*): the first frame of the reference
        segment within ``endpoint_distance`` of the grasp pose (localize, 3-D) or of the receptacle (transport,
        horizontal), else the closest. None if nothing matches."""
        kw.setdefault("accept_tau", self.accept_tau)
        kw.setdefault("margin", self.margin)
        m = self.match(relobs, **kw)
        if m["sample"] < 0:
            return None
        return self._target_from_match(m)

    def endpoint_of(self, sample):
        """The endpoint ``retrieve_target`` would return had trajectory ``sample`` been the match (``dist`` 0,
        ``matched_frame`` -1)."""
        return self._target_from_match({"sample": int(sample), "frame": -1, "dist": 0.0,
                                        "margin": float("inf"), "accept": True})

    def _target_from_match(self, m):
        """Endpoint relation of the matched trajectory (the body of ``retrieve_target`` after matching)."""
        d = self.bank.load(m["sample"])
        ground, _phi, _bbox, vis, lo, hi = self._traj_ref(d)
        ground_z = table_z_of(d)
        eef_all = np.asarray(d["eef_pose"], float)
        hi = min(hi, len(eef_all), len(ground))
        if self.reference == "obj":          # localize: 3-D distance to the grasp pose
            cf = int(d["close_f"])
            seg = np.asarray(gripper_grasp_dist(eef_all, cf)[lo:hi], float)
        else:                                # transport: horizontal distance to the receptacle (unseen: -1)
            seg = np.full(max(hi - lo, 0), -1.0)
            for j, fi in enumerate(range(lo, hi)):
                if vis[fi] and np.all(np.isfinite(ground[fi])):
                    seg[j] = dxy_world(ground[fi], eef_all[fi])
        if len(seg) and np.any(seg >= 0):
            k = lo + grasp_endpoint(seg, len(seg), self.endpoint_distance)
        else:
            k = max(lo, min(hi - 1, len(eef_all) - 1))
        ok = lo <= k < hi and bool(vis[k]) and np.all(np.isfinite(ground[k]))
        ep_dxy = dxy_world(ground[k], eef_all[k]) if ok else float("inf")
        # the endpoint object's orientation (localize only): the guide yaws q* by its change to the current object
        oth = float(np.asarray(d["obj_table_theta"], float).reshape(-1)[k]) \
            if ("obj_table_theta" in d and self.reference == "obj") else float("nan")
        oel = float(np.asarray(d["obj_elong"], float).reshape(-1)[k]) \
            if ("obj_elong" in d and self.reference == "obj") else 0.0
        return {
            "d_xyz": dxyz_of(eef_all[k], ground[k], ground_z),
            "q": eef_all[k, 3:7].astype(float),
            "obj_theta": oth, "obj_elong": oel, "rel_theta": float(rel_orient(eef_all[k, 3:7], oth)),
            "sample": int(m["sample"]), "endpoint_frame": int(k), "matched_frame": int(m["frame"]),
            "endpoint_dxy": ep_dxy, "grasp_aligned": bool(ep_dxy < self.endpoint_distance),
            "conf": float(m["margin"]), "dist": float(m["dist"]), "accept": bool(m["accept"]),
        }
