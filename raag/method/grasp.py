"""Grasp-stage retrieval and plan aggregation.

The index holds every memory's grasp-segment frames (from the localize endpoint to the close):
  emb         the masked object+gripper crop embedding (L2-normed)
  eef_pose    the gripper pose (p3 + quat4)
  rel_xy      the gripper-object horizontal offset (the object's first valid ground estimate - eef_xy)
  chunk       the frame's forward action chunk (actions[f : f+h_plan])

match score = w_emb * cosine(emb) + w_pose * pose_sim + w_height * height_sim + w_rel * rel_sim
  pose_sim   = 1/(1 + dq/s_q)          gripper orientation (2-finger 180° symmetric)
  height_sim = 1/(1 + dz/s_z)          gripper height
  rel_sim    = 1/(1 + d_relxy/s_rel)   gripper-object horizontal offset (0 without an object estimate)
over the top-k distinct trajectories; the guide adds the policy's proposals and `aggregate_plan` soft-votes the
pool into one executable chunk.
"""
from __future__ import annotations

import numpy as np

from raag.core.geometry import quat_angle_batch
from raag.method.localize import D_LO, grasp_endpoint, gripper_grasp_dist

# the net delta the vote compares: the first 2 steps' summed action over dims 0:5 (translation + 2 rotation axes)
_DELTA_DIMS = 5


def _geometric_median(X, eps=1e-6, iters=64):
    """Weiszfeld geometric median of the rows of X, started from the coordinate-wise median (points at the running
    estimate are left out of its weights)."""
    X = np.asarray(X, float)
    y = np.median(X, axis=0)
    for _ in range(iters):
        d = np.linalg.norm(X - y, axis=1)
        nz = d > eps
        if not nz.any():
            return y
        w = 1.0 / d[nz]
        y_new = (w[:, None] * X[nz]).sum(0) / w.sum()
        if np.linalg.norm(y_new - y) < eps:
            return y_new
        y = y_new
    return y


def select_vla(cands, keep, h_exec=2, delta_dims=_DELTA_DIMS):
    """The ``keep`` policy chunks closest to the geometric median of their net 2-step deltas (dims 0:delta_dims)."""
    cs = [np.asarray(c, float) for c in cands if c is not None and len(np.asarray(c))]
    if len(cs) <= keep:
        return cs
    g = np.stack([c[:h_exec, :delta_dims].sum(0) for c in cs])
    d = np.linalg.norm(g - _geometric_median(g), axis=1)
    return [cs[int(i)] for i in np.argsort(d)[:max(1, int(keep))]]


def _still_drift(d, close_f):
    """Largest distance the object's ground estimate moved from its first value before the close, in one
    successful memory: every frame's estimate, occluded ones included, by the live estimator (``MemoryBank.load``
    rebuilds it). None without two estimates."""
    og = np.asarray(d["obj_ground_xy"], float)[:max(int(close_f), 0)]
    og = og[np.all(np.isfinite(og), axis=1)]
    if len(og) < 2:
        return None
    return float(np.max(np.linalg.norm(og - og[0], axis=1)))


class GraspIndex:
    """Index over every memory trajectory's grasp-segment frames (endpoint..close): crop embedding +
    gripper pose + gripper<-object offset + forward action chunk."""

    def __init__(self, memory_bank, h_plan=8, w_emb=1.0, w_pose=0.25, w_height=0.25, w_rel=0.1,
                 endpoint_distance=D_LO, s_q=0.5, default_s_rel=0.03, delta_dims=_DELTA_DIMS):
        self.bank = memory_bank
        self.h_plan = h_plan
        self.w_emb, self.w_pose, self.w_height, self.w_rel = w_emb, w_pose, w_height, w_rel
        self.endpoint_distance = endpoint_distance
        self.delta_dims = int(delta_dims)               # net-delta dims for soft-vote consensus (from config)
        E, POSE, REL, chunks, src, frame = [], [], [], [], [], []
        drifts = []
        for si in range(len(memory_bank)):
            d = memory_bank.load(si)
            emb_path = memory_bank.paths[si][:-4] + "_emb.npy"
            try:
                emb = np.load(emb_path)                       # (T, D) per-frame crop embeddings
            except Exception:
                continue
            cf = int(d["close_f"])
            acts = np.asarray(d["actions"], np.float32)       # (T-1, 7) per-step actions
            eef = np.asarray(d["eef_pose"], float)            # (T, 7)
            drifts.append(_still_drift(d, cf))
            og_all = np.asarray(d["obj_ground_xy"], float)    # (T, 2); the object is static: first valid value
            ok = np.all(np.isfinite(og_all), axis=1)
            og_s = og_all[ok][0] if ok.any() else np.array([np.nan, np.nan])
            n = max(min(cf, len(eef)), 1)
            # the grasp segment starts at the localize endpoint: the first frame within endpoint_distance of the
            # grasp pose
            lo_f = grasp_endpoint(gripper_grasp_dist(eef, cf), n, self.endpoint_distance)
            hi = min(cf, len(emb), len(eef), len(acts))
            for f in range(lo_f, hi):
                chunk = acts[f:f + h_plan]
                if not len(chunk):
                    continue
                rel = (og_s - eef[f][:2]) if np.all(np.isfinite(og_s)) else np.array([np.nan, np.nan])
                E.append(emb[f])
                POSE.append(eef[f])
                REL.append(rel)
                chunks.append(chunk)
                src.append(si)
                frame.append(f)
        if not E:
            raise ValueError("GraspIndex: no grasp-segment frames (need *_emb.npy + actions in the bank)")
        E = np.asarray(E, np.float32)
        self.E = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-8)   # L2-norm -> cosine = dot
        self.POSE = np.asarray(POSE, float)
        self.REL = np.asarray(REL, float)
        self.chunks = chunks
        self.src = np.asarray(src, np.int32)
        self.frame = np.asarray(frame, np.int32)
        zsd = float(np.std(self.POSE[:, 2]))
        self.s_z = zsd if zsd > 1e-6 else 1.0
        self.s_q = s_q
        rok = np.all(np.isfinite(self.REL), axis=1)
        rsd = float(np.std(np.linalg.norm(self.REL[rok], axis=1))) if rok.any() else 0.0
        self.s_rel = rsd if rsd > 1e-6 else default_s_rel
        # s_ref: the bank's spread of grasp-chunk net deltas (median distance to their geometric median), the scale
        # of aggregate_plan's memory-consistency q
        nets = (np.stack([np.asarray(c, float)[:2, :self.delta_dims].sum(0) for c in chunks])
                if chunks else np.zeros((0, self.delta_dims)))
        if len(nets) >= 2:
            cmn = _geometric_median(nets)
            sref = float(np.median(np.linalg.norm(nets - cmn, axis=1)))
        else:
            sref = 0.0
        self.s_ref = sref if sref > 1e-6 else float(default_s_rel)
        # the largest pre-close wander of a still object's ground estimate over the bank (MovedWatch's noise floor)
        drifts = [v for v in drifts if v is not None]
        self.still_drift = max(drifts) if drifts else None

    def __len__(self):
        return len(self.chunks)

    def match_topk(self, emb_cur, eef_cur, obj_ground_cur=None, k=5, w_emb=None, w_pose=None,
                   w_height=None, w_rel=None, allowed=None):
        """Top-k DISTINCT-trajectory grasp chunks most similar to NOW (crop emb + gripper orientation +
        gripper height + gripper<-object horizontal offset). Returns {sample, frame, chunk, score,
        sim_emb, sim_pose, sim_height, sim_rel}.

        ``allowed`` (set of bank sample ids, default None = all) restricts the candidates to those
        trajectories for the memory-selection ablations; fewer than k may then come back."""
        w_emb = self.w_emb if w_emb is None else w_emb
        w_pose = self.w_pose if w_pose is None else w_pose
        w_height = self.w_height if w_height is None else w_height
        w_rel = self.w_rel if w_rel is None else w_rel
        e = np.asarray(emb_cur, float)
        e = e / (np.linalg.norm(e) + 1e-8)
        sim_emb = self.E @ e                                  # cosine in [-1, 1]
        eef_cur = np.asarray(eef_cur, float)
        dq = quat_angle_batch(self.POSE[:, 3:7], eef_cur[3:7], gripper_sym=True)
        sim_pose = 1.0 / (1.0 + dq / self.s_q)                # gripper ORIENTATION (quat, 2-finger 180° sym)
        dz = np.abs(self.POSE[:, 2] - eef_cur[2])
        sim_height = 1.0 / (1.0 + dz / self.s_z)              # gripper HEIGHT (descent progress)
        sim_rel = np.zeros(len(self.E))
        og = None if obj_ground_cur is None else np.asarray(obj_ground_cur, float)
        if w_rel > 0 and og is not None and np.all(np.isfinite(og)):
            rel_cur = og - eef_cur[:2]
            drel = np.linalg.norm(self.REL - rel_cur, axis=1)   # nan rows (og missing in memory) -> nan
            sr = 1.0 / (1.0 + drel / self.s_rel)
            sim_rel = np.where(np.isfinite(sr), sr, 0.0)
        score = w_emb * sim_emb + w_pose * sim_pose + w_height * sim_height + w_rel * sim_rel
        if allowed is not None:
            score = np.where(np.isin(np.asarray(self.src, int), np.asarray(sorted(allowed), int)),
                             score, -np.inf)
        out, seen = [], set()
        for i in np.argsort(-score):
            if allowed is not None and not np.isfinite(score[i]):
                break                                         # only disallowed trajectories remain
            si = int(self.src[i])
            if si in seen:                                    # one frame per trajectory
                continue
            seen.add(si)
            out.append({"sample": si, "frame": int(self.frame[i]), "chunk": self.chunks[i],
                        "score": float(score[i]), "sim_emb": float(sim_emb[i]),
                        "sim_pose": float(sim_pose[i]), "sim_height": float(sim_height[i]),
                        "sim_rel": float(sim_rel[i])})
            if len(out) >= k:
                break
        return out


def _grip_col(chunk, close: bool):
    """Set the gripper CHANNEL of a whole [L,7] chunk under the ACTIVE robot's sign convention."""
    from raag.core.embodiment import profile
    r = profile()
    chunk[:, r.grip_idx] = (-r.grip_open_cmd) if close else r.grip_open_cmd
    return chunk


def aggregate_plan(plans, is_close_cmd, scores=None, vla_idx=None, s_ref=None, h_exec=2, keep=2,
                   delta_dims=_DELTA_DIMS, consensus_tau_scale=1.0):
    """SOFT-VOTE the plan chunks (memory + VLA) into ONE executable chunk of <= h_exec steps.

      1. take the first h_exec steps of each plan.
      2. VOTE: a plan votes to close if it commands a close (``is_close_cmd``) within those steps; every plan
         stays in the pool.
      3. WEIGHT each plan  w_i = base_i * consensus_i :
         - consensus_i = exp(-||g_i - geomedian(g)||^2 / 2σ^2) over the net 2-step delta g_i (dims 0:5),
           σ = the median distance to the geometric median (times consensus_tau_scale).
         - base_i = the memory's match score. A VLA plan's base rises as the memory chunks disagree (internal
           consistency q = exp(-(s_mem/s_ref)^2)) and is floored at the median memory base.
      4. average the pos/orient dims of the top-`keep` plans by w (weights renormalized); the gripper follows
         the highest-weight plan's vote.

    scores: per-plan match score aligned to `plans` (VLA entries, at the indices ``vla_idx``, are ignored);
    s_ref: bank-wide net-delta spread (GraspIndex.s_ref).
    Returns (avg_chunk [L,7] or None, close_now: bool, dbg: dict, kept_idx: list[int])."""
    idx = [j for j, p in enumerate(plans) if p is not None and len(np.asarray(p))]
    cand = [(j, np.asarray(plans[j], float)[:h_exec]) for j in idx]
    cand = [(j, c) for j, c in cand if len(c)]
    if not cand:
        return None, False, {"n": 0}, []
    votes = {j: bool(any(is_close_cmd(a) for a in np.asarray(plans[j], float)[:h_exec])) for j, _ in cand}
    if len(cand) == 1:                                            # only one plan -> replay it
        j0, c0 = cand[0]
        out = c0.astype(np.float32).copy()
        _grip_col(out, close=votes[j0])
        return out, bool(votes[j0]), {"n": 1, "kept_idx": [j0], "W": [1.0]}, [j0]
    pool = cand
    pj = [j for j, _ in pool]
    g = np.stack([c[:, :delta_dims].sum(0) for _, c in pool])     # net 2-step delta per plan (P, delta_dims)
    center = _geometric_median(g)
    d = np.linalg.norm(g - center, axis=1)
    sigma = max(float(np.median(d)) * float(consensus_tau_scale), 1e-6)
    consensus = np.exp(-(d / sigma) ** 2 / 2.0)
    vla_set = {int(v) for v in (vla_idx or ())}
    is_vla = np.array([j in vla_set for j in pj])
    base = np.ones(len(pool))
    q = s_mem = None
    if scores is not None:
        for t, j in enumerate(pj):
            if not is_vla[t] and j < len(scores):
                base[t] = float(scores[j])
        mem_base = base[~is_vla]
        if is_vla.any() and len(mem_base):                        # VLA base: rise when memory disagrees
            gm = g[~is_vla]
            s_mem = float(np.median(np.linalg.norm(gm - _geometric_median(gm), axis=1))) if len(gm) >= 2 else 0.0
            sref = float(s_ref) if (s_ref and s_ref > 1e-9) else sigma
            q = float(np.exp(-(s_mem / sref) ** 2))               # memory internal consistency: tight -> 1
            lo, hi = float(mem_base.min()), float(mem_base.max())
            base[is_vla] = max(lo + (hi - lo) * (1.0 - q), float(np.median(mem_base)))
    w = base * consensus
    order = list(np.argsort(-w)[:max(1, min(keep, len(pool)))])   # top-keep by weight
    kept_idx = [pj[t] for t in order]
    W = w[order]
    W = W / (W.sum() + 1e-12)                                     # renormalize to sum 1
    Lk = min(len(pool[t][1]) for t in order)
    avg = np.zeros((Lk, 7), np.float32)
    for wt, t in zip(W, order):
        avg[:Lk, :6] += float(wt) * pool[t][1][:Lk, :6]          # weighted-average pos/orient dims only
    top_close = votes[pj[order[0]]]                              # gripper = highest-weight kept plan's vote
    _grip_col(avg, close=top_close)
    dbg = {"n": len(cand), "pool": len(pool), "kept_idx": kept_idx, "W": [float(x) for x in W],
           "consensus": [float(consensus[t]) for t in order], "base": [float(base[t]) for t in order],
           "q": q, "s_mem": s_mem, "sigma": sigma, "top_close": bool(top_close)}
    return avg, bool(top_close), dbg, kept_idx
