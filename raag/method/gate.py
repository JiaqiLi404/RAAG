"""Confidence gate (CG) for the linear-blend fusion: blend weight = c_risk * c_ret.

Opt-in with RAAG_CG=joint|ret|risk (unset: the fusion keeps its own weight, nothing here runs).
  c_risk   d / (d + tau_emb), d = mean distance from the policy's current embedding (last decoder layer,
           mean over the sequence) to its K=2 nearest successful-memory embeddings.
  c_ret    tau_ret / (D + tau_ret), D = the retrieval distance of the matched memory.
Both tau are the 95th percentile of leave-one-trajectory-out distances on the memory itself
(anchors: `calibrate_tau_emb`; retrieval: `LocalizeIndex.calibrate_tau`), fixed before evaluation.
RAAG_CG_ANCHORS points to an .npz with `anchors` [N, D] and `traj` [N] (successful embeddings).
"""
from __future__ import annotations

import os

import numpy as np

_RISK = {}


def cg_mode():
    m = os.environ.get("RAAG_CG", "").strip().lower()
    return m if m in ("joint", "ret", "risk") else ""


def knn_distance(z, anchors, k=2, exclude=None):
    """Mean distance to the k nearest anchors (optionally excluding some rows)."""
    a = np.asarray(anchors, np.float32)
    d = np.linalg.norm(a - np.asarray(z, np.float32)[None], axis=1)
    if exclude is not None:
        d = d[~np.asarray(exclude, bool)]
    return float(np.partition(d, int(k) - 1)[:int(k)].mean())


def calibrate_tau_emb(anchors, traj, k=2, q=95.0):
    """tau_emb: q-th percentile of leave-one-trajectory-out kNN distances among the anchors."""
    a, t = np.asarray(anchors, np.float32), np.asarray(traj)
    return float(np.percentile([knn_distance(a[i], a, k, exclude=t == t[i]) for i in range(len(a))], q))


class PolicyRisk:
    """c_risk = d / (d + tau_emb)."""

    def __init__(self, path, k=2):
        d = np.load(path, allow_pickle=False)
        self.anchors = np.asarray(d["anchors"], np.float32)
        self.k = int(k)
        self.tau = calibrate_tau_emb(self.anchors, d["traj"], self.k)
        print(f"[cg] anchors {path}: {len(self.anchors)} x {self.anchors.shape[1]}, K={self.k}, "
              f"tau_emb={self.tau:.3f} (leave-one-trajectory-out 95th pct)", flush=True)

    def __call__(self, z):
        d = knn_distance(z, self.anchors, self.k)
        return d / (d + self.tau) if d + self.tau > 0 else 0.0, d


def policy_risk():
    path = os.environ.get("RAAG_CG_ANCHORS", "")
    if not path:
        raise RuntimeError("RAAG_CG needs RAAG_CG_ANCHORS (successful-memory policy embeddings)")
    if path not in _RISK:
        _RISK[path] = PolicyRisk(path)
    return _RISK[path]


def retrieval_confidence(dist, tau):
    """c_ret = tau / (D + tau); an unusable retrieval has zero confidence."""
    dist = float(dist)
    if not np.isfinite(dist) or dist < 0:
        return 0.0
    return tau / (dist + tau) if dist + tau > 0 else 1.0


def find_decoder_layers(model):
    """(name, ModuleList) of the policy's language-model decoder layers: the longest ModuleList of at least
    16 modules."""
    import torch.nn as nn
    cands = [(n, m) for n, m in model.named_modules() if isinstance(m, nn.ModuleList) and len(m) >= 16]
    if not cands:
        raise RuntimeError("no LLM decoder-layer ModuleList found to hook")
    return max(cands, key=lambda x: len(x[1]))


class LastEmbHook:
    """Capture the last decoder layer's hidden state on every forward; pooled() -> [rows, D], the mean over the
    sequence."""

    def __init__(self, model):
        self._h = None
        name, layers = find_decoder_layers(model)
        layers[-1].register_forward_hook(self._hook)
        print(f"[cg] hooked {name}[-1] = {type(layers[-1]).__name__} ({len(layers)} layers)", flush=True)

    def _hook(self, _m, _i, out):
        h = out[0] if isinstance(out, (tuple, list)) else out
        self._h = h.detach()

    def pooled(self):
        return None if self._h is None else self._h.float().mean(1).cpu().numpy()


def install_hook(policy):
    """Capture the last decoder layer's hidden state of every policy forward (pooled by the batch driver)."""
    if getattr(policy, "_emb_hook", None) is None:
        policy._emb_hook = LastEmbHook(policy.model)
        policy._emb_env = {}
    return policy._emb_hook
