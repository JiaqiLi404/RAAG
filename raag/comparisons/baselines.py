"""Other people's methods, reproduced inside our pipeline for comparison (RAAG_METHOD=rtcache | vinn).

Both are policy-free retrieve-and-replay: they use a VISUAL key and REPLAY recorded actions, where RAAG uses a
relational key and GUIDES the frozen policy (our own single-axis arms are :mod:`raag.comparisons.ablations`). They share one
prebuilt index over the frozen policy's success bank (``raag.comparisons.rtcache_index``: per-frame embeddings and
next actions), and each is a generator with the pipeline's contract: it yields Encode / Step for the lock-step
BatchDriver and returns (relobs0, trace, gtrace, ttrace, attempts).

``rtcache_gen`` -- RT-Cache (Kwon et al., Humanoids 2025; github.com/owenk-git/rtcache, official
  rt_cache_config.py): embedding score = OPENVLA_W * cos(OpenVLA backbone) + CLIP_W * cos(CLIP ViT-B/32), the top
  NUM_CANDIDATES neighbours at or above SCORE_THRESHOLD (else the best one) average their next N actions, which are
  replayed open-loop before the next query.
``vinn_gen`` -- VINN (Pari et al. 2021; github.com/jyopari/VINN, ``calculate_action``): the K nearest frames by
  Euclidean distance, their next actions averaged with softmax(-distance) weights, one action per query. VINN trains
  BYOL on in-domain frames; here the frames are encoded by the policy's frozen encoder (``Encode``: the OpenVLA-OFT
  backbone on ManiSkill), as for RT-Cache, and only the first action of each indexed chunk is used.
"""
from __future__ import annotations

import os

import numpy as np

from raag import paths
from raag.method.lockstep import Encode, Step

# Official RT-Cache config
OPENVLA_W = 0.6
CLIP_W = 0.4
SCORE_THRESHOLD = 0.7
NUM_CANDIDATES = 5
CLIP_MODEL = "openai/clip-vit-base-patch32"

K = 16   # VINN neighbours (VINN's real-robot setting)

_INDEX = None    # dict: emb_oft[M,2176], emb_clip[M,512], acts[M,N,7], has_clip(bool), N(int)
_CLIP = None     # (encode_fn or None); _CLIP is set to the string "off" once we decide there is no CLIP


def _load_index(tag="v1", split="train"):
    global _INDEX
    if _INDEX is None:
        path = os.path.join(paths.memory_root(), "rtcache_index", f"{tag}_{split}.npz")
        if not os.path.exists(path):
            raise FileNotFoundError(f"RT-Cache index missing: {path} — run raag.comparisons.rtcache_index first")
        d = np.load(path)
        _INDEX = {"emb_oft": d["emb_oft"].astype(np.float32), "emb_clip": d["emb_clip"].astype(np.float32),
                  "acts": d["acts"].astype(np.float32), "has_clip": bool(d["has_clip"]),
                  "N": int(d["n_consecutive"])}
        print(f"[rtcache] index {path}: {_INDEX['emb_oft'].shape[0]} frames, "
              f"N={_INDEX['N']}, clip={'on' if _INDEX['has_clip'] else 'off'}", flush=True)
    return _INDEX


def _load_clip():
    global _CLIP
    if _CLIP is None:
        try:
            import torch
            from transformers import CLIPModel, CLIPProcessor
            dev = "cuda" if torch.cuda.is_available() else "cpu"
            model = CLIPModel.from_pretrained(CLIP_MODEL).to(dev).eval()
            proc = CLIPProcessor.from_pretrained(CLIP_MODEL)

            @torch.no_grad()
            def enc(rgb):
                inp = proc(images=[rgb], return_tensors="pt").to(dev)
                v = model.get_image_features(**inp).float().cpu().numpy()[0]   # [512]
                return v / (np.linalg.norm(v) + 1e-8)
            _CLIP = enc
        except Exception as e:
            print(f"[rtcache] CLIP unavailable ({type(e).__name__}); OpenVLA-only retrieval", flush=True)
            _CLIP = "off"
    return None if _CLIP == "off" else _CLIP


def rtcache_gen(scene, obs, env_i=0, collect_frames=True):
    """RT-Cache episode generator. Yields Encode(full RGB)->OpenVLA emb and Step(action) for replay;
    returns (relobs0, trace, None, ttrace, []) with ttrace['success'] = reached task success."""
    idx = _load_index()
    clip_enc = _load_clip() if idx["has_clip"] else None
    EMB_OFT, EMB_CLIP, ACTS, N = idx["emb_oft"], idx["emb_clip"], idx["acts"], idx["N"]
    use_clip = idx["has_clip"] and clip_enc is not None

    max_steps = 80   # the official ManiSkill budget, the same the frozen policy and RAAG get
    relobs0 = scene.annotate(obs, env_i)
    frames = [scene.rgb_frame(obs, env_i)] if collect_frames else []
    steps, success = 0, False

    while steps < max_steps and not success:
        rgb = scene.rgb_frame(obs, env_i)
        oft_e = np.asarray((yield Encode(rgb)), np.float32)       # OpenVLA backbone emb [2176]
        oft_e = oft_e / (np.linalg.norm(oft_e) + 1e-8)
        score = OPENVLA_W * (EMB_OFT @ oft_e) if use_clip else (EMB_OFT @ oft_e)   # [M]
        if use_clip:
            clip_e = clip_enc(rgb)                                # [512], already L2-normed
            score = score + CLIP_W * (EMB_CLIP @ clip_e)
        # top-NUM_CANDIDATES above the score threshold; fall back to the single best if none clear it
        order = np.argsort(-score)
        sel = [j for j in order[:NUM_CANDIDATES] if score[j] >= SCORE_THRESHOLD]
        if not sel:
            sel = [int(order[0])]
        avg_chunk = ACTS[sel].mean(axis=0)                       # [N, 7] averaged action chunk
        for c in range(min(N, len(avg_chunk))):
            obs = yield Step(avg_chunk[c])
            steps += 1
            if collect_frames:
                frames.append(scene.rgb_frame(obs, env_i))
            if scene.success(env_i):
                success = True
                break
            if steps >= max_steps:
                break

    status = "success" if success else "maxsteps"
    trace = {"status": "rtcache", "metrics": [], "target": {}, "frames": frames, "obs": obs}
    ttrace = {"status": status, "success": success, "frames": frames, "metrics": [], "obs": obs}
    return relobs0, trace, None, ttrace, []


def _weights(d):
    """VINN's locally weighted regression kernel: softmax over negative distance."""
    w = np.exp(-(d - d.min()))            # shift for numerical stability; ranking is unchanged
    s = w.sum()
    return w / s if s > 0 else np.full_like(w, 1.0 / len(w))


def vinn_gen(scene, obs, env_i=0, collect_frames=True):
    """VINN episode generator: k-NN over demonstration embeddings, one weighted action per step."""
    idx = _load_index()
    EMB, ACTS = idx["emb_oft"], idx["acts"]
    k = max(1, min(K, len(EMB)))

    max_steps = 80   # the official ManiSkill budget, the same the frozen policy and RAAG get
    relobs0 = scene.annotate(obs, env_i)
    frames = [scene.rgb_frame(obs, env_i)] if collect_frames else []
    steps, success = 0, False
    metrics = []

    while steps < max_steps and not success:
        rgb = scene.rgb_frame(obs, env_i)
        e = np.asarray((yield Encode(rgb)), np.float32)
        # VINN's kernel is on the Euclidean distance (the index rows are L2-normalised)
        e = e / (np.linalg.norm(e) + 1e-8)
        d = np.linalg.norm(EMB - e[None, :], axis=1)
        nn = np.argpartition(d, k - 1)[:k]
        w = _weights(d[nn])
        action = (w[:, None] * ACTS[nn, 0]).sum(axis=0)          # next action only: closed loop

        obs = yield Step(action)
        steps += 1
        if collect_frames:
            frames.append(scene.rgb_frame(obs, env_i))
        metrics.append({"step": steps, "d_min": float(d[nn].min()), "d_mean": float(d[nn].mean())})
        success = bool(scene.success(env_i))

    # metrics and target stay empty (the record reads the localize stage's from them); the neighbour distances
    # go under vinn_steps
    status = "success" if success else "maxsteps"
    trace = {"status": status, "frames": frames, "metrics": [], "target": {}, "obs": obs,
             "vinn_steps": metrics, "mode": "vinn", "k": k}
    ttrace = {"status": status, "success": success, "frames": frames, "metrics": [], "obs": obs}
    return relobs0, trace, None, ttrace, []
