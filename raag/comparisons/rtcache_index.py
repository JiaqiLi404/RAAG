"""Build the RT-Cache retrieval index over the relational-memory bank (faithful to the official code).

RT-Cache (Kwon et al., Humanoids 2025; github.com/owenk-git/rtcache) retrieves by a LATE-FUSION of two
frozen image embeddings and replays a short averaged action chunk. We reproduce its exact configuration
in our pipeline, reusing the policy's OWN success bank as the cache:

  official rt_cache_config.py hyperparameters
    embedding   = 0.6 * OpenVLA-vision-backbone (DINOv2+SigLIP, 2176-d) + 0.4 * CLIP (ViT-B/32, 512-d)
    distance    = cosine (both embeddings L2-normalized; fused score = weighted sum of cosines)
    consecutive_steps (N) = 2     # replay 2 steps per retrieval, then re-embed and re-query
    num_candidates (k)    = 5     # average the action chunks of the top-5 valid neighbours
    score_threshold       = 0.7   # drop neighbours below 0.7 fused cosine

This script precomputes, per memory frame: the OpenVLA-backbone embedding (via OFT's encode_crops on the
FULL frame), the CLIP embedding, and the frame's next-N action steps, so the RT-Cache baseline only
does a fused cosine k-NN + average + replay at inference (no per-step model load).

Run with the memory bank, OFT, and CLIP weights available:
  python -m raag.comparisons.rtcache_index --tag v1 --split train
Output: outputs/memory/maniskill_25main/rtcache_index/<tag>_<split>.npz with emb_oft[M,2176], emb_clip[M,512], acts[M,N,7].
"""
from __future__ import annotations

import argparse
import os

import imageio.v2 as imageio
import numpy as np

import raag.envs.maniskill.grid as L
from raag.memory.bank import MemoryBank
from raag.policies.oft import OFTPolicy

# Official RT-Cache config (rt_cache_config.py)
N_CONSECUTIVE = 2            # consecutive_steps: action steps replayed per retrieval
CLIP_MODEL = "openai/clip-vit-base-patch32"   # 512-d image embedding


def _load_clip():
    """Frozen CLIP ViT-B/32 image encoder -> 512-d. Returns (encode_fn(frames[B,H,W,3])->[B,512]) or None."""
    try:
        import torch
        from transformers import CLIPModel, CLIPProcessor
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        model = CLIPModel.from_pretrained(CLIP_MODEL).to(dev).eval()
        proc = CLIPProcessor.from_pretrained(CLIP_MODEL)

        @torch.no_grad()
        def encode(frames):
            inp = proc(images=list(frames), return_tensors="pt").to(dev)
            return model.get_image_features(**inp).float().cpu().numpy()   # [B, 512]

        print(f"[rtcache-index] CLIP {CLIP_MODEL} loaded on {dev}", flush=True)
        return encode
    except Exception as e:
        print(f"[rtcache-index] WARNING: CLIP unavailable ({type(e).__name__}: {e}); "
              f"index will store zeros for emb_clip and RT-Cache falls back to OpenVLA-only.", flush=True)
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--split", default="train")
    ap.add_argument("--policy", default="oft-base", help="any OFT merge; vision backbone is shared/frozen")
    ap.add_argument("--batch", type=int, default=64)
    args = ap.parse_args()

    bank = MemoryBank(tag=args.tag, split=args.split)
    print(f"[rtcache-index] {bank.summary()}", flush=True)
    if len(bank) == 0:
        print("[rtcache-index] empty bank", flush=True)
        return 1

    policy = OFTPolicy(init=args.policy, temperature=0.6, do_sample=True, top_k=0)
    policy.load()
    clip_encode = _load_clip()

    oft_chunks, clip_chunks, act_rows = [], [], []
    n_frames = 0
    for si in range(len(bank)):
        mp4 = bank.paths[si][:-4] + "_raw.mp4"
        if not os.path.exists(mp4):
            print(f"[rtcache-index] skip {si}: no {os.path.basename(mp4)}", flush=True)
            continue
        acts = np.asarray(bank.load(si)["actions"], np.float32)
        n_act = len(acts)
        if n_act < N_CONSECUTIVE:
            continue
        try:
            frames = imageio.mimread(mp4, memtest=False)
        except Exception as e:
            print(f"[rtcache-index] skip {si}: mp4 read failed ({type(e).__name__})", flush=True)
            continue
        # only frames with N following actions are indexable
        T = min(len(frames), n_act - N_CONSECUTIVE + 1)
        if T <= 0:
            continue
        fr = np.stack([np.asarray(frames[t])[..., :3].astype(np.uint8) for t in range(T)], 0)
        for b in range(0, T, args.batch):
            sl = fr[b:b + args.batch]
            oft_chunks.append(np.asarray(policy.encode_crops(sl), np.float32))         # [b, 2176]
            clip_chunks.append(clip_encode(sl) if clip_encode is not None
                               else np.zeros((len(sl), 512), np.float32))               # [b, 512]
            for t in range(b, b + len(sl)):
                act_rows.append(acts[t:t + N_CONSECUTIVE])                              # [N, 7]
        n_frames += T
        if (si + 1) % 50 == 0:
            print(f"[rtcache-index] {si + 1}/{len(bank)} samples, {n_frames} frames", flush=True)

    if not oft_chunks:
        print("[rtcache-index] no frames embedded", flush=True)
        return 1

    def _l2(x):
        return (x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)).astype(np.float32)

    emb_oft = _l2(np.concatenate(oft_chunks, 0))      # [M, 2176]
    emb_clip = _l2(np.concatenate(clip_chunks, 0))    # [M, 512]
    acts_arr = np.stack(act_rows, 0).astype(np.float32)  # [M, N, 7]
    out_dir = os.path.join(L.memory_root(), "rtcache_index")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f"{args.tag}_{args.split}.npz")
    np.savez(out, emb_oft=emb_oft, emb_clip=emb_clip, acts=acts_arr,
             has_clip=np.asarray(clip_encode is not None), n_consecutive=np.asarray(N_CONSECUTIVE))
    print(f"[rtcache-index] wrote {out}: {emb_oft.shape[0]} frames "
          f"(oft {emb_oft.shape[1]}, clip {emb_clip.shape[1]}, acts {acts_arr.shape[1:]}; "
          f"clip={'on' if clip_encode is not None else 'OFF'})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
