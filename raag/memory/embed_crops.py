"""Backfill grasp-stage crop embeddings (``mem*_emb.npy``) for a collected bank from its saved
``_crop.npz`` sidecars, via the policy-independent frozen encoder (``raag.memory.crop_encoder``).

Needed for banks whose collection policy has no ``encode_crops`` (SIMPLER fork wrappers): GraspIndex
requires per-frame embeddings and skips samples without ``_emb.npy``. The online guide query encodes
with the SAME module, so backfilled banks stay memory==online consistent.

  RAAG_DATASET=simpler_bridge python -m raag.memory.embed_crops --tag v1_svla
"""
from __future__ import annotations

import argparse
import glob
import os

import numpy as np

from raag import paths


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--split", default="train")
    ap.add_argument("--overwrite", action="store_true", help="re-embed samples that already have _emb.npy")
    ap.add_argument("--batch", type=int, default=64)
    args = ap.parse_args()

    from raag.memory.crop_encoder import encode_crops

    split_dir = os.path.join(paths.memory_root(), args.tag, args.split)
    mems = [p for p in sorted(glob.glob(os.path.join(split_dir, "*", "mem*_eid*.npz")))
            if not p.endswith(("_debug.npz", "_mask.npz", "_crop.npz"))]
    n_done = n_skip = n_nocrop = 0
    for p in mems:
        stem = p[:-len(".npz")]
        emb_path = stem + "_emb.npy"
        crop_path = stem + "_crop.npz"
        if os.path.exists(emb_path) and not args.overwrite:
            n_skip += 1
            continue
        if not os.path.exists(crop_path):
            print(f"[embed] NO CROPS {os.path.relpath(p, split_dir)} — cannot backfill", flush=True)
            n_nocrop += 1
            continue
        with np.load(crop_path) as d:
            crops = d["crop"]
        emb = encode_crops(crops, batch=args.batch)
        np.save(emb_path, emb)
        n_done += 1
        print(f"[embed] {os.path.relpath(stem, split_dir)}: {emb.shape}", flush=True)
    print(f"[embed] {args.tag}/{args.split}: embedded {n_done}, kept {n_skip}, no-crops {n_nocrop} "
          f"of {len(mems)} samples", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
