"""tab:sam3_tasks (ManiSkill): the frame each evaluation episode starts from, for seg_identify_first_frames.

Per FailureBench state and official episode: third-view RGB, instance segmentation, the ids and names of the task's
object and plate, a name per segmentation id, and the first localize retrieval; no policy is loaded. Episodes are drawn
as scripts.eval_retrieval draws them (FailureBench: failbench_points(None, 64, None); official: NE-env batches of
seeds), so each frame pairs with its evaluation record.

    python -m analysis.seg_dump_first_frames --out <dir> [--source both] [--ne 4] [--limit 8]   # <dir>/<source>/
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np


def _names_by_id(scene, i):
    """Segmentation id -> actor or link name (ids of the other environments do no harm)."""
    out = {}
    seg_map = getattr(scene.base, "segmentation_id_map", None) or {}
    for sid, obj in seg_map.items():
        out[int(sid)] = str(getattr(obj, "name", obj))
    return out


def _first_retrieval(scene, obs, i, idx):
    """RAAG's localize retrieval on this frame (memory id, distance): the evaluation record's pair checks the layout."""
    if idx is None:
        return {}
    try:
        tgt = idx.retrieve_target(scene.annotate(obs, i))
    except Exception as error:  # a frame RAAG cannot localize on is still worth scoring
        return {"retrieval_error": repr(error)}
    if tgt is None:
        return {"sample0": -1, "dist0": None}
    return {"sample0": int(tgt["sample"]), "dist0": float(tgt.get("dist", float("nan")))}


def _save(scene, obs, i, path, meta, idx=None, start=None):
    """Save the frame RAAG starts from (obs) and, for FailureBench, the task's first frame (start: rgb, seg)."""
    meta.update(_first_retrieval(scene, obs, i, idx))
    seg2d, rgb = scene._seg_rgb(obs, i)
    names = _names_by_id(scene, i)
    present = sorted(int(x) for x in np.unique(seg2d))
    extra = {}
    if start is not None:
        extra = {"rgb_t0": start[0].astype(np.uint8), "seg_t0": start[1].astype(np.int32)}
        present = sorted(set(present) | {int(x) for x in np.unique(start[1])})
    np.savez_compressed(
        path, **extra, rgb=rgb.astype(np.uint8), seg=seg2d.astype(np.int32),
        obj_id=int(scene._obj_id_v[i]), tgt_id=int(scene._tgt_id_v[i]),
        obj_name=scene._src_names[i], tgt_name=scene._tgt_names[i],
        grip_ids=np.asarray(scene._grip_ids_v[i], np.int32),
        instruction=str(scene.instruction(i)),
        id_names=json.dumps({str(k): names.get(k, "?") for k in present}),
        meta=json.dumps(meta),
    )


def dump_failure_bench(scene_cls, kw, out, ne, limit, idx=None):
    from raag.evaluation.drivers import close_scene, failbench_points, group_failure_points, restore_failure_batch

    pts = failbench_points(None, 64, None)
    groups = group_failure_points(pts)
    index, total, t0 = [], 0, time.time()
    for env_id, items in groups.items():
        scene = scene_cls(env_id=env_id, num_envs=ne, **kw)
        scene.make()
        split = items[0][1]["split"]
        for b in range(0, len(items), ne):
            batch = items[b:b + ne]
            # the task's first frame: the reset restore_failure_batch makes before restoring the failure state
            pad = batch + [batch[0]] * (ne - len(batch))
            obs0 = scene.reset_batch([int(p["episode_id"]) for _, p in pad],
                                     [int(p["ep_seed"]) for _, p in pad], split)
            starts = [scene._seg_rgb(obs0, j)[::-1] for j in range(len(batch))]   # (rgb, seg)
            obs = restore_failure_batch(scene, batch, ne, split)
            for j, (pt, p) in enumerate(batch):
                k = total + j
                meta = {"source": "failure_bench", "column": p.get("column"), "env_id": env_id, "idx": k,
                        "fail_class": p.get("fail_class"), "pt": os.path.basename(pt)}
                _save(scene, obs, j, os.path.join(out, f"{k:04d}.npz"), meta, idx, start=starts[j])
                index.append(meta)
            total += len(batch)
            print(f"[dump] failure_bench {total}/{len(pts)} ({env_id}) {time.time() - t0:.0f}s", flush=True)
            if limit and total >= limit:
                break
        close_scene(scene)
        if limit and total >= limit:
            break
    return index


def dump_official(scene_cls, kw, out, ne, limit, idx=None, n_cond=64):
    from raag.evaluation.drivers import close_scene, official_conds

    index, t0 = [], time.time()
    for env_id, obj_set, column in official_conds(scene_cls):
        short = env_id.replace("PutOnPlateInScene25", "").replace("-v", "v")
        scene = scene_cls(env_id=env_id, num_envs=ne, **kw)
        scene.make()
        for b in range(0, n_cond, ne):
            ns = min(ne, n_cond - b)
            seeds = [b + (j if j < ns else 0) for j in range(ne)]
            obs = scene.reset_batch(None, seeds, obj_set)
            for j in range(ns):
                name = f"{column}_{short}_{obj_set}_seed{b + j}"
                meta = {"source": "official", "column": column, "env_id": env_id, "name": name}
                _save(scene, obs, j, os.path.join(out, f"{len(index):04d}.npz"), meta, idx)
                index.append(meta)
            if limit and b + ne >= limit:
                break
        print(f"[dump] official {len(index)} ({short}) {time.time() - t0:.0f}s", flush=True)
        close_scene(scene)
    return index


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--source", default="both", choices=("both", "failure_bench", "official"))
    ap.add_argument("--ne", type=int, default=4, help="the evaluation's NE (official layouts are drawn per batch)")
    ap.add_argument("--limit", type=int, default=0, help="smoke: frames per source (official: per condition)")
    ap.add_argument("--no-retrieval", action="store_true",
                    help="skip the first localize retrieval (layout check against the eval stats)")
    args = ap.parse_args()

    from config import load_retrieval_config
    from raag.envs import scene_class
    from raag.method.episode import scene_kwargs

    cfg, cfg_path = load_retrieval_config(os.environ.get("RAAG_CONFIG", "contact"))
    kw = scene_kwargs(cfg)
    idx = None
    if not args.no_retrieval:
        from raag.memory.bank import MemoryBank
        from raag.method.episode import index_kwargs
        from raag.method.localize import LocalizeIndex
        idx = LocalizeIndex(MemoryBank(tag="v1", split="train"), **index_kwargs(cfg["localize"]["index"]))
    scene_cls = scene_class("maniskill")
    print(f"[dump] config={cfg_path} scene_kwargs={kw} ne={args.ne}", flush=True)
    for source in (("failure_bench", "official") if args.source == "both" else (args.source,)):
        out = os.path.join(args.out, source)
        os.makedirs(out, exist_ok=True)
        fn = dump_failure_bench if source == "failure_bench" else dump_official
        index = fn(scene_cls, kw, out, args.ne, args.limit, idx)
        with open(os.path.join(out, "index.json"), "w") as fh:
            json.dump(index, fh, indent=0)
        print(f"[dump] {source}: {len(index)} frames -> {out}", flush=True)


if __name__ == "__main__":
    main()
