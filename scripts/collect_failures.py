"""Failure-state collector (the FailureBench) on ManiSkill PutOnPlate25.

For each evaluation condition the frozen policy rolls out in lock-step batches of --num-envs; up to
--per-object failures per manipulated object are kept (spread over backgrounds), classified from simulator
geometry (``scene.classify_failure``) and saved as a replayable payload (state, ep_seed, split, explicit
episode_id) that the evaluation restores.

    python -m scripts.collect_failures --policy oft-base --per-object 3 --num-envs 8 [--only ...] [--no-video]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from collections import Counter


def _resume_buckets(cdir_base):
    """Per-object overlay counts of the failures already saved, so a rerun resumes."""
    import torch
    bucket = {}
    for objd in glob.glob(os.path.join(cdir_base, "obj*")):
        try:
            cnts = Counter()
            for pt in glob.glob(os.path.join(objd, "fail*.pt")):
                try:
                    cnts[int(torch.load(pt, map_location="cpu").get("overlay_id", -1))] += 1
                except Exception:
                    cnts[-1] += 1
            bucket[int(os.path.basename(objd)[3:])] = cnts
        except Exception:
            pass
    return bucket


def _run_condition_batched(scene_cls, policy, cond, ci, args, out_root):
    """One condition, N envs in lock-step. Episode ids are explicit per env: targeted (object, overlay) draws on
    Main-v3, uniform random ints on the OOD variants (the env decodes any int onto its own grid)."""
    import imageio
    import numpy as np
    import torch
    N = args.num_envs
    scene = scene_cls.make_for_condition(cond, num_envs=N)
    cap = args.max_per_cond or args.per_object * 40
    cdir_base = os.path.join(out_root, f"{args.policy}__{cond['label']}")
    bucket = _resume_buckets(cdir_base)
    if bucket:
        print(f"[failcol] resume {cond['label']}: {sum(sum(c.values()) for c in bucket.values())} saved "
              f"({sum(1 for c in bucket.values() if sum(c.values()) >= args.per_object)} objs full)", flush=True)
    cls_count, seen, capov, miss = Counter(), set(), {}, {}
    dims = scene.grid_dims(cond["split"]) if hasattr(scene, "grid_dims") else None
    rng = np.random.default_rng(args.seed * 7_777_777 + ci)
    tries = saved = last_save = n_offtable = 0
    while tries < cap:
        if tries - last_save > args.per_object * 8:   # stall: condition exhausted/too hard -> move on
            print(f"[failcol] {cond['label']}: stall ({tries - last_save} tries, no new failure) -> next condition",
                  flush=True)
            break
        if dims:
            lc, lo, c_off, o_off = dims
            need = [(c, o) for c in range(c_off, c_off + lc) for o in range(o_off, o_off + lo)
                    if sum(bucket.get(c, Counter()).values()) < args.per_object
                    and bucket.get(c, Counter())[o] < capov.get(c, 1)]
            if not need:
                notfull = [c for c in range(c_off, c_off + lc)
                           if sum(bucket.get(c, Counter()).values()) < args.per_object]
                if not notfull:
                    break                 # every carrot full -> condition complete
                for c in notfull:         # unfull carrots have all backgrounds at cap -> relax the cap
                    capov[c] = capov.get(c, 1) + 1
                continue
            eids = [int(scene.targeted_eid(*need[(tries + s) % len(need)], cond["split"], rng)) for s in range(N)]
        else:
            eids = [int(rng.integers(0, 2**31 - 1)) for _ in range(N)]
        ep_seeds = [args.seed * 1_000_000 + ci * 100_000 + tries + s for s in range(N)]
        tries += N
        obs = scene.reset_batch(eids, ep_seeds, cond["split"])
        oids = [scene.current_object_id(i) for i in range(N)]
        ovs = [scene.current_overlay_id(i) for i in range(N)]
        feats = [scene.failure_features(i) for i in range(N)]
        frames = [[scene.rgb_frame(obs, i)] for i in range(N)] if args.video else None
        ok, done, steps = [False] * N, [False] * N, 0
        while steps < args.max_steps and not all(done):
            chunks = policy.predict_chunk_batch(scene.policy_input(obs))
            for c in range(chunks.shape[1]):
                obs = scene.step_batch(chunks[:, c])
                steps += 1
                sv = scene.success_vec()
                for i in range(N):
                    if done[i]:
                        continue
                    if frames is not None:
                        frames[i].append(scene.rgb_frame(obs, i))
                    if sv[i]:
                        ok[i] = True
                        done[i] = True
                    elif steps >= args.max_steps:
                        done[i] = True
                if all(done):
                    break
        for i in range(N):
            seen.add(oids[i])
            if ok[i]:
                continue   # succeeded -> not a failure
            if scene.off_table(i):   # carrot/plate knocked off the table -> unrecoverable, don't collect
                n_offtable += 1
                last_save = tries   # still progress (a failure happened) -> don't trip the stall-exit
                print(f"[failcol]   {cond['label']} c{oids[i]:02d} ov{ovs[i]:02d} OFF-TABLE -> skip", flush=True)
                continue
            cnts = bucket.setdefault(oids[i], Counter())
            # a failure discarded by a cap still counts as progress for the stall exit
            if sum(cnts.values()) >= args.per_object:
                last_save = tries
                continue
            cap_ov = capov.get(oids[i], 1)            # <= cap_ov failures per (carrot, overlay)
            if cnts[ovs[i]] >= cap_ov:
                last_save = tries
                miss[oids[i]] = miss.get(oids[i], 0) + 1
                if miss[oids[i]] > args.per_object * 10:
                    capov[oids[i]] = cap_ov + 1
                    miss[oids[i]] = 0
                continue
            label, dbg = scene.classify_failure(feats[i], obs, i=i)
            cnts[ovs[i]] += 1
            miss[oids[i]] = 0
            last_save = tries
            n = sum(cnts.values())
            cls_count[label] += 1
            saved += 1
            print(f"[failcol]   {cond['label']} c{oids[i]:02d} ov{ovs[i]:02d} {label} ({n}/{args.per_object}) "
                  f"try{tries}", flush=True)
            cdir = os.path.join(cdir_base, f"obj{oids[i]:02d}")
            os.makedirs(cdir, exist_ok=True)
            payload = dict(scene.dump_state(i))
            payload.update({
                "ep_seed": int(ep_seeds[i]), "split": cond["split"], "env_id": cond.get("env_id"),
                "episode_id": int(eids[i]),
                "column": cond["column"], "object_id": int(oids[i]), "overlay_id": int(ovs[i]),
                "fail_class": label, "cls_dbg": dbg,
                "init_feats": {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in feats[i].items()},
                "instruction": scene.instruction(i), "metadata": scene.metadata(i),
            })
            torch.save(payload, os.path.join(cdir, f"fail{n}_ov{ovs[i]:02d}_{label}.pt"))
            if args.video and frames:
                imageio.mimsave(os.path.join(cdir, f"fail{n}_ov{ovs[i]:02d}_{label}.mp4"), frames[i], fps=12)
    try:
        scene.env.close()
    except Exception:
        pass
    return {"cond": cond["label"], "column": cond["column"], "saved": saved, "tries": tries,
            "objects_seen": len(seen),
            "objects_filled": sum(1 for v in bucket.values() if sum(v.values()) >= args.per_object),
            "off_table_skipped": n_offtable, "by_class": dict(cls_count)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="maniskill", choices=["maniskill"])
    ap.add_argument("--policy", default="oft-base", choices=["oft-base", "oft-ppo", "oft-grpo"])
    ap.add_argument("--per-object", type=int, default=3, help="failures to keep per (condition, object)")
    ap.add_argument("--max-per-cond", type=int, default=0, help="rollout cap per condition (0=auto=per_object*40)")
    ap.add_argument("--max-steps", type=int, default=80)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--only", default=None, help="comma substrings to filter conditions (env_id/label)")
    ap.add_argument("--video", action=argparse.BooleanOptionalAction, default=True,
                    help="save one rollout mp4 per failure sample")
    ap.add_argument("--temperature", type=float, default=0.6, help="the policy's sampling temperature")
    ap.add_argument("--num-envs", type=int, default=1, help="environments rolled out in lock-step")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    from raag import paths
    from raag.envs import scene_class
    from raag.policies import make_policy

    scene_cls = scene_class(args.scene)
    policy = make_policy(args.policy, temperature=args.temperature, do_sample=True, top_k=0)
    policy.load()
    conds = scene_cls.eval_conditions()
    if args.only:
        subs = [s.strip() for s in args.only.split(",")]
        conds = [c for c in conds if any(s in str(c.get("env_id", "")) or s in c["label"] for s in subs)]
    out_root = args.out or paths.path("FAILURE_BENCH")
    os.makedirs(out_root, exist_ok=True)
    print(f"[failcol] scene={args.scene} policy={args.policy} conds={len(conds)} per_object={args.per_object} "
          f"-> {out_root}", flush=True)

    grand = Counter()
    summary = []
    for ci, cond in enumerate(conds):
        row = _run_condition_batched(scene_cls, policy, cond, ci, args, out_root)
        grand.update(row["by_class"])
        summary.append(row)
        print(f"[failcol] {row['column']:9s} {row['cond']:26s} saved={row['saved']} "
              f"seen={row['objects_seen']} filled={row['objects_filled']} by_class={row['by_class']}",
              flush=True)

    print(f"\n[failcol] ===== GRAND failure classes {dict(grand)} (total {sum(grand.values())}) =====", flush=True)
    sp = os.path.join(out_root, f"{args.policy}_collect_summary.json")
    with open(sp, "w") as f:
        json.dump({"scene": args.scene, "policy": args.policy, "per_object": args.per_object,
                   "grand": dict(grand), "rows": summary}, f, indent=2)
    print(f"[failcol] wrote {sp}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
