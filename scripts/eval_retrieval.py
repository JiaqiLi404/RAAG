"""The evaluation: the frozen policy and RAAG from the same starts, each scored on its own rollout, then the
run's table from ``raag.evaluation.aggregate``.

    python -m scripts.eval_retrieval --source failure_bench --policy oft-ppo --ne 8 --label myrun
    python -m scripts.eval_retrieval --source official --policy oft-ppo --ne 8 --shard 0/2 --label myrun
    python -m scripts.eval_retrieval --source official --policy oft-ppo --label myrun --summarize-only

Per-episode records go to <outputs>/runs/<dataset>/eval_<source>_<policy>[_baseonly]_<label>
[_shardRofN].json; the table over every shard of the run to the same name with .txt.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

os.environ.setdefault("VK_ICD_FILENAMES", "/usr/share/vulkan/icd.d/lvp_icd.json")
os.environ.setdefault("VK_DRIVER_FILES", "/usr/share/vulkan/icd.d/lvp_icd.json")
os.environ.setdefault("RAAG_SIM_BACKEND", "gpu")
os.environ.setdefault("RAAG_RENDER_BACKEND", "cpu")
from raag import paths  # noqa: E402

# the RL4VLA ManiSkill fork registers the PutOnPlate25 tasks: it goes on sys.path before any mani_skill import
_MS = paths.path("RL4VLA_MS")
if os.path.isdir(_MS) and _MS not in sys.path:
    sys.path.insert(0, _MS)

from raag import paths  # noqa: E402
from raag.evaluation import aggregate  # noqa: E402

_ROW_META = ("ID", "OOD", "n_ep", "n_cond", "complete")
_ROW_NAMES = {"base": "frozen", "retrieval": "with RAAG"}   # a metric of raag.evaluation.aggregate -> as printed


def summary_table(scene, source, policy, label, root):
    """The run's two rows by ``raag.evaluation.aggregate.row``: the frozen policy and RAAG; None without result files."""
    files = aggregate.run_files(source, policy, label, root)
    if not files:
        return None
    if len(aggregate.shard_sets(files)) > 1:
        return (f"[eval] {source}/{policy}/{label}: result sets of different shard counts on disk, no table "
                "(raag.evaluation.aggregate does not mix them)")
    rows = {m: aggregate.row(source, policy, label, m, root=root) for m in aggregate.METRICS}
    if rows["retrieval"] is None:
        return f"[eval] no records for {source}/{policy}/{label}"
    known = {"official": aggregate.OFFICIAL_COLUMNS, "failure_bench": aggregate.FAILBENCH_COLUMNS}[source]
    fams = [k for k in rows["retrieval"] if k not in _ROW_META]
    ms = scene == "maniskill"   # SIMPLER: one column per task and their mean, no ID split
    cols = (["ID"] if ms else []) + [*(known if set(fams) <= set(known) else fams), "OOD"]
    heads = [c if ms or c != "OOD" else "mean" for c in cols]
    w = max(10, *(len(c) for c in heads)) + 1
    lines = [f"==== {policy} {source} {label}: success rate (%), one rollout each ====",
             " " * 11 + "".join(f"{c:>{w}}" for c in heads)]
    for m, r in rows.items():
        lines.append(f"  {_ROW_NAMES[m]:9s}" + "".join(f"{r[c]:>{w}.1f}" if r.get(c) is not None else f"{'--':>{w}}"
                                           for c in cols))
    r = rows["retrieval"]
    lines.append(f"  {r['n_ep']} {'OOD ' if ms else ''}episodes, {r['n_cond']} conditions"
                 + (f" -- PARTIAL (a table row needs {aggregate.N_CONDITIONS[source]} conditions and every shard)"
                    if ms and not r["complete"] else ""))
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description="RAAG evaluation with an end-of-run table.")
    ap.add_argument("--source", required=True, choices=["failure_bench", "official"])
    ap.add_argument("--scene", default="maniskill", choices=["maniskill", "simpler"],
                    help="SceneAdapter (raag.envs); the official conditions are its eval_conditions()")
    ap.add_argument("--policy", default="oft-ppo", help="oft-base | oft-ppo | oft-grpo | simpler-<model>")
    ap.add_argument("--memory-tag", default="v1", help="the memory bank to retrieve from")
    ap.add_argument("--memory-cells", default=None,
                    help="keep only bank cells with this dirname prefix (SIMPLER: the task, with --only <task>)")
    ap.add_argument("--memory-per-cell", type=int, default=0,
                    help="keep the first N stored successes of each cell (0 = all)")
    ap.add_argument("--ne", type=int, default=8, help="lock-step batch size")
    ap.add_argument("--per-cond", type=int, default=64, help="failure_bench: states per condition (0 = all)")
    ap.add_argument("--n", type=int, default=64, help="official: episodes per condition")
    ap.add_argument("--only", default=None, help="condition substring filter (e.g. VisionImage,Carrot)")
    ap.add_argument("--shard", default=None, help="r/n: this worker takes a disjoint slice")
    ap.add_argument("--video", action="store_true",
                    help="a folder per episode in runs/<dataset>/viz: both arms' videos, the memories used (slow)")
    ap.add_argument("--base-only", action="store_true", help="the frozen policy only, no RAAG arm")
    ap.add_argument("--skip-base", action="store_true",
                    help="RAAG only (base_ok None), for arms whose frozen outcome another run already has")
    ap.add_argument("--max-steps", type=int, default=80)
    ap.add_argument("--label", required=True, help="the run's name in its result files")
    ap.add_argument("--summarize-only", action="store_true", help="no run: the table from the saved records")
    args = ap.parse_args()

    policy_tag = args.policy.replace("/", "_")
    tag = policy_tag + ("_baseonly" if args.base_only else "") + f"_{args.label}"
    shard_sfx = ("_shard" + args.shard.replace("/", "of")) if args.shard else ""
    eval_dir = paths.runs_dir()
    stats_path = os.path.join(eval_dir, f"eval_{args.source}_{tag}{shard_sfx}.json")

    if not args.summarize_only:
        from config import load_retrieval_config
        from raag.envs import scene_class
        from raag.evaluation.drivers import (
            failbench_points,
            load_retrieval_indices,
            official_conds,
            run_failbench_base,
            run_failbench_retr,
            run_official_base,
            run_official_retr,
        )
        from raag.memory.bank import MemoryBank
        from raag.policies import make_policy

        cfg, cfg_path = load_retrieval_config()
        scene_cls = scene_class(args.scene)
        policy = make_policy(args.policy, do_sample=True, temperature=0.6, top_k=0)
        policy.load()
        bank = MemoryBank(tag=args.memory_tag, split="train")
        if args.memory_cells:
            bank.filter_cells(args.memory_cells)
        if args.memory_per_cell > 0:
            bank.per_cell(args.memory_per_cell)
        if os.environ.get("MEMORY_SUBSAMPLE"):   # n random cells of the bank (MEMORY_SUBSAMPLE_SEED: which)
            bank.subsample(n_cells=int(os.environ["MEMORY_SUBSAMPLE"]),
                           seed=int(os.environ.get("MEMORY_SUBSAMPLE_SEED", "0")))
        print(f"[eval] {bank.summary()}", flush=True)
        idx, gidx, tidx = load_retrieval_indices(cfg, bank)
        print(f"[eval] source={args.source} policy={args.policy} ne={args.ne} shard={args.shard} "
              f"config={cfg_path}", flush=True)

        stats = []
        if args.source == "failure_bench":
            pts = failbench_points(args.only, args.per_cond, args.shard)
            if not pts:
                print("[eval] no failure states found", flush=True)
                return 1
            print(f"[eval] failure_bench: {len(pts)} states "
                  f"({'base-only' if args.base_only else 'full retrieval'})",
                  flush=True)
            if args.base_only:
                run_failbench_base(pts, policy, args.ne, args.max_steps, stats, cfg=cfg,
                                               scene_cls=scene_cls)
            else:
                run_failbench_retr(pts, policy, idx, gidx, tidx, cfg, args.ne, args.max_steps,
                                               stats, collect_frames=args.video, scene_cls=scene_cls,
                                               skip_base=args.skip_base)
        else:
            conds = official_conds(scene_cls)
            if args.only:
                subs = [s.strip() for s in args.only.split(",")]
                conds = [c for c in conds if any(s in c[0] or s == c[2] for s in subs)]
            if args.shard:
                r, ns = (int(x) for x in args.shard.split("/"))
                conds = conds[r::ns]
            if args.base_only:
                run_official_base(conds, args.n, policy, args.ne, stats, cfg=cfg, scene_cls=scene_cls,
                                  max_steps=args.max_steps)
            else:
                run_official_retr(conds, args.n, args.source, policy, idx, gidx, tidx, cfg,
                                              args.ne, stats, collect_frames=args.video, scene_cls=scene_cls,
                                              max_steps=args.max_steps, skip_base=args.skip_base)

        with open(stats_path, "w") as f:
            json.dump({"source": args.source, "policy": args.policy, "n": len(stats), "stats": stats}, f, indent=2)
        print(f"[eval] wrote {stats_path}", flush=True)

    table = summary_table(args.scene, args.source, policy_tag, args.label, eval_dir)
    if table is None:
        print(f"[eval] no result files for {args.source}/{tag}", flush=True)
        return 1
    txt_path = os.path.join(eval_dir, f"eval_{args.source}_{tag}.txt")
    with open(txt_path, "w") as f:
        f.write(table + "\n")
    print("\n" + table, flush=True)
    print(f"\n[eval] table -> {txt_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
