"""tab:maniskill-main rows: one arm's row per policy, or with --frozen-mean the frozen policy's rows as the mean over
every complete run that has a frozen outcome for all its episodes in both benchmarks, on the arm's episodes.

    python -m analysis.table_baselines --arm zpc_m1 [--metric retrieval]
    python -m analysis.table_baselines --arm zpc_m1 --frozen-mean [--list-runs]
"""
from __future__ import annotations

import argparse
import glob
import os
import re

from raag.evaluation import aggregate

COLUMNS = {
    "official": ["ID", *aggregate.OFFICIAL_COLUMNS, "OOD"],
    "failure_bench": ["ID", *aggregate.FAILBENCH_COLUMNS, "OOD"],
}


ROW_NAMES = {"base": "frozen policy", "retrieval": "with RAAG"}   # a metric -> as printed


def run_labels(source, policy, root):
    """Every run label of (source, policy) with result files in root."""
    pat = re.compile(rf"^eval_{re.escape(source)}_{re.escape(policy)}_(?:baseonly_)?(.+?)(?:_shard\d+of\d+)?\.json$")
    names = (os.path.basename(f) for f in glob.glob(os.path.join(root, f"eval_{source}_{policy}_*.json")))
    return sorted({m.group(1) for n in names if (m := pat.match(n))})


def frozen_runs(policy, n_ep, root):
    """The labels whose run, in both benchmarks, is complete, has n_ep[source] OOD episodes and a frozen outcome
    for every episode."""
    ok = None
    for source in COLUMNS:
        good = set()
        for label in run_labels(source, policy, root):
            try:
                stats = aggregate.load(source, policy, label, root=root)
            except SystemExit as err:   # mixed shard counts: not a table number
                print(f"  skip {source}/{policy}/{label}: {err}")
                continue
            ood = [s for s in stats if s.get("column") != "In-Dist"]
            if (len(ood) == n_ep[source] and all(s.get("base_ok") is not None for s in stats)
                    and aggregate.is_complete(source, policy, label, root)):
                good.add(label)
        ok = good if ok is None else ok & good
    return sorted(ok)


def _cells(r, cols):
    return "".join(f"{r[c]:>11.1f}" if r.get(c) is not None else f"{'--':>11s}" for c in cols)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, help="the run label, exactly as in the file names")
    ap.add_argument("--policies", nargs="+", default=["oft-base", "oft-grpo", "oft-ppo"])
    ap.add_argument("--metric", choices=[*aggregate.METRICS, "both"], default="both")
    ap.add_argument("--frozen-mean", action="store_true",
                    help="the frozen rows: mean over the runs with a frozen arm on --arm's episodes")
    ap.add_argument("--list-runs", action="store_true", help="with --frozen-mean: the labels averaged")
    ap.add_argument("--eval-dir", default=None)
    args = ap.parse_args()
    root = args.eval_dir or aggregate.eval_dir()

    if args.frozen_mean:
        rows = {}
        for pol in args.policies:
            arm = {s: aggregate.row(s, pol, args.arm, root=root) for s in COLUMNS}
            if any(r is None for r in arm.values()):
                rows[pol] = None
                continue
            labels = frozen_runs(pol, {s: r["n_ep"] for s, r in arm.items()}, root)
            rows[pol] = (labels, {s: [aggregate.row(s, pol, lab, "base", root=root) for lab in labels]
                                  for s in COLUMNS})
        for source, cols in COLUMNS.items():
            print(f"\n=== {source} (frozen policy, mean over runs on the episodes of {args.arm}) ===")
            print("  policy      " + "".join(f"{c:>11s}" for c in cols))
            for pol in args.policies:
                if not rows[pol] or not rows[pol][0]:
                    print(f"  {pol:11s}  (no runs)")
                    continue
                labels, per_src = rows[pol]
                rs = per_src[source]
                vals = {c: [r[c] for r in rs if r.get(c) is not None] for c in cols}
                mean = {c: sum(v) / len(v) if v else None for c, v in vals.items()}
                ood = vals["OOD"]
                print(f"  {pol:11s}{_cells(mean, cols)}   runs={len(rs)}  OOD {min(ood):.1f}-{max(ood):.1f}")
                if args.list_runs:
                    print(f"  {'':11s}  {' '.join(labels)}")
        return 0

    metrics = list(aggregate.METRICS) if args.metric == "both" else [args.metric]
    for source, cols in COLUMNS.items():
        for metric in metrics:
            print(f"\n=== {source}, {ROW_NAMES[metric]} (runs {args.arm}) ===")
            print("  policy      " + "".join(f"{c:>11s}" for c in cols))
            for pol in args.policies:
                r = aggregate.row(source, pol, args.arm, metric, root=root)
                if r is None:
                    print(f"  {pol:11s}  (no data)")
                    continue
                flag = "" if r["complete"] else f"   [PARTIAL {r['n_cond']}/{aggregate.N_CONDITIONS[source]} cond]"
                print(f"  {pol:11s}{_cells(r, cols)}   n={r['n_ep']}{flag}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
