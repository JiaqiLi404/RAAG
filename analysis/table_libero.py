"""tab:libero-main cells: LIBERO per suite and their mean, LIBERO-Plus per kind of perturbation and overall, each the
success within the official step limit; a table row is the cell-wise mean over the runs of one configuration.

    python -m analysis.table_libero cells {libero|plus} <policy>/<tag> ...   # each run's cells and their mean
    python -m analysis.table_libero table [rows.json]                        # the table (default: example labels for --tag 1)

A run is <policy>/<tag> under outputs/runs/libero (--root: another folder); rows.json lists
{"row": name, "libero": [runs], "plus": [runs]}. Each (suite, task, init, scene) counts once, its last record.
"""
from __future__ import annotations

import argparse
import glob
import json
import os

SUITES = ("spatial", "object", "goal", "10")
KINDS = ("camera", "robot", "language", "light", "background", "noise", "layout")
EPISODES = {"libero": 2000, "plus": 560}   # 4 suites x 10 tasks x inits 0-49; the LIBERO-Plus subset
ROWS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "libero_runs.json")


def default_root():
    from raag import paths
    return paths.runs_root("libero")


def load(root, run, bench):
    """The run's episode records, keyed (suite, task, init, scene)."""
    out = {}
    for s in SUITES:
        suite = s + ("_plus" if bench == "plus" else "")
        for f in sorted(glob.glob(os.path.join(root, run, suite, "episodes*.jsonl"))):
            with open(f, encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        r = json.loads(line)
                        out[(s, r["task_id"], r["init"], r.get("scene"))] = r
    return out


def cells(eps, bench):
    """(cells, n): LIBERO suites + their mean, or LIBERO-Plus kinds + the rate over all its episodes."""
    def ok(r):
        return bool(r.get("success_official", r.get("success")))

    def pct(c):
        return 100 * sum(c) / len(c) if c else float("nan")

    if bench == "plus":
        def kind(r):
            return str((r.get("plus") or {}).get("kind") or r.get("category"))
        allv = [ok(r) for r in eps.values()]
        return [pct([ok(r) for r in eps.values() if kind(r) == k]) for k in KINDS] + [pct(allv)], len(allv)
    col = [[ok(r) for (s, *_), r in eps.items() if s == su] for su in SUITES]
    cs = [pct(c) for c in col]
    return cs + [sum(cs) / len(SUITES)], sum(len(c) for c in col)


def mean_cells(root, runs, bench):
    """(cell-wise mean over the complete runs, how many, the runs left out); a run short of 1 % is incomplete."""
    got, skipped = [], []
    for run in runs:
        eps = load(root, run, bench)
        if len(eps) < 0.99 * EPISODES[bench]:
            skipped.append(f"{run} ({len(eps)})")
            continue
        got.append(cells(eps, bench)[0])
    if not got:
        return None, 0, skipped
    return [sum(c[i] for c in got) / len(got) for i in range(len(got[0]))], len(got), skipped


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cells", help="each run's cells and their mean")
    c.add_argument("bench", choices=("libero", "plus"))
    c.add_argument("runs", nargs="+")
    t = sub.add_parser("table", help="the table's rows, each the mean over its runs")
    t.add_argument("rows", nargs="?", default=ROWS)
    for p in (c, t):
        p.add_argument("--root", default=None, help="folder of the runs (default outputs/runs/libero)")
    args = ap.parse_args()
    root = args.root or default_root()

    if args.cmd == "cells":
        hdr = [*KINDS, "all"] if args.bench == "plus" else [*SUITES, "avg"]
        print(f"{'run':40} {'n':>5} " + " ".join(f"{h[:6]:>6}" for h in hdr))
        rows = []
        for run in args.runs:
            cs, n = cells(load(root, run, args.bench), args.bench)
            rows.append(cs)
            print(f"{run[:40]:40} {n:5} " + " ".join(f"{x:6.1f}" for x in cs))
        if len(rows) > 1:
            m = [sum(r[i] for r in rows) / len(rows) for i in range(len(hdr))]
            print(f"{'mean of ' + str(len(rows)):40} {'':5} " + " ".join(f"{x:6.1f}" for x in m))
        return 0

    with open(args.rows, encoding="utf-8") as fh:
        spec = json.load(fh)
    print("| | Spatial | Object | Goal | Long | **Avg** | Camera | Robot | Language | Light | Background | Noise | Layout "
          "| **Avg** | runs (LIBERO / Plus) |")
    print("|---|" + "---|" * 14)
    notes = []
    for row in spec:
        cn, nn, sn = mean_cells(root, row["libero"], "libero")
        cp, npl, sp = mean_cells(root, row["plus"], "plus")

        def fmt(cs, k):
            if not cs:
                return " | ".join(["-"] * (k + 1))
            return " | ".join(f"{x:.1f}" for x in cs[:k]) + f" | **{cs[k]:.1f}**"
        print(f"| {row['row']} | {fmt(cn, len(SUITES))} | {fmt(cp, len(KINDS))} | {nn} / {npl} |")
        if sn or sp:
            notes.append(f"{row['row']}: left out (incomplete or missing) {', '.join(sn + sp)}")
    for n in notes:
        print("  -", n)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
