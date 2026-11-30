"""tab:ablation: the RAAG arm's FailureBench / MS3 OOD rate per row (OFT-base, the <arm>_m1 run labels); the frozen row is ``table_baselines --frozen-mean``.

    python -m analysis.table_ablation [--latex] [--policy oft-base] [--suffix _m1]
    python -m analysis.table_ablation --label zpc_m1 --label zpc1_m1     # any labels, same aggregate
"""
from __future__ import annotations

import argparse

from raag.evaluation import aggregate

SOURCES = ("failure_bench", "official")
PANELS = (
    ("(a) components", (
        ("zpc", "Full RAAG"),
        ("alook", "- Geometric retrieval"),
        ("areplay", "- Future guidance"),
        ("anocg", "- Confidence gating"),
    )),
    ("(b) selection / key", (
        ("afixed", "Fixed selection"),
        ("arand", "Random selection"),
        ("alook", "Appearance only"),
        ("arelp", "Relational prototype"),
        ("aobjp", "Object prototype"),
        ("zpc", "Full geometric key"),
        ("anorel", "- Relation"),
        ("anoshape", "- Shape"),
        ("anoapp", "- Appearance"),
    )),
    ("(c) memory use", (
        ("areplook", "Action replay w/o geo. retrieval"),
        ("areplay", "Action replay w. geo. retrieval"),
        ("aram1", "Visual servoing (1 memory)"),
        ("zpc1", "Full RAAG (the same 1 memory)"),
        ("zpc", "Both endpoints (ours)"),
        ("aloc", "Localization only"),
        ("ainter", "Interaction only"),
    )),
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="oft-base")
    ap.add_argument("--suffix", default="_m1", help="appended to every arm of the panels")
    ap.add_argument("--label", action="append", help="these labels instead of the panels (repeatable)")
    ap.add_argument("--latex", action="store_true")
    args = ap.parse_args()

    panels = (("labels", tuple((lab, lab) for lab in args.label)),) if args.label else \
        tuple((title, tuple((arm + args.suffix, name) for arm, name in rows)) for title, rows in PANELS)

    def cell(label, source):
        r = aggregate.row(source, args.policy, label)
        if r is None or r["OOD"] is None:
            return "--"
        if args.latex:
            return f"{r['OOD']:.1f}" + ("" if r["complete"] else "?")   # ? = conditions or shards missing
        return f"{r['OOD']:.1f} (n={r['n_ep']})" + ("" if r["complete"] else " PARTIAL")

    if not args.latex:
        print(f"{'row':36s} {'FailureBench':>22} {'MS3 official':>22}")
    for title, rows in panels:
        print(f"% ---- {title} ----" if args.latex else f"\n{title}")
        for label, name in rows:
            fb, of = (cell(label, s) for s in SOURCES)
            print(f"{name:36s} & {fb:>5} & {of:>5} \\\\" if args.latex else f"{name:36s} {fb:>22} {of:>22}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
