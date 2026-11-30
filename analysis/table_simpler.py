"""tab:simpler-main: the four SimplerEnv Bridge tasks of one policy, frozen and with RAAG, and their average.

    python -m analysis.table_simpler --policy simpler-openvla --label openvla

The runs are those of one task each, labelled <label>_<task> (scripts.eval_retrieval --only <task> --label <label>_<task>);
the rates are raag.evaluation.aggregate's.
"""
from __future__ import annotations

import argparse

from raag.evaluation import aggregate

TASKS = {"spoon_cloth": "Spoon", "carrot_plate": "Carrot", "stack_cube": "Stack", "eggplant_basket": "Eggplant"}
ROWS = {"frozen": "base", "with RAAG": "retrieval"}   # printed name -> metric
N_CONFIGS = 24                                         # official configurations of a task: a run is complete with them


def task_rates(policy: str, label: str, root: str | None = None) -> dict[str, dict[str, float | None]]:
    """{row: {task: rate}} over the four tasks (None: no run), and which tasks have fewer than 24 configurations."""
    root = root or aggregate.eval_dir("simpler_bridge")
    rates: dict[str, dict[str, float | None]] = {row: {} for row in ROWS}
    short: list[str] = []
    for task in TASKS:
        stats = aggregate.load("official", policy, f"{label}_{task}", root=root)
        for row, metric in ROWS.items():
            rates[row][task] = aggregate.rate(stats, metric) if stats else None
        if 0 < len(stats) < N_CONFIGS:
            short.append(f"{task} ({len(stats)} of {N_CONFIGS})")
    rates["_short"] = short
    return rates


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True, help="simpler-openvla | simpler-spatialvla")
    ap.add_argument("--label", required=True, help="the label of the runs without the task")
    ap.add_argument("--eval-dir", default=None)
    args = ap.parse_args()
    rates = task_rates(args.policy, args.label, args.eval_dir)
    short = rates.pop("_short")
    print(f"{args.policy}, runs {args.label}_<task>, success rate (%)")
    print(f"{'':12s}" + "".join(f"{name:>10s}" for name in [*TASKS.values(), "average"]))
    for row, per_task in rates.items():
        vals = list(per_task.values())
        mean = sum(vals) / len(vals) if all(v is not None for v in vals) else None
        print(f"{row:12s}" + "".join(f"{v:>10.1f}" if v is not None else f"{'--':>10s}" for v in [*vals, mean]))
    if short:
        print("incomplete: " + ", ".join(short))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
