"""Per-arm results of the interactive sessions (``interactive_test``), from their session logs.

    python -m real_robot.openvla_oft.summarize_sessions                       # every session
    python -m real_robot.openvla_oft.summarize_sessions --since YYYY-MM-DD
    python -m real_robot.openvla_oft.summarize_sessions --checkpoint carrot30 --object carrot --plate white

success / grasp_only / fail are scored trials; void and error are listed but not scored, and a
record without an outcome is skipped. Rates carry a Wilson 95% interval; arms run in the same
block (one placement) are also compared pairwise with an exact McNemar test.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from itertools import combinations
from pathlib import Path
from typing import Any

from ..so101 import REPO_ROOT, load_yaml
from .evaluate_so101 import DEFAULT_CONFIG

SCORED = ("success", "grasp_only", "fail")
UNSCORED = ("void", "error")
ARM_LABELS = {"direct": "VLA alone", "sim": "VLA + sim memory", "real": "VLA + real memory"}
ARM_ORDER = ("direct", "sim", "real")


def load_records(paths: Iterable[Path]) -> list[dict[str, Any]]:
    """Every record of the given session logs, tagged with the session it came from."""
    records = []
    for path in sorted(paths):
        for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except ValueError as exc:
                raise ValueError(f"{path}:{number} is not JSON: {exc}") from exc
            record["_session"] = Path(path).stem
            records.append(record)
    return records


def arm_of(record: dict[str, Any]) -> str:
    """The record's arm; a record without an ``arm`` field is classified from its mode."""
    if record.get("arm"):
        return str(record["arm"])
    if record.get("mode") == "oft_direct":
        return "direct"
    return "sim" if record.get("allow_cross_domain_bank") else "real"


def checkpoint_of(record: dict[str, Any]) -> str:
    policy = record.get("policy") or {}
    return str(policy.get("checkpoint") or "unknown")


def select(
    records: Iterable[dict[str, Any]],
    since: str | None = None,
    checkpoint: str | None = None,
    object_name: str | None = None,
    plate: str | None = None,
) -> list[dict[str, Any]]:
    """Labelled real rollouts, optionally from a date on, of one checkpoint, one object and one plate."""
    chosen = []
    for record in records:
        if record.get("status") == "dry_run" or not record.get("outcome"):
            continue
        if since and str(record.get("started_utc", "")) < since:
            continue
        if checkpoint and checkpoint not in checkpoint_of(record):
            continue
        if object_name and record.get("object") != object_name:
            continue
        if plate and record.get("plate_colour") != plate:
            continue
        chosen.append(record)
    return chosen


def wilson(successes: int, trials: int, z: float = 1.959964) -> tuple[float, float]:
    """Wilson score interval of a binomial proportion."""
    if trials == 0:
        return (0.0, 1.0)
    p = successes / trials
    denominator = 1.0 + z * z / trials
    centre = (p + z * z / (2 * trials)) / denominator
    half = z * math.sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials)) / denominator
    return (max(0.0, centre - half), min(1.0, centre + half))


def tally(records: Iterable[dict[str, Any]]) -> dict[tuple[str, str, str], Counter]:
    """Outcome counts per (checkpoint, arm, bank)."""
    counts: dict[tuple[str, str, str], Counter] = defaultdict(Counter)
    for record in records:
        key = (checkpoint_of(record), arm_of(record), str(record.get("memory_tag") or "-"))
        counts[key][str(record["outcome"])] += 1
    return counts


def paired_blocks(records: Iterable[dict[str, Any]]) -> dict[tuple[str, str], Counter]:
    """For every pair of arms: in how many shared blocks both / only one / neither succeeded.

    A block is one placement of one ``--arms`` session. Within it an arm's LAST scored trial
    counts (a void or error is run again at the same placement, so earlier ones are not its
    result). Blocks where either arm has no scored trial are left out of that pair.
    """
    results: dict[tuple[str, str, str], dict[str, bool]] = defaultdict(dict)
    for record in records:
        if record.get("block") is None or record.get("outcome") not in SCORED:
            continue
        block = (checkpoint_of(record), record["_session"], str(record["block"]))
        results[block][arm_of(record)] = record["outcome"] == "success"
    pairs: dict[tuple[str, str], Counter] = defaultdict(Counter)
    for outcome in results.values():
        arms = sorted(outcome, key=lambda arm: (ARM_ORDER + (arm,)).index(arm))
        for first, second in combinations(arms, 2):
            a, b = outcome[first], outcome[second]
            pairs[(first, second)][
                "both" if a and b else first if a else second if b else "neither"
            ] += 1
    return pairs


def mcnemar_exact_p(only_first: int, only_second: int) -> float:
    """Two-sided exact McNemar p-value from the two discordant counts."""
    n = only_first + only_second
    if n == 0:
        return 1.0
    k = min(only_first, only_second)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2.0 * tail)


def format_report(records: Sequence[dict[str, Any]]) -> str:
    lines = ["arm: " + ", ".join(f"{key}={label}" for key, label in ARM_LABELS.items())]
    counts = tally(records)
    for checkpoint in sorted({key[0] for key in counts}):
        lines.append(f"\ncheckpoint {checkpoint}")
        lines.append(
            f"  {'arm':<8}{'bank':<14}{'n':>4}{'success':>9}{'grasp_only':>12}{'fail':>6}"
            f"{'rate':>7}  {'95% CI':<12}{'void':>6}{'error':>7}"
        )
        keys = sorted(
            (key for key in counts if key[0] == checkpoint),
            key=lambda key: ((ARM_ORDER + (key[1],)).index(key[1]), key[2]),
        )
        for key in keys:
            c = counts[key]
            n = sum(c[o] for o in SCORED)
            low, high = wilson(c["success"], n)
            rate = f"{100 * c['success'] / n:.0f}%" if n else "-"
            lines.append(
                f"  {key[1]:<8}{key[2]:<14}{n:>4}{c['success']:>9}{c['grasp_only']:>12}"
                f"{c['fail']:>6}{rate:>7}  [{100 * low:3.0f}%,{100 * high:4.0f}%]"
                f"{c['void']:>6}{c['error']:>7}"
            )
        pairs = paired_blocks(r for r in records if checkpoint_of(r) == checkpoint)
        if pairs:
            lines.append("  paired by placement (success or not):")
            for (first, second), c in sorted(pairs.items()):
                total = sum(c.values())
                p = mcnemar_exact_p(c[first], c[second])
                lines.append(
                    f"    {first} vs {second}: {total} placements, both {c['both']}, "
                    f"only {first} {c[first]}, only {second} {c[second]}, "
                    f"neither {c['neither']} (exact McNemar p={p:.3g})"
                )
    if not counts:
        return "No labelled trials."
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "logs",
        nargs="*",
        type=Path,
        help="session logs (default: every interactive_session_*.jsonl in the eval log root)",
    )
    parser.add_argument("--since", help="ISO date/time; only trials started from then on")
    parser.add_argument("--checkpoint", help="only policies whose checkpoint name contains this")
    parser.add_argument("--object", dest="object_name", help="only this object, e.g. carrot")
    parser.add_argument("--plate", help="only this plate, e.g. black")
    args = parser.parse_args(argv)

    paths = args.logs
    if not paths:
        root = REPO_ROOT / load_yaml(DEFAULT_CONFIG)["evaluation"]["log_root"]
        paths = sorted(root.glob("interactive_session_*.jsonl"))
    records = select(load_records(paths), args.since, args.checkpoint, args.object_name, args.plate)
    print(f"{len(paths)} session logs, {len(records)} labelled trials")
    print(format_report(records))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
