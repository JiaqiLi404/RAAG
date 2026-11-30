"""One definition of what a number in the ManiSkill tables means.

Every table reads the same shard JSONs, and every reader of them makes the same four decisions, so they
are made once, here. Everything that reports a rate goes through this module: the end-of-run tables in
``scripts.eval_retrieval`` and the ``analysis`` tables.

The four decisions, and why they are what they are:

1. **Which episodes.** OOD only: everything whose ``column`` is not ``In-Dist``. The ID column is
   reported separately.

2. **How to average.** Mean over CONDITIONS, not over episodes: rate within an ``env_id``, averaged
   over the env_ids inside a ``column``, averaged over columns. Conditions have unequal episode
   counts, so an episode mean would weight the big ones.

3. **Which metric.** Each arm is ONE rollout, scored on its own:
     base      -- ``base_ok``: the frozen policy finished it alone
     retrieval -- ``transport_success``: the RAAG run finished it

4. **How the row splits into table columns.** The two halves of the main table group by DIFFERENT
   fields -- official by ``column`` (Vision/Semantic/Execution), FailureBench by ``fail_class``
   (Position/Appearance/Adjacent). FailureBench ALSO populates ``column`` with the official names,
   so grouping it that way yields a plausible, completely wrong row.

Shards from runs sharded differently would double-count states; :func:`load` refuses to merge them.
"""
from __future__ import annotations

import glob
import json
import os
import re
from collections import defaultdict

OFFICIAL_COLUMNS = ("Vision", "Semantic", "Execution")
FAILBENCH_COLUMNS = ("Position", "Appearance", "Adjacent")
# Which stat field carries the table's column split, per source (decision 4 above).
FAMILY_FIELD = {"official": "column", "failure_bench": "fail_class"}
# Full OOD condition counts (Vision 5 + Semantic 5 + Execution 3; FailureBench draws from the same grid, its
# fail_class values cut across these conditions); a row short of these is partial and must be flagged, not averaged.
N_CONDITIONS = {"official": 13, "failure_bench": 13}
METRICS = ("base", "retrieval")


def eval_dir(dataset: str = "maniskill_25main") -> str:
    """The dataset's evaluation records: outputs/runs/<dataset>."""
    from raag import paths

    return paths.runs_root(dataset)


def shard_sets(files: list[str]) -> dict[int, list[str]]:
    """Group result files by their shard COUNT (unsharded = 0).

    The same (source, tag) can be computed twice on different partitions with different ``--shard``
    denominators. Each shard set independently tiles the whole state list (``pts[r::ns]`` covers it
    for any ``ns``), so unioning an of2 set with an of3 set double-counts every state. Basenames are
    not unique across object dirs, so content dedup is unsafe -- grouping by denominator is.
    """
    groups: dict[int, list[str]] = {}
    for fp in files:
        m = re.search(r"_shard\d+of(\d+)\.json$", os.path.basename(fp))
        groups.setdefault(int(m.group(1)) if m else 0, []).append(fp)
    return groups


def missing_shards(files: list[str]) -> list[int]:
    """The shard indices a sharded run still lacks (``..._shard<r>of<n>.json`` for every r in 0..n-1); [] for a
    complete set or an unsharded run. A FailureBench shard is every n-th state, so three of four shards already
    cover all conditions: the condition count alone does not show that a quarter of the states is missing."""
    groups = shard_sets(files)
    if len(groups) != 1:
        return []
    (n, fps), = groups.items()
    if n == 0:
        return []
    have = {int(re.search(r"_shard(\d+)of\d+\.json$", os.path.basename(f)).group(1)) for f in fps}
    return [r for r in range(n) if r not in have]


def is_complete(source: str, policy: str, label: str, root: str | None = None) -> bool:
    """Every condition of the suite AND every shard of the run are in: only then is its rate a table number."""
    files = run_files(source, policy, label, root)
    if not files or missing_shards(files):
        return False
    return n_conditions(load(source, policy, label, root=root)) >= N_CONDITIONS[source]


def _n_states(files: list[str]) -> int:
    n = 0
    for f in files:
        try:
            with open(f) as fh:
                n += len(json.load(fh).get("stats", []))
        except (OSError, ValueError):
            pass
    return n


def pick_shard_set(files: list[str], verbose: bool = True) -> list[str]:
    """One complete shard set: the one covering the most states (ties -> more shards).

    For the end-of-run summary, where dropping a stale set is better than printing nothing. The
    table path uses :func:`load`, which refuses instead -- a table must not quietly pick.
    """
    groups = shard_sets(files)
    if len(groups) <= 1:
        return sorted(files)
    best = max(((nsh, fps, _n_states(fps)) for nsh, fps in groups.items()),
               key=lambda g: (g[2], g[0]))
    if verbose:
        print(f"[evalagg] WARN multiple shard-counts {sorted(groups)} for the same tag (same combo run "
              f"on 2 partitions) -> using of{best[0]} ({best[2]} states), dropping the rest to avoid "
              f"double-counting", flush=True)
    return sorted(best[1])


def run_files(source: str, policy: str, label: str, root: str | None = None) -> list[str]:
    """The result files of exactly this run: ``eval_<source>_<policy>[_baseonly]_<label>[_shardRofN].json``.

    The label must be the whole last name component: a substring match would let one label pull in the
    shards of every label that starts with it and average different arms into one row."""
    root = root or eval_dir()
    pat = re.compile(rf"^eval_{re.escape(source)}_{re.escape(policy)}_(?:baseonly_)?{re.escape(label)}"
                     rf"(?:_shard\d+of\d+)?\.json$")
    files = sorted(f for f in glob.glob(f"{root}/eval_{source}_{policy}_*.json") if pat.match(os.path.basename(f)))
    sharded = [f for f in files if "_shard" in os.path.basename(f)]
    return sharded or files


def load(source: str, policy: str, label: str, root: str | None = None) -> list[dict]:
    """Every shard of one (source, policy, label) run, refusing to mix shard counts."""
    files = run_files(source, policy, label, root)
    groups = shard_sets(files)
    if len(groups) > 1:
        raise SystemExit(f"[evalagg] {source}/{policy}/{label}: shard counts {sorted(groups)} mixed "
                         f"-- delete the stale set rather than averaging double-counted states")
    stats: list[dict] = []
    for f in files:
        with open(f) as fh:
            stats.extend(json.load(fh).get("stats", []))
    return stats


def rate(rows: list[dict], metric: str = "retrieval") -> float | None:
    """One rate over a flat list of episodes (decision 3)."""
    if metric not in METRICS:
        raise ValueError(f"metric {metric!r}: one of {METRICS}")
    key = "base_ok" if metric == "base" else "transport_success"
    # a run made with --skip-base has no frozen outcome, one made with --base-only none of RAAG: neither is a failure
    rows = [s for s in rows if s.get(key) is not None]
    if not rows:
        return None
    return 100.0 * sum(1 for s in rows if s.get(key)) / len(rows)


def column_rates(stats: list[dict], metric: str = "retrieval") -> dict[str, float]:
    """Per-column rate: rate within each condition, then mean over that column's conditions (decision 2; every
    aggregate is built from it)."""
    by_col: dict = defaultdict(lambda: defaultdict(list))
    for s in stats:
        by_col[s.get("column")][s.get("env_id")].append(s)
    out = {}
    for col, envs in by_col.items():
        rates = [r for r in (rate(v, metric) for v in envs.values()) if r is not None]
        if col and rates:
            out[col] = sum(rates) / len(rates)
    return out


def ood_rate(stats: list[dict], metric: str = "retrieval") -> float | None:
    """The table's OOD number: mean of the OOD columns (decision 1 + 2)."""
    cols = column_rates([s for s in stats if s.get("column") != "In-Dist"], metric)
    return sum(cols.values()) / len(cols) if cols else None


def n_conditions(stats: list[dict]) -> int:
    ood = [s for s in stats if s.get("column") != "In-Dist"]
    seen: dict = defaultdict(set)
    for s in ood:
        seen[s.get("column")].add(s.get("env_id"))
    return sum(len(v) for v in seen.values())


def row(source: str, policy: str, label: str, metric: str = "retrieval",
        root: str | None = None) -> dict | None:
    """A full table row: ID, the per-family cells, the OOD number, and completeness."""
    stats = load(source, policy, label, root=root)
    if not stats:
        return None
    ood = [s for s in stats if s.get("column") != "In-Dist"]
    fam_field = FAMILY_FIELD[source]
    cells = defaultdict(list)
    for s in ood:
        cells[s.get(fam_field)].append(s)
    return {
        "ID": rate([s for s in stats if s.get("column") == "In-Dist"], metric),
        **{k: rate(v, metric) for k, v in cells.items() if k},
        "OOD": ood_rate(stats, metric),
        "n_ep": len(ood),
        "n_cond": n_conditions(stats),
        "complete": is_complete(source, policy, label, root),
    }
