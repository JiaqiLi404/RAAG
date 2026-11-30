"""raag.evaluation.aggregate: the table's rates (also when a run skipped the frozen arm: --skip-base records base_ok None) and the
completeness of a sharded run.

    pytest tests/test_aggregate.py
"""
from __future__ import annotations

from raag.evaluation import aggregate


def _row(env, col, base, raag):
    return {"env_id": env, "column": col, "base_ok": base, "transport_success": raag}


def test_a_skipped_frozen_arm_is_not_counted_as_a_failure():
    rows = [_row("A", "Vision", None, True), _row("A", "Vision", None, False)]
    assert aggregate.rate(rows, "base") is None
    assert aggregate.rate(rows, "retrieval") == 50.0
    assert aggregate.column_rates(rows, "base") == {}
    assert aggregate.ood_rate(rows, "base") is None
    assert aggregate.ood_rate(rows, "retrieval") == 50.0


def test_measured_frozen_outcomes_keep_their_rates():
    rows = [_row("A", "Vision", True, True), _row("A", "Vision", False, False),
            _row("B", "Semantic", True, False), _row("B", "Semantic", True, True)]
    assert aggregate.column_rates(rows, "base") == {"Vision": 50.0, "Semantic": 100.0}
    assert aggregate.ood_rate(rows, "base") == 75.0
    assert aggregate.ood_rate(rows, "retrieval") == 50.0


def test_a_run_is_complete_only_with_every_shard(tmp_path):
    import json

    def write(shard, envs):
        rows = [_row(e, "Vision", None, True) for e in envs]
        (tmp_path / f"eval_failure_bench_p_lab_shard{shard}of4.json").write_text(json.dumps({"stats": rows}))

    envs = [f"E{i}" for i in range(13)]            # (every shard of FailureBench sees every condition)
    for r in range(3):
        write(r, envs)
    files = aggregate.run_files("failure_bench", "p", "lab", root=str(tmp_path))
    assert aggregate.missing_shards(files) == [3]
    assert aggregate.n_conditions(aggregate.load("failure_bench", "p", "lab", root=str(tmp_path))) == 13
    assert not aggregate.is_complete("failure_bench", "p", "lab", root=str(tmp_path))
    write(3, envs)
    assert aggregate.is_complete("failure_bench", "p", "lab", root=str(tmp_path))
