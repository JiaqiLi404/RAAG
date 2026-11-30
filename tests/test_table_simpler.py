"""analysis.table_simpler: the four tasks' rates and their average, from the records of one run per task.

    pytest tests/test_table_simpler.py
"""
from __future__ import annotations

import json

import pytest

from analysis import table_simpler as T


def _write(root, label, task, frozen, raag):
    rows = [{"env_id": task, "column": task, "base_ok": f, "transport_success": r} for f, r in zip(frozen, raag)]
    path = root / f"eval_official_simpler-openvla_{label}_{task}.json"
    path.write_text(json.dumps({"stats": rows}), encoding="utf-8")


def test_the_average_is_over_the_tasks_not_the_episodes(tmp_path):
    for task, (f, r) in zip(T.TASKS, [(0, 6), (0, 12), (0, 0), (24, 24)]):
        _write(tmp_path, "openvla", task, [i < f for i in range(24)], [i < r for i in range(24)])
    rates = T.task_rates("simpler-openvla", "openvla", str(tmp_path))
    assert list(rates["frozen"].values()) == [0.0, 0.0, 0.0, 100.0]
    assert list(rates["with RAAG"].values()) == [25.0, 50.0, 0.0, 100.0]
    assert rates["_short"] == []


def test_a_missing_task_is_no_rate_and_a_short_one_is_named(tmp_path, capsys, monkeypatch):
    _write(tmp_path, "openvla", "spoon_cloth", [True] * 12, [True] * 12)
    monkeypatch.setattr("sys.argv", ["x", "--policy", "simpler-openvla", "--label", "openvla", "--eval-dir", str(tmp_path)])
    assert T.main() == 0
    out = capsys.readouterr().out
    assert "spoon_cloth (12 of 24)" in out
    assert out.splitlines()[2].split()[-1] == "--"      # no average without every task


@pytest.mark.parametrize("row", ["frozen", "with RAAG"])
def test_the_rows_are_named_for_a_reader(row):
    assert row in T.ROWS
