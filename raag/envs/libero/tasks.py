"""LIBERO tasks as the official clients run them: the suites' step limits, per-episode seeds, the official reset
(env.reset, the official init state with the controller's posture target left as the reset set it, 10 dummy steps),
and LIBERO-Plus's tasks."""

from __future__ import annotations

import ast
import contextlib
import functools
import hashlib
import io
import json
import os
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from raag.envs.libero.sim import DUMMY_ACTION, LiberoSim, setup_libero

PLUS = "_plus"                                               # LIBERO-Plus's suites: goal_plus, 10_plus, ...
# LIBERO-Plus's seven kinds of perturbation (one to a task), under the names its task_classification.json gives them
PLUS_KINDS = {"camera": "Camera Viewpoints", "robot": "Robot Initial States", "language": "Language Instructions",
              "light": "Light Conditions", "background": "Background Textures", "noise": "Sensor Noise",
              "layout": "Objects Layout"}
SUITES = ("spatial", "object", "goal", "10")             # LIBERO's four suites
MAX_STEPS = {"spatial": 220, "object": 280, "goal": 300, "10": 520}   # a LIBERO-Plus suite: its base suite's
SETTLE_STEPS = 10
MEM_INITS = 30                                               # RAAG's memory: init states 0 .. MEM_INITS - 1


def base_suite(name: str) -> str:
    """The suite a suite of LIBERO-Plus is made from (goal_plus -> goal; a suite of LIBERO's own: itself)."""
    if name.endswith(PLUS):
        return name[: -len(PLUS)]
    return name


def stable_int(*parts) -> int:
    """A seed that depends only on ``parts`` (not on the process, the shard or the evaluation order)."""
    return int.from_bytes(hashlib.sha256("|".join(map(str, parts)).encode()).digest()[:4], "little")


def load_suite(name: str):
    """A suite of LIBERO's (spatial, object, goal, 10; the LIBERO-Recovery copy) or of LIBERO-Plus's (goal_plus, ...)."""
    plus = name.endswith(PLUS)
    setup_libero("plus" if plus else "recovery")
    from libero.libero import benchmark

    if plus:   # (LIBERO-Plus keeps the suites' names and prints their order)
        with contextlib.redirect_stdout(io.StringIO()):
            return benchmark.get_benchmark_dict()[f"libero_{base_suite(name)}"]()
    return benchmark.get_benchmark_dict()[f"libero_{name}"]()


# ---------------------------------------------------------------------------------------------- LIBERO-Plus
# What a perturbation appends to the original task's name: _language_<n> (the instruction reworded), _table_<n> /
# _tb_<n> (background), _light_<n>, _add_<n> / _[moved_]level<l>_sample<j> (layout: things added; things moved) - and,
# cut off before these, _view_<five numbers>_initstate_<k>[_noise_<n>] (camera, robot start, sensor noise)
_PLUS_ADDED = re.compile(r"(_language_\d+|_table_\d+|_tb_\d+|_light_\d+|_add_\d+|_moved_level\d+_sample\d+"
                         r"|_level\d+_sample\d+)$")


def plus_base_name(name: str) -> str:
    """The original task a LIBERO-Plus task is made from, by its name."""
    return _PLUS_ADDED.sub("", name.split("_view_")[0])


@functools.lru_cache(maxsize=None)
def _task_map(path: str) -> dict:
    """A LIBERO package's libero_suite_task_map.py - one literal dictionary, suite -> task names - read as data."""
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    return ast.literal_eval(next(n.value for n in tree.body if isinstance(n, ast.Assign)))


@functools.lru_cache(maxsize=None)
def plus_meta(name: str) -> tuple[dict, ...]:
    """Per task of a LIBERO-Plus suite, in the suite's order: its ``name``, the ``kind`` of its perturbation (a key of
    PLUS_KINDS), its difficulty ``level`` (None where the benchmark gives none) and ``base_task``: the index of the
    original task it is made from. Read from the packages' files; no simulator."""
    from raag import paths

    key = f"libero_{base_suite(name)}"
    plus = Path(paths.path("LIBERO_PLUS_ROOT")) / "libero" / "libero" / "benchmark"
    with open(plus / "task_classification.json", encoding="utf-8") as f:
        rows = json.load(f)[key]
    assert [r["id"] for r in rows] == list(range(1, len(rows) + 1)), "task_classification.json: ids out of order"
    assert [r["name"] for r in rows] == _task_map(str(plus / "libero_suite_task_map.py"))[key], \
        "task_classification.json and libero_suite_task_map.py list different tasks"
    base = _task_map(str(Path(paths.path("LIBERO_RECOVERY_ROOT")) / "LIBERO" / "libero" / "libero"
                         / "benchmark" / "libero_suite_task_map.py"))[key]
    kind = {v: k for k, v in PLUS_KINDS.items()}
    return tuple({"name": r["name"], "kind": kind[r["category"]], "level": r.get("difficulty_level"),
                  "base_task": base.index(plus_base_name(r["name"]))} for r in rows)


def base_task(name: str, task_id: int) -> int:
    """The task of the base suite that a suite's task is made from: the same one, but in LIBERO-Plus (``plus_meta``)."""
    return plus_meta(name)[task_id]["base_task"] if name.endswith(PLUS) else task_id


def plus_subset(name: str, per: int = 0) -> list[int]:
    """Task ids of a LIBERO-Plus suite: every task, or (``per`` > 0) of each (kind, original task) cell the first
    ``per`` in an order drawn for that cell alone - the same tasks every time, a larger ``per`` holding a smaller's."""
    cells = defaultdict(list)
    for t, m in enumerate(plus_meta(name)):
        cells[(m["kind"], m["base_task"])].append(t)
    out = []
    for (kind, b), ids in cells.items():
        if per > 0:   # (a generator of its own, seeded by the cell: the placement's global one is left alone)
            order = np.random.RandomState(stable_int("plus", base_suite(name), kind, b)).permutation(len(ids))
            ids = [ids[i] for i in order[:per]]
        out += ids
    return sorted(out)


def task_bddl(task) -> str:
    from libero.libero import get_libero_path

    return os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)


def make_task_sim(suite, suite_name: str, task_id: int, *, render: bool = True) -> tuple[LiberoSim, np.ndarray]:
    """The simulator of one task (reused across its init states), placed by its own seed and sending the task's
    language as its package gives it, and the task's official init states."""
    task = suite.get_task(task_id)
    sim = LiberoSim(task_bddl(task), task.language, seed_base=stable_int("std", suite_name, task_id), render=render)
    return sim, suite.get_task_init_states(task_id)


def reset_official(sim: LiberoSim, init_state: np.ndarray, *, seed_base: int) -> dict:
    """``env.reset`` + the official init state (the controller's posture target untouched) + SETTLE_STEPS dummy steps."""
    sim.reset(seed_base=seed_base)
    obs = sim.env.set_init_state(init_state)
    for _ in range(SETTLE_STEPS):
        obs, _, _, _ = sim.step(DUMMY_ACTION)
    return obs


def first_frames(items):
    """For each item (suite, task, init, ...) in turn: its task's simulator (one for a run of items of the same task)
    reset to that official init state as the harness resets it -> yields (item, sim)."""
    cur, sim, inits = None, None, None
    try:
        for item in items:
            s, t, k = str(item[0]), int(item[1]), int(item[2])
            if (s, t) != cur:
                if sim is not None:
                    sim.close()
                sim, inits = make_task_sim(load_suite(s), s, t)
                cur = (s, t)
            reset_official(sim, inits[k], seed_base=stable_int("fb-reset", s, t, k))
            yield item, sim
    finally:
        if sim is not None:
            sim.close()
