"""RAAG's LIBERO memory (raag.envs.libero.bank.build): a bank built from synthetic recordings, and a smaller one
out of a built bank.

    pytest tests/test_libero_bank_subset.py
"""
from __future__ import annotations

import numpy as np

from raag.envs.libero.bank.build import calibrate, choose_episodes, subset


def _bank(n_tasks=3, eps_per_task=(5, 4, 2), seed=0):
    """A bank shaped as raag_bank.build makes one: per episode two segments (approach, carry) of a few rows each."""
    rng = np.random.default_rng(seed)
    r_rel, r_h, r_R, r_seg, r_aidx, r_aend, e_act = [], [], [], [], [], [], []
    s = {k: [] for k in ("task", "init", "ep", "phase", "obj", "dst", "o", "start", "end", "loc")}
    a_z, a_task, a_ep, a_init = [], [], [], []
    nrow = nact = ep = 0
    for t in range(n_tasks):
        for i in range(eps_per_task[t]):
            n = int(rng.integers(12, 20))
            a0 = nact
            e_act.append(rng.normal(size=(n, 7)))
            nact += n
            for ph, (lo, hi) in enumerate(((2, 6), (7, n - 1))):
                steps = np.arange(lo, hi + 1)
                k = len(s["task"])
                for key, v in (("task", t), ("init", i * 2), ("ep", ep), ("phase", ph), ("obj", f"o{t}"),
                               ("dst", f"d{t}"), ("o", rng.normal(size=3)), ("start", nrow),
                               ("end", nrow + len(steps) - 1), ("loc", nrow + 1)):
                    s[key].append(v)
                r_rel.append(rng.normal(size=(len(steps), 3)))
                r_h.append(rng.normal(size=(len(steps), 3)))
                r_R.append(rng.normal(size=(len(steps), 9)))
                r_seg.append(np.full(len(steps), k))
                r_aidx.append(a0 + steps)
                r_aend.append(np.full(len(steps), a0 + n))
                nrow += len(steps)
            a_z.append(rng.normal(size=(4, 6)))
            a_task.append(np.full(4, t))
            a_ep.append(np.full(4, ep))
            a_init.append(np.full(4, i * 2))
            ep += 1
    B = {"r_rel": np.concatenate(r_rel).astype(np.float32), "r_h": np.concatenate(r_h).astype(np.float32),
         "r_R": np.concatenate(r_R).astype(np.float32), "r_seg": np.concatenate(r_seg).astype(np.int32),
         "r_aidx": np.concatenate(r_aidx).astype(np.int64), "r_aend": np.concatenate(r_aend).astype(np.int64),
         "e_act": np.concatenate(e_act).astype(np.float32),
         "s_task": np.array(s["task"], np.int32), "s_init": np.array(s["init"], np.int32),
         "s_ep": np.array(s["ep"], np.int32), "s_phase": np.array(s["phase"], np.int8),
         "s_obj": np.array(s["obj"]), "s_dst": np.array(s["dst"]),
         "s_o": np.array(s["o"], np.float32).reshape(-1, 3), "s_start": np.array(s["start"], np.int64),
         "s_end": np.array(s["end"], np.int64), "s_loc": np.array(s["loc"], np.int64),
         "a_z": np.concatenate(a_z).astype(np.float16), "a_task": np.concatenate(a_task).astype(np.int32),
         "a_ep": np.concatenate(a_ep).astype(np.int32), "a_init": np.concatenate(a_init).astype(np.int32)}
    B.update(calibrate(B))
    return B


def _record(path, task, init, success=True, seed=0):
    """One recorded episode as eval_libero --raag-record writes it, of a one-move task: the hand goes to the bowl,
    closes at step 22, carries it to the plate and opens at step 45; a request every 5 steps."""
    rng = np.random.default_rng(seed)
    n, t = 60, np.arange(60)
    obj, dst = np.array([0.5, 0.1, 0.9]) + rng.normal(scale=0.02, size=3), np.array([0.3, -0.2, 0.9])
    way = [(0, [0.6, 0.3, 1.2]), (22, obj + [0, 0, 0.02]), (30, obj + [0, 0, 0.12]), (45, dst + [0, 0, 0.1]),
           (59, dst + [0, 0, 0.2])]
    p = np.stack([np.interp(t, [s for s, _ in way], [w[i] for _, w in way]) for i in range(3)], 1)
    p += rng.normal(scale=0.002, size=p.shape)
    a = 0.3 * np.sin(t / 20)
    R = np.stack([[[np.cos(x), -np.sin(x), 0], [np.sin(x), np.cos(x), 0], [0, 0, 1]] for x in a])
    hand = np.concatenate([p, R.reshape(n, 9), np.where((t >= 22) & (t < 45), 0.04, 0.08)[:, None]], 1)
    act = np.concatenate([rng.normal(scale=0.3, size=(n, 6)), np.where((t >= 22) & (t < 45), 1.0, -1.0)[:, None]], 1)
    req = np.arange(0, n, 5)
    k = len(req)
    np.savez_compressed(
        path, success=bool(success), suite="spatial", task=task, init=init, base_suite="spatial", base_task=task,
        hand=hand.astype(np.float32), act=act.astype(np.float32), dec_step=req.astype(np.int32),
        dec_z=rng.normal(size=(k, 8)).astype(np.float16), dec_pred=np.zeros(k, np.int16),
        dec_phase=(req >= 30).astype(np.int8), dec_obj=np.array(["bowl_1"] * k), dec_dst=np.array(["plate_1"] * k),
        dec_o=np.zeros((k, 3), np.float32), dec_oobj=(obj + rng.normal(scale=0.003, size=(k, 3))).astype(np.float32),
        dec_odst=(dst + rng.normal(scale=0.003, size=(k, 3))).astype(np.float32))


def test_a_bank_built_from_a_recording_is_pinned(tmp_path):
    import hashlib

    from raag.envs.libero.bank.build import build

    eps = [(0, 0, True), (0, 1, True), (0, 2, True), (0, 30, True), (1, 0, True), (1, 1, False), (1, 2, True),
           (1, 3, True)]
    files = []
    for j, (task, init, ok) in enumerate(eps):
        files.append(tmp_path / f"task{task:02d}_i{init:02d}_nominal.npz")
        _record(files[-1], task, init, ok, seed=j)
    B = build(files)                     # (init 30 is no memory's, and the failure is left out)
    assert (len(B["s_task"]), len(B["r_rel"]), len(B["e_act"]), len(B["a_z"])) == (12, 234, 360, 72)
    exact = sorted(k for k in B if k not in ("r_rel", "s_o") and not k.startswith("tau_"))
    h = hashlib.sha256()
    for k in exact:
        x = np.ascontiguousarray(B[k])
        h.update(f"{k}|{x.dtype.str}|{x.shape}".encode() + x.tobytes())
    assert h.hexdigest() == "11100c59aa3c931f02b966b0113b2d1ad55e615c2e9ab904bb048036d0458adf"
    assert np.allclose(B["r_rel"].astype(np.float64).sum(0), [-21.62668315, -23.93293319, -32.71344829], atol=1e-4)
    assert np.allclose(B["s_o"].astype(np.float64).sum(0), [4.81392428, -0.55981058, 10.78558034], atol=1e-5)
    assert B["s_loc"].tolist() == [20, 37, 59, 76, 98, 115, 137, 154, 176, 193, 215, 232]
    ref = calibrate({k: B[k] for k in B if not k.startswith("tau_")})
    for k in ref:
        np.testing.assert_array_equal(B[k], ref[k])


def test_episodes_are_shared_evenly_lowest_initial_states_first():
    B = _bank()
    # 7 over three tasks with 5 / 4 / 2 episodes: 3 + 2 + 2
    keep = choose_episodes(B["s_task"], B["s_init"], B["s_ep"], 7)
    assert keep == [0, 1, 2, 5, 6, 9, 10]
    # 10: the last task has only 2, the others take its share in turn (4 + 4 + 2)
    assert choose_episodes(B["s_task"], B["s_init"], B["s_ep"], 10) == [0, 1, 2, 3, 5, 6, 7, 8, 9, 10]


def test_keeping_every_episode_returns_the_same_bank():
    B = _bank()
    S = subset(B, 99)
    for k in B:
        if k in ("e_act", "r_aidx", "r_aend"):
            continue                    # (the steps before an episode's first request are not kept: re-based)
        np.testing.assert_array_equal(S[k], B[k], err_msg=k)
    for row in range(len(B["r_rel"])):
        np.testing.assert_array_equal(S["e_act"][S["r_aidx"][row]:S["r_aend"][row]],
                                      B["e_act"][B["r_aidx"][row]:B["r_aend"][row]])


def test_a_smaller_bank_keeps_each_kept_row_whole_and_recalibrates():
    B = _bank()
    S = subset(B, 6)
    keep = set(choose_episodes(B["s_task"], B["s_init"], B["s_ep"], 6))
    assert set(S["s_ep"].tolist()) == keep and set(S["a_ep"].tolist()) == keep
    old_rows = np.nonzero(np.isin(B["s_ep"], sorted(keep))[B["r_seg"]])[0]
    assert len(old_rows) == len(S["r_rel"])
    for new, old in enumerate(old_rows):
        np.testing.assert_array_equal(S["r_rel"][new], B["r_rel"][old])
        np.testing.assert_array_equal(S["e_act"][S["r_aidx"][new]:S["r_aend"][new]],
                                      B["e_act"][B["r_aidx"][old]:B["r_aend"][old]])
        assert S["s_ep"][S["r_seg"][new]] == B["s_ep"][B["r_seg"][old]]
    for s in range(len(S["s_task"])):          # a segment's rows are its own, contiguous, its endpoint inside
        rows = np.arange(S["s_start"][s], S["s_end"][s] + 1)
        assert np.all(S["r_seg"][rows] == s) and S["s_start"][s] <= S["s_loc"][s] <= S["s_end"][s]
    ref = calibrate({k: S[k] for k in S if not k.startswith("tau_")})
    for k in ref:
        np.testing.assert_array_equal(S[k], ref[k])


def test_merging_banks_keeps_the_base_tasks_as_they_were_and_adds_the_others():
    from raag.envs.libero.bank.build import merge, only_tasks

    def bank(task_of_ep, rows=4, seed=0):
        rng = np.random.default_rng(seed)
        S, R, A = [], [], []
        for e, task in enumerate(task_of_ep):
            for ph in (0, 1):
                S.append((task, e, e, ph))
                R.append(rng.normal(size=(rows, 3)))
            A.append((task, e))
        n = len(S)
        B = {"s_task": np.array([s[0] for s in S], np.int32), "s_init": np.array([s[1] for s in S], np.int32),
             "s_ep": np.array([s[2] for s in S], np.int32), "s_phase": np.array([s[3] for s in S], np.int8),
             "s_obj": np.array(["a"] * n), "s_dst": np.array(["b"] * n), "s_o": rng.normal(size=(n, 3)).astype(np.float32),
             "s_start": np.arange(n) * rows, "s_end": np.arange(n) * rows + rows - 1, "s_loc": np.arange(n) * rows + 1,
             "r_rel": np.concatenate(R).astype(np.float32), "r_h": np.concatenate(R).astype(np.float32),
             "r_R": np.tile(np.eye(3).reshape(-1), (n * rows, 1)).astype(np.float32),
             "r_seg": np.repeat(np.arange(n), rows).astype(np.int32),
             "r_aidx": np.arange(n * rows).astype(np.int64), "r_aend": np.full(n * rows, n * rows).astype(np.int64),
             "e_act": rng.normal(size=(n * rows, 7)).astype(np.float32),
             "a_z": rng.normal(size=(3 * len(A), 4)).astype(np.float16),
             "a_task": np.repeat([a[0] for a in A], 3).astype(np.int32),
             "a_ep": np.repeat([a[1] for a in A], 3).astype(np.int32),
             "a_init": np.repeat([a[1] for a in A], 3).astype(np.int32)}
        B.update(calibrate(B))
        return B

    A = bank([0, 0, 0, 1, 1, 1])
    B = bank([1, 1, 2, 2, 2, 3, 3], seed=1)
    M = merge(A, B)
    na = len(A["s_task"])
    for k in ("s_task", "s_init", "s_ep", "s_o", "s_start", "s_end", "s_loc"):   # (the base's own, unchanged)
        assert np.array_equal(M[k][:na], A[k]), k
    assert np.array_equal(M["tau_ret_ds"], A["tau_ret_ds"]) and np.array_equal(M["tau_emb_ds"], A["tau_emb_ds"])
    assert sorted(set(M["s_task"].tolist())) == [0, 1, 2, 3]
    assert (M["s_task"] == 1).sum() == (A["s_task"] == 1).sum()                # (task 1: the base's only)
    Bo = only_tasks(B, {2, 3})
    assert np.allclose(M["tau_ret"][2], Bo["tau_ret"][2], equal_nan=True)
    # every added segment's rows and actions are its own, moved along
    for s in range(na, len(M["s_task"])):
        rows = np.arange(M["s_start"][s], M["s_end"][s] + 1)
        assert np.all(M["r_seg"][rows] == s)
        sb = s - na
        assert np.allclose(M["r_rel"][rows], Bo["r_rel"][Bo["s_start"][sb]:Bo["s_end"][sb] + 1])
        assert np.allclose(M["e_act"][M["r_aidx"][rows]], Bo["e_act"][Bo["r_aidx"][Bo["s_start"][sb]:Bo["s_end"][sb] + 1]])
    assert len(set(M["s_ep"][:na].tolist()) & set(M["s_ep"][na:].tolist())) == 0
