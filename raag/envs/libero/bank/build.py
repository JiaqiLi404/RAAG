"""RAAG's memory for raag.envs.libero.client.raag, from the frozen policy's episodes recorded through RAAG's request
(scripts.eval_libero --raag-record): one raag_bank_<suite>.npz per suite.

    build    the successful episodes of init states 0 .. MEM_INITS - 1; per episode and goal predicate two segments:
               approach  from the release of the thing carried before (or the start) to the hand's close onset on
                         this thing; the relation is the thing's seen middle (the median over the segment's requests)
                         in the grip site's frame, every step;
               carry     from the first request holding it to the step the hand is told to open (else the episode's
                         end); the relation is the destination's seen middle in the grip site's frame.
             A segment's localisation endpoint is its first step within DELTA of its interaction endpoint's relation.
             The gate's taus: tau_emb[task, k-1] the 95th percentile, over the task's anchors (z of every request of
             its successful episodes), of the mean distance to the k nearest anchors of other episodes; tau_ret[task,
             phase] the 95th percentile of the leave-one-episode-out retrieval distance among the task's segment steps
             of that phase; tau_emb_ds / tau_ret_ds the same over all the suite's tasks (what the client reads).
    subset   a given number of a bank's successful episodes, shared evenly over its tasks, each task's lowest initial
             states first; everything derived from the episodes rebuilt for the ones kept, the taus recalibrated.
    merge    a base bank's tasks exactly as they are, plus another bank's segments of the tasks the base lacks (with
             their own per-task taus; --episodes first keeps that many of them as subset does).

    python -m raag.envs.libero.bank.build build --record outputs/memory/libero/record --out outputs/memory/libero/v1
    python -m raag.envs.libero.bank.build subset --bank outputs/memory/libero/v1 --out outputs/memory/libero/p1 \
        --suite spatial --episodes 170
    python -m raag.envs.libero.bank.build merge --base outputs/memory/libero/v3 --add outputs/memory/libero/rec_p2 \
        --suite 10 --episodes 88 --out outputs/memory/libero/p2
The memory sizes p1 / p2 keep: spatial 170, object 152, goal 40 (+ 6 of the pplan task), 10 236 successful episodes.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np

from raag.envs.libero.tasks import MEM_INITS, SUITES

DELTA = 0.04         # m: the interaction stage's radius (the client's delta)
KMAX = 5             # nearest anchors tau_emb is calibrated for (k = 1 .. KMAX)
_SEG = ("s_task", "s_init", "s_ep", "s_phase", "s_obj", "s_dst", "s_o", "s_start", "s_end", "s_loc")
_ROW = ("r_rel", "r_h", "r_R", "r_seg", "r_aidx", "r_aend")
_ANC = ("a_z", "a_task", "a_ep", "a_init")
_TAUS = ("tau_emb", "tau_ret", "tau_emb_ds", "tau_ret_ds")


def segments_of(E: dict) -> list[dict]:
    """The approach and carry segments of one recorded episode (see the module's docstring)."""
    hand, act = E["hand"], E["act"]
    n = min(len(hand), len(act))
    if n == 0:
        return []
    p, R = hand[:n, :3].astype(np.float64), hand[:n, 3:12].astype(np.float64).reshape(n, 3, 3)
    grip = act[:n, 6]
    out = []
    preds = sorted({int(x) for x in E["dec_pred"] if int(x) >= 0})
    dp, dph, dst = np.asarray(E["dec_pred"]), np.asarray(E["dec_phase"]), np.asarray(E["dec_step"])
    for i in preds:
        held = np.nonzero((dp == i) & (dph == 1))[0]          # (the requests while its thing was in the hand)
        if len(held) == 0:
            continue
        d_hold = int(held[0])
        for phase in (0, 1):
            if phase == 0:
                # the approach: from the release of the thing carried before (or the start) to this thing's grasp
                prior = np.nonzero((dp[:d_hold] == i) & (dph[:d_hold] == 0))[0]
                if len(prior) == 0:
                    continue
                h = min(int(dst[d_hold]), n - 1)
                c = grip[:h + 1] > 0
                on = np.nonzero(c & ~np.concatenate([[False], c[:-1]]))[0]
                if len(on) == 0:
                    continue
                e = int(on[-1])                                # (its grasp: the last close onset before it is held)
                prev = np.nonzero((dph[:d_hold] == 1) & (dp[:d_hold] != i))[0]   # (another thing carried before)
                if len(prev):
                    t_last = int(dst[prev[-1]])
                    opened = np.nonzero(grip[t_last:e] < 0)[0]
                    s0 = t_last + int(opened[0]) if len(opened) else t_last
                else:
                    s0 = 0
                if s0 >= e:
                    continue
                o = np.nanmedian(E["dec_oobj"][prior], axis=0)  # (the thing stands still until grasped)
                if not np.all(np.isfinite(o)):
                    continue
                steps = np.arange(s0, e + 1)
                rel = np.einsum("tji,tj->ti", R[steps], o[None] - p[steps])
                d_end = np.linalg.norm(rel - rel[-1], axis=1)
                loc = int(np.nonzero(d_end < DELTA)[0][0])
                out.append({"pred": i, "phase": 0, "obj": str(E["dec_obj"][prior[0]]), "dst": str(E["dec_dst"][prior[0]]),
                            "o": o, "steps": steps, "rel": rel, "loc": loc})
                continue
            else:
                end = d_hold
                while end + 1 < len(dp) and ((dp[end + 1] == i and dph[end + 1] == 1) or dp[end + 1] < 0):
                    end += 1
                idx = np.arange(d_hold, end + 1)
            sel = idx[(dp[idx] == i) & (dph[idx] == phase)]
            s0 = int(dst[sel[0]])
            if s0 < 0 or s0 >= n:
                continue
            # the carry's interaction endpoint: the first open command, else (a success ends it) the last step
            ev = np.nonzero(grip[s0:] < 0)[0]
            if len(ev) == 0 and not bool(E["success"]):
                continue
            e = s0 + int(ev[0]) if len(ev) else n - 1
            o = np.nanmedian(E["dec_odst"][sel], axis=0)
            if not np.all(np.isfinite(o)):
                continue
            steps = np.arange(s0, e + 1)
            rel = np.einsum("tji,tj->ti", R[steps], o[None] - p[steps])   # R^T (o - p)
            d_end = np.linalg.norm(rel - rel[-1], axis=1)
            loc = int(np.nonzero(d_end < DELTA)[0][0])
            out.append({"pred": i, "phase": phase, "obj": str(E["dec_obj"][sel[0]]), "dst": str(E["dec_dst"][sel[0]]),
                        "o": o, "steps": steps, "rel": rel, "loc": loc})
    return out


def build(files: list[Path]) -> dict:
    r_rel, r_h, r_R, r_seg, r_aidx, r_aend, e_act = [], [], [], [], [], [], []
    s_task, s_init, s_ep, s_phase, s_obj, s_dst, s_o, s_start, s_end, s_loc = ([] for _ in range(10))
    a_z, a_task, a_ep, a_init = [], [], [], []
    nrow = nact = 0
    for ep, f in enumerate(files):
        E = dict(np.load(f, allow_pickle=True))
        if not bool(E["success"]) or int(E["init"]) >= MEM_INITS:
            continue
        task = int(E["base_task"])
        hand, act = E["hand"], E["act"]
        n = min(len(hand), len(act))
        a0 = nact
        e_act.append(act[:n])
        nact += n
        for sg in segments_of(E):
            steps = sg["steps"]
            k = len(s_task)
            s_task.append(task)
            s_init.append(int(E["init"]))
            s_ep.append(ep)
            s_phase.append(sg["phase"])
            s_obj.append(sg["obj"])
            s_dst.append(sg["dst"])
            s_o.append(sg["o"])
            s_start.append(nrow)
            s_end.append(nrow + len(steps) - 1)
            s_loc.append(nrow + sg["loc"])
            r_rel.append(sg["rel"])
            r_h.append(hand[steps, :3])
            r_R.append(hand[steps, 3:12])
            r_seg.append(np.full(len(steps), k))
            r_aidx.append(a0 + steps)
            r_aend.append(np.full(len(steps), a0 + n))
            nrow += len(steps)
        z = E["dec_z"].astype(np.float32)
        if z.ndim == 2 and z.shape[1] > 1:
            a_z.append(z)
            a_task.append(np.full(len(z), task))
            a_ep.append(np.full(len(z), ep))
            a_init.append(np.full(len(z), int(E["init"])))
    cat = lambda xs, shape=(0,): np.concatenate(xs) if xs else np.zeros(shape)  # noqa: E731
    B = {"r_rel": cat(r_rel, (0, 3)).astype(np.float32), "r_h": cat(r_h, (0, 3)).astype(np.float32),
         "r_R": cat(r_R, (0, 9)).astype(np.float32), "r_seg": cat(r_seg).astype(np.int32),
         "r_aidx": cat(r_aidx).astype(np.int64), "r_aend": cat(r_aend).astype(np.int64),
         "e_act": cat(e_act, (0, 7)).astype(np.float32),
         "s_task": np.array(s_task, np.int32), "s_init": np.array(s_init, np.int32), "s_ep": np.array(s_ep, np.int32),
         "s_phase": np.array(s_phase, np.int8), "s_obj": np.array(s_obj), "s_dst": np.array(s_dst),
         "s_o": np.array(s_o, np.float32).reshape(-1, 3), "s_start": np.array(s_start, np.int64),
         "s_end": np.array(s_end, np.int64), "s_loc": np.array(s_loc, np.int64),
         "a_z": cat(a_z, (0, 1)).astype(np.float16), "a_task": cat(a_task).astype(np.int32),
         "a_ep": cat(a_ep).astype(np.int32), "a_init": cat(a_init).astype(np.int32)}
    B.update(calibrate(B))
    return B


def calibrate(B: dict, cap: int = 4000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    T = int(max(B["s_task"].max(initial=-1), B["a_task"].max(initial=-1))) + 1
    tau_emb = np.full((T, KMAX), np.nan, np.float32)
    pool_emb = [[] for _ in range(KMAX)]                           # (all tasks': the dataset's own percentile)
    for t in range(T):
        idx = np.nonzero(B["a_task"] == t)[0]
        if len(idx) < 2:
            continue
        Z, ep = B["a_z"][idx].astype(np.float32), B["a_ep"][idx]
        q = np.arange(len(idx)) if len(idx) <= cap else rng.choice(len(idx), cap, replace=False)   # (local rows)
        sq = (Z ** 2).sum(1)
        D = np.sqrt(np.maximum(sq[q, None] + sq[None] - 2 * Z[q] @ Z.T, 0))
        D[ep[q, None] == ep[None]] = np.inf                       # (other episodes only)
        Ds = np.sort(D, axis=1)[:, :KMAX]
        for k in range(1, KMAX + 1):
            v = Ds[:, :k].mean(1)
            v = v[np.isfinite(v)]
            if len(v):
                tau_emb[t, k - 1] = np.percentile(v, 95)
                pool_emb[k - 1].append(v)
    tau_ret = np.full((T, 2), np.nan, np.float32)
    pool_ret = [[], []]
    rel = B["r_rel"]
    for t in range(T):
        for ph in (0, 1):
            ss = np.nonzero((B["s_task"] == t) & (B["s_phase"] == ph))[0]
            if len(ss) < 2:
                continue
            ds = []
            for s in ss:
                same = [x for x in ss if B["s_obj"][x] == B["s_obj"][s] and B["s_dst"][x] == B["s_dst"][s]
                        and B["s_ep"][x] != B["s_ep"][s]]
                if not same:
                    continue
                mine = np.arange(B["s_start"][s], B["s_end"][s] + 1)
                other = np.concatenate([np.arange(B["s_start"][x], B["s_end"][x] + 1) for x in same])
                d = np.linalg.norm(rel[mine][:, None] - rel[other][None], axis=2).min(1)
                ds.append(d)
            if ds:
                tau_ret[t, ph] = np.percentile(np.concatenate(ds), 95)
                pool_ret[ph] += ds
    # one tau per dataset, fixed within it (what the client reads)
    pct = lambda xs: np.float32(np.percentile(np.concatenate(xs), 95)) if xs else np.float32(np.nan)  # noqa: E731
    return {"tau_emb": tau_emb, "tau_ret": tau_ret, "tau_emb_ds": np.array([pct(x) for x in pool_emb], np.float32),
            "tau_ret_ds": np.array([pct(x) for x in pool_ret], np.float32)}


def choose_episodes(s_task, s_init, s_ep, n: int) -> list[int]:
    """The episode ids kept: ``n`` in all, shared evenly over the tasks, each task's lowest initial states first."""
    by_task: dict[int, list[tuple[int, int]]] = {}
    for t, i, e in sorted({(int(t), int(i), int(e)) for t, i, e in zip(s_task, s_init, s_ep)}):
        by_task.setdefault(t, []).append((i, e))
    tasks = sorted(by_task)
    if not tasks:
        return []
    quota = {t: n // len(tasks) + (1 if k < n % len(tasks) else 0) for k, t in enumerate(tasks)}
    take = {t: min(quota[t], len(by_task[t])) for t in tasks}
    spare = n - sum(take.values())
    while spare > 0:                                   # a task short of its share: the least-served others take it
        room = [t for t in tasks if take[t] < len(by_task[t])]
        if not room:
            break
        take[min(room, key=lambda t: (take[t], t))] += 1
        spare -= 1
    return sorted(e for t in tasks for _, e in by_task[t][: take[t]])


def subset(B: dict, n_episodes: int) -> dict:
    """The bank ``B`` (raag_bank's arrays) restricted to ``n_episodes`` of its episodes, taus recalibrated."""
    return keep_episodes(B, set(choose_episodes(B["s_task"], B["s_init"], B["s_ep"], int(n_episodes))))


def keep_episodes(B: dict, keep: set[int]) -> dict:
    """The bank ``B`` restricted to the episodes ``keep`` (their ids, s_ep), taus recalibrated."""
    ks = np.isin(B["s_ep"], sorted(keep))                       # segments kept
    kr = ks[B["r_seg"]]                                         # rows kept
    row_new = np.cumsum(kr) - 1                                 # old row -> new row (where kept)
    seg_new = np.cumsum(ks) - 1
    out = {k: np.asarray(B[k]) for k in B if k not in _TAUS}
    for k in ("s_task", "s_init", "s_ep", "s_phase", "s_obj", "s_dst", "s_o"):
        out[k] = out[k][ks]
    for k in ("s_start", "s_end", "s_loc"):
        out[k] = row_new[np.asarray(B[k])[ks]].astype(np.int64)
    for k in ("r_rel", "r_h", "r_R"):
        out[k] = out[k][kr]
    out["r_seg"] = seg_new[np.asarray(B["r_seg"])[kr]].astype(np.int32)
    # actions: every kept episode's range, from the first step any of its rows points at to the episode's end
    ep_of_row = np.asarray(B["s_ep"])[np.asarray(B["r_seg"])][kr]
    aidx, aend = np.asarray(B["r_aidx"])[kr], np.asarray(B["r_aend"])[kr]
    new_aidx, new_aend, acts, at = np.zeros_like(aidx), np.zeros_like(aend), [], 0
    for e in sorted(keep):
        m = ep_of_row == e
        if not m.any():
            continue
        lo, hi = int(aidx[m].min()), int(aend[m].max())
        acts.append(np.asarray(B["e_act"])[lo:hi])
        new_aidx[m], new_aend[m] = aidx[m] - lo + at, aend[m] - lo + at
        at += hi - lo
    out["r_aidx"], out["r_aend"] = new_aidx.astype(np.int64), new_aend.astype(np.int64)
    out["e_act"] = (np.concatenate(acts) if acts else np.zeros((0, np.asarray(B["e_act"]).shape[1]))).astype(np.float32)
    ka = np.isin(B["a_ep"], sorted(keep))
    for k in _ANC:
        out[k] = out[k][ka]
    out.update(calibrate(out))
    return out


def only_tasks(B: dict, tasks: set[int]) -> dict:
    """The bank B restricted to the episodes of ``tasks`` (taus recalibrated over what is left)."""
    eps = {int(e) for t, e in zip(B["s_task"], B["s_ep"]) if int(t) in tasks}
    return keep_episodes(B, eps) if eps else {}


def merge(A: dict, B: dict) -> dict:
    """The base bank A with bank B's segments of the tasks A lacks (see the module's docstring)."""
    new = sorted({int(t) for t in B["s_task"]} - {int(t) for t in A["s_task"]})
    B = only_tasks(B, set(new)) if new else {}
    if not B:
        return {k: np.asarray(v) for k, v in A.items()}
    nr, ns, na = len(A["r_rel"]), len(A["s_task"]), len(A["e_act"])
    ep0 = int(max(np.max(A["s_ep"], initial=-1), np.max(A["a_ep"], initial=-1))) + 1
    out = {}
    for k in _SEG + _ROW + _ANC + ("e_act",):
        a, b = np.asarray(A[k]), np.asarray(B[k])
        if k in ("s_start", "s_end", "s_loc"):
            b = b + nr
        elif k == "r_seg":
            b = b + ns
        elif k in ("r_aidx", "r_aend"):
            b = b + na
        elif k in ("s_ep", "a_ep"):
            b = b + ep0
        if k in ("s_obj", "s_dst"):                    # (strings: the wider of the two)
            out[k] = np.concatenate([a.astype(str), b.astype(str)])
        else:
            out[k] = np.concatenate([a, b.astype(a.dtype)]) if len(b) else a
    T = int(max(np.asarray(A["tau_emb"]).shape[0], np.asarray(B["tau_emb"]).shape[0], max(new) + 1))
    for k in ("tau_emb", "tau_ret"):
        a, b = np.asarray(A[k]), np.asarray(B[k])
        t = np.full((T, a.shape[1]), np.nan, a.dtype)
        t[: len(a)] = a
        for task in new:
            if task < len(b):
                t[task] = b[task]
        out[k] = t
    for k in ("tau_emb_ds", "tau_ret_ds"):            # (the dataset's: the base's, as the client read them)
        out[k] = np.asarray(A[k])
    return out


def _load(folder, suite: str) -> dict:
    return dict(np.load(Path(folder) / f"raag_bank_{suite}.npz", allow_pickle=True))


def _save(out: Path, suite: str, B: dict) -> None:
    """Whole or not at all (a client may be reading the old file): written aside, then renamed."""
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / f".raag_bank_{suite}.tmp.npz"
    np.savez_compressed(tmp, **B)
    tmp.replace(out / f"raag_bank_{suite}.npz")


def _side_files(src: Path, out: Path) -> None:
    """The bank's front cameras (raag_nominal_cams.npz) beside the new one, unless already there."""
    cams = src / "raag_nominal_cams.npz"
    if cams.exists() and not (out / cams.name).exists():
        shutil.copy2(cams, out / cams.name)


def _build_cmd(a) -> None:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for suite in a.suites:
        files = sorted((Path(a.record) / suite).glob("*.npz"))
        if not files:
            continue
        B = build(files)
        _save(out, suite, B)
        succ = sum(bool(np.load(f, allow_pickle=True)["success"]) for f in files)
        print(f"[bank] {suite}: {len(files)} episodes ({succ} succeeded), {len(B['s_task'])} segments "
              f"({int((B['s_phase'] == 0).sum())} approach / {int((B['s_phase'] == 1).sum())} carry), "
              f"{len(B['r_rel'])} rows, {len(B['a_z'])} anchors; tau_emb(k=2) median "
              f"{np.nanmedian(B['tau_emb'][:, 1]):.3f}; tau_ret median approach {np.nanmedian(B['tau_ret'][:, 0]):.3f} "
              f"carry {np.nanmedian(B['tau_ret'][:, 1]):.3f}", flush=True)


def _subset_cmd(a) -> None:
    src, out = Path(a.bank), Path(a.out)
    B = _load(src, a.suite)
    S = subset(B, a.episodes)
    _save(out, a.suite, S)
    _side_files(src, out)
    eps = {(int(t), int(e)) for t, e in zip(S["s_task"], S["s_ep"])}
    per = {t: sum(1 for tt, _ in eps if tt == t) for t in sorted({t for t, _ in eps})}
    print(f"[subset] {a.suite}: {len(set(B['s_ep'].tolist()))} -> {len(eps)} episodes {per}, "
          f"{len(B['s_task'])} -> {len(S['s_task'])} segments, {len(B['r_rel'])} -> {len(S['r_rel'])} rows, "
          f"{len(B['a_z'])} -> {len(S['a_z'])} anchors; tau_ret_ds {np.round(B['tau_ret_ds'], 4).tolist()} -> "
          f"{np.round(S['tau_ret_ds'], 4).tolist()}, tau_emb_ds(k=2) {float(B['tau_emb_ds'][1]):.3f} -> "
          f"{float(S['tau_emb_ds'][1]):.3f}", flush=True)


def _merge_cmd(a) -> None:
    base, out = Path(a.base), Path(a.out)
    A, B = _load(base, a.suite), _load(a.add, a.suite)
    new = sorted({int(t) for t in B["s_task"]} - {int(t) for t in A["s_task"]})
    B = only_tasks(B, set(new)) if new else {}
    if B and a.episodes:
        B = subset(B, a.episodes)
    M = merge(A, B) if B else A
    _save(out, a.suite, M)
    _side_files(base, out)
    eps = {(int(t), int(e)) for t, e in zip(M["s_task"], M["s_ep"])}
    per = {t: sum(1 for tt, _ in eps if tt == t) for t in sorted({t for t, _ in eps})}
    print(f"[merge] {a.suite}: base {len(set(A['s_ep'].tolist()))} episodes + added tasks {new} -> "
          f"{len(eps)} episodes {per}, {len(M['s_task'])} segments, {len(M['r_rel'])} rows, {len(M['a_z'])} anchors; "
          f"tau_ret_ds {np.round(M['tau_ret_ds'], 4).tolist()} (the base's)", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("build")
    q.add_argument("--record", required=True, help="eval_libero --raag-record's folder (<suite>/<scene>.npz)")
    q.add_argument("--out", required=True)
    q.add_argument("--suites", nargs="+", default=list(SUITES), help="build only these (the others' files untouched)")
    q = sub.add_parser("subset")
    q.add_argument("--bank", required=True, help="the folder of the bank to take from (raag_bank_<suite>.npz)")
    q.add_argument("--out", required=True)
    q.add_argument("--suite", required=True)
    q.add_argument("--episodes", type=int, required=True, help="successful episodes kept in all")
    q = sub.add_parser("merge")
    q.add_argument("--base", required=True, help="the bank folder whose tasks stay as they are")
    q.add_argument("--add", required=True, help="the bank folder whose other tasks are added")
    q.add_argument("--suite", required=True)
    q.add_argument("--episodes", type=int, default=0, help="the added bank's successful episodes kept (0: all)")
    q.add_argument("--out", required=True)
    a = p.parse_args()
    {"build": _build_cmd, "subset": _subset_cmd, "merge": _merge_cmd}[a.cmd](a)


if __name__ == "__main__":
    main()
