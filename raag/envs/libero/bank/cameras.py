"""The front camera's side files of RAAG's memory, for the client's calib=auto / calib=stale_pose
(raag.envs.libero.client.calib):

    nominal  the front camera of every original LIBERO task, unperturbed (world -> pixel at things.SIZE, as
             frame_view reads it): raag_nominal_cams.npz beside a bank, keys "<suite>_<task>"
    anchors  the robot's parts as calibration targets (robot_anchors.npz): on nominal LIBERO with the exact front
             camera, recorded memory episodes replayed; every EVERY steps each robot body seen whole gives the middle
             of its pixels lifted to the world, carried into the body's own frame; a body's anchor is the median of its
             frames, kept if seen in >= KEEP_N frames that agree within KEEP_MAD (median distance to the anchor)

    python -m raag.envs.libero.bank.cameras nominal --out outputs/memory/libero/p1
    python -m raag.envs.libero.bank.cameras anchors --record outputs/memory/libero/record \\
        --out outputs/memory/libero/robot_anchors.npz
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from raag.envs.libero.tasks import MEM_INITS, SUITES

EVERY = 5
KEEP_N = 20


def nominal(a) -> None:
    from raag.envs.libero.tasks import load_suite, make_task_sim
    from raag.envs.libero.things import CAMERAS, camera_centre, camera_matrix

    f = Path(a.out) / "raag_nominal_cams.npz"
    out = dict(np.load(f)) if f.exists() else {}
    for s in a.suites:
        S = load_suite(s)
        for t in range(S.n_tasks):
            sim, _ = make_task_sim(S, s, t, render=False)
            sim.reset()
            out[f"{s}_{t}"] = camera_matrix(sim.inner.sim, CAMERAS[0])
            sim.close()
        print(f"[cams] {s}: {S.n_tasks} tasks; front camera centre {np.round(camera_centre(out[f'{s}_0']), 3)}",
              flush=True)
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez(f, **out)


def _robot_bodies(mj) -> dict[int, str]:
    from raag.envs.libero.things import ROBOT

    m = mj.model
    out = {}
    for b in range(m.nbody):
        n = m.body_id2name(int(b)) or ""
        if n.startswith(ROBOT):
            out[b] = n
    return out


def anchors(a) -> None:
    from raag.envs.libero.client.calib import KEEP_MAD, lift, whole
    from raag.envs.libero.tasks import first_frames
    from raag.envs.libero.things import frame_view

    items = []                                   # (a task's first recorded memory episode, of its first `per` tasks)
    for s in a.suites:
        for t in list(range(10))[: a.per]:
            f = next((g for k in range(MEM_INITS) for g in [Path(a.record) / s / f"task{t:02d}_i{k:02d}_nominal.npz"]
                      if g.exists()), None)
            if f is not None:
                items.append((s, t, int(f.stem.split("_i")[1].split("_")[0]), f))
    loc: dict[str, list] = {}
    nf = 0
    for (s, t, k, f), sim in first_frames(items):
        E = dict(np.load(f, allow_pickle=True))
        mj = sim.inner.sim                       # (after the reset: robosuite builds its simulator anew there)
        own = np.full(mj.model.ngeom, -1, np.int64)
        bodies = _robot_bodies(mj)
        gb = np.asarray(mj.model.geom_bodyid)
        for i, act in enumerate(E["act"]):
            if i % EVERY == 0:
                _, depth, _, cam, geoms = frame_view(mj, own)
                geom = geoms[0]
                ok = (geom >= 0) & (depth[0] < 3.0)
                body = np.where(ok, gb[np.clip(geom, 0, len(gb) - 1)], -1)
                H, W = body.shape
                nf += 1
                for b, n in bodies.items():
                    rows, cols = np.nonzero(body == b)
                    if not whole(rows, cols, H, W):
                        continue
                    c = lift(depth[0], cam[0], rows, cols).mean(0)
                    R = np.asarray(mj.data.body_xmat[b], np.float64).reshape(3, 3)
                    loc.setdefault(n, []).append(R.T @ (c - np.asarray(mj.data.body_xpos[b], np.float64)))
            sim.step(np.asarray(act, np.float64))
        print(f"[anchors] {s} task {t} init {k}: {len(E['act'])} steps; frames so far {nf}", flush=True)
    names, local = [], []
    for n, L in sorted(loc.items()):
        L = np.asarray(L)
        m = np.median(L, axis=0)
        mad = float(np.median(np.linalg.norm(L - m, axis=1)))
        keep = len(L) >= KEEP_N and mad <= KEEP_MAD
        print(f"  {n:34s} frames {len(L):4d}  spread (median) {100 * mad:5.2f} cm  {'kept' if keep else '-'}")
        if keep:
            names.append(n)
            local.append(m)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, names=np.asarray(names), local=np.asarray(local))
    print(f"[anchors] {len(names)} bodies kept of {len(loc)}, {nf} frames -> {out}")


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("nominal")
    q.add_argument("--out", required=True, help="the bank folder the file goes beside")
    q.add_argument("--suites", nargs="+", default=list(SUITES))
    q = sub.add_parser("anchors")
    q.add_argument("--record", default="outputs/memory/libero/record")
    q.add_argument("--suites", nargs="+", default=list(SUITES))
    q.add_argument("--per", type=int, default=3, help="recorded episodes per suite (its first tasks)")
    q.add_argument("--out", required=True)
    a = p.parse_args()
    {"nominal": nominal, "anchors": anchors}[a.cmd](a)


if __name__ == "__main__":
    main()
