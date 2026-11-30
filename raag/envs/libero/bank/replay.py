"""A memory episode seen again: its recorded actions carried out from its official initial state, the front camera
rendered at every step, and the hand checked against the positions the memory holds for that episode. Only a replay
whose hand agrees with the memory's (``err_max_cm`` near 0) shows the memory's own episode.

    python -m raag.envs.libero.bank.replay --bank outputs/memory/libero/p2/raag_bank_10.npz --episode 169 \\
        --suite 10 --out outputs/runs/libero/replay/10_ep169

writes <out>.mp4 (the front camera, as the policy sees it) and <out>.json (the episode's task and init state, its
segments with the step each starts, converges and ends at, the replay's success and its hand error).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def episode_actions(B: dict, ep: int) -> dict:
    """An episode of a bank: its task and init state, its segments, its actions (from the step its first row points
    at to its end) and, per row, the step and the hand position recorded there."""
    segs = np.nonzero(np.asarray(B["s_ep"]) == ep)[0]
    if not len(segs):
        raise SystemExit(f"no episode {ep} in the bank")
    aidx = np.asarray(B["r_aidx"])
    rows = np.nonzero(np.isin(np.asarray(B["r_seg"]), segs))[0]
    lo, hi = int(aidx[rows].min()), int(np.asarray(B["r_aend"])[rows].max())
    step_of = lambda row: int(aidx[int(row)] - lo)   # noqa: E731  (a row's step in the episode)
    out_segs = [{"seg": int(s), "phase": int(B["s_phase"][s]), "obj": str(B["s_obj"][s]), "dst": str(B["s_dst"][s]),
                 "start": step_of(B["s_start"][s]), "loc": step_of(B["s_loc"][s]), "end": step_of(B["s_end"][s])}
                for s in segs]
    return {"task": int(B["s_task"][segs[0]]), "init": int(B["s_init"][segs[0]]), "segments": out_segs,
            "act": np.asarray(B["e_act"])[lo:hi].astype(np.float64), "row_step": aidx[rows] - lo,
            "row_hand": np.asarray(B["r_h"])[rows].astype(np.float64)}


def replay(a) -> None:
    import imageio

    from raag.envs.libero.tasks import load_suite, make_task_sim, reset_official, stable_int

    B = dict(np.load(a.bank, allow_pickle=True))
    E = episode_actions(B, a.episode)
    t, k = E["task"], E["init"]
    sim, inits = make_task_sim(load_suite(a.suite), a.suite, t)
    try:
        obs = reset_official(sim, inits[k], seed_base=stable_int("fb-reset", a.suite, t, k))
        frames, hand, done_at = [], [], None
        for i, act in enumerate(E["act"]):
            frames.append(sim.policy_obs(obs).image)
            hand.append(sim.eef_pos())
            obs, _, done, _ = sim.step(act)
            if done and done_at is None:
                done_at = i + 1
        frames.append(sim.policy_obs(obs).image)
    finally:
        sim.close()
    hand = np.asarray(hand)
    err = np.linalg.norm(hand[E["row_step"]] - E["row_hand"], axis=1) * 100
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimwrite(out.with_suffix(".mp4"), frames, fps=20)
    info = {"bank": str(a.bank), "suite": a.suite, "episode": a.episode, "task": t, "init": k,
            "instruction": sim.instruction, "steps": len(E["act"]), "success_step": done_at,
            "err_max_cm": round(float(err.max()), 4), "err_mean_cm": round(float(err.mean()), 4),
            "segments": E["segments"]}
    out.with_suffix(".json").write_text(json.dumps(info, indent=2))
    print(f"[replay] {a.suite} task {t} init {k} (episode {a.episode}): {len(E['act'])} steps, success at {done_at}, "
          f"hand vs memory max {info['err_max_cm']:.3f} cm, mean {info['err_mean_cm']:.3f} cm -> {out}.mp4")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--bank", required=True, help="a raag_bank_<suite>.npz")
    p.add_argument("--episode", type=int, required=True, help="the episode's index in the bank (s_ep)")
    p.add_argument("--suite", required=True, help="the LIBERO suite it was recorded on: spatial, object, goal, 10")
    p.add_argument("--out", required=True, help="the output path without its extension")
    replay(p.parse_args())


if __name__ == "__main__":
    main()
