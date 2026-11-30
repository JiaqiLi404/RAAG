"""Evaluation of one policy on one LIBERO suite: nominal episodes from the official initial states.

The policy runs behind its server, which speaks openpi's websocket protocol (pi0.5 or pi0 through
raag.envs.libero.serving.openpi_server, OpenVLA-OFT through raag.envs.libero.serving.oft_server with ``--replan 8``).
The client is RAAG (raag.envs.libero.client.raag, its options in ``--raag-opts``, its memory ``--raag-bank``) on top
of that frozen policy; without a memory, or with gate=9, it runs the frozen policy's own chunks. ``--raag-config``
names a method (config/libero/<name>.yaml: frozen, paper, improved) instead of hand-built options.
The suite is one of LIBERO's or one of LIBERO-Plus (one episode a task: ``--n-init 1``; ``--plus-per`` chooses its
tasks). Per (task, official init state) one episode, run to ``--extend`` times the suite's
step limit; it records whether and when the task was done (``success_official``: within the limit itself) and the goal
predicates' progress.

    python -m scripts.eval_libero --suite 10 --tag nom --n-init 50 --raag-config improved --server 127.0.0.1:8000
Results: outputs/runs/libero/<policy>/<tag>/<suite>/episodes.shard<i>of<n>.jsonl (the output tree of raag.paths),
one row per episode,
scene = task<t>_i<k>_nominal. An episode that any shard has recorded is skipped: a stopped run resumes.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from raag.envs.libero import configs, memory, runs
from raag.envs.libero.client.base import ChunkExecutor
from raag.envs.libero.client.raag import RAAGPolicy
from raag.envs.libero.episode import (
    jsonable,
    load_done_all,
    record_episode,
    run_episode,
)
from raag.envs.libero.tasks import (
    MAX_STEPS,
    PLUS,
    base_suite,
    load_suite,
    make_task_sim,
    plus_meta,
    plus_subset,
    reset_official,
    stable_int,
)


def split(s: str) -> list[str]:
    return [x for x in s.replace("+", ",").split(",") if x]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--suite", required=True, help="spatial, object, goal, 10 - or a suite of LIBERO-Plus "
                   "(goal_plus, 10_plus, ...: one episode a task, --n-init 1)")
    p.add_argument("--tag", required=True)
    p.add_argument("--policy", default="pi05_libero")
    p.add_argument("--server", default="127.0.0.1:8000")
    p.add_argument("--raag-bank", default="", help="RAAG's memory: a folder of raag_bank_<suite>.npz "
                   "(raag.envs.libero.bank.build)")
    p.add_argument("--raag-record", default="", help="the frozen policy through RAAG's request, nothing guided: every "
                   "episode's hand, targets, embeddings and actions written under this folder (bank.build's input)")
    p.add_argument("--raag-opts", default="", help="RAAG's options, + separated key=value (raag.envs.libero.client.raag)")
    p.add_argument("--raag-config", default="", help="a method, config/libero/<name>.yaml (frozen, paper, improved): its "
                   "options (--raag-opts adds to them), its bank (unless --raag-bank) and --model's own settings")
    p.add_argument("--model", default="pi05", choices=configs.MODELS, help="the frozen policy behind --server, for "
                   "--raag-config's per-model settings (oft: fusew=0.5, --replan 8)")
    p.add_argument("--tasks", default="", help="task ids separated by , or + (default: all)")
    p.add_argument("--plus-per", type=int, default=0,
                   help="a LIBERO-Plus suite without --tasks: this many tasks of every kind of perturbation x original "
                        "task, the same ones every time (raag.envs.libero.tasks.plus_subset; 0: every task)")
    p.add_argument("--n-init", type=int, default=5, help="official init states per task")
    p.add_argument("--first-init", type=int, default=0)
    p.add_argument("--extend", type=float, default=1.5, help="extended budget as a multiple of the step limit")
    p.add_argument("--replan", type=int, default=None, help="actions carried out per request (default: "
                   "--raag-config's for --model, else 5)")
    p.add_argument("--shard", default="0/1")
    p.add_argument("--video", action="store_true")
    p.add_argument("--video-wrist", action="store_true", help="with --video: the wrist camera beside the front one")
    args = p.parse_args()
    opts, bank, replan = args.raag_opts, args.raag_bank, args.replan
    if args.raag_config:
        c = configs.resolve(args.raag_config, args.model, args.raag_opts)
        opts, replan = c["opts"], replan or c["replan"]
        if not bank and not args.raag_record:   # (the configuration's bank for the suite, which must exist)
            name = base_suite(args.suite)
            bank = str(memory(c["banks"][name]))
            if not (Path(bank) / f"raag_bank_{name}.npz").exists():
                raise SystemExit(f"--raag-config {args.raag_config}: no raag_bank_{name}.npz in {bank}")
    replan = replan or 5

    suite = load_suite(args.suite)
    limit = MAX_STEPS[base_suite(args.suite)]
    extended = int(round(args.extend * limit))
    task_ids = [int(x) for x in split(args.tasks)] if args.tasks else list(range(suite.n_tasks))
    # (a suite of LIBERO-Plus: each task's name, kind of perturbation, level and original task; no tasks named: the
    # stratified sample)
    plus = plus_meta(args.suite) if args.suite.endswith(PLUS) else None
    if plus is not None and not args.tasks:
        task_ids = plus_subset(args.suite, args.plus_per)
    assert plus is None or all(suite.get_task(t).name == plus[t]["name"] for t in task_ids), \
        "the LIBERO-Plus package's tasks are not in the order of its task_classification.json"
    todo = [(t, k) for t in task_ids for k in range(args.first_init, args.first_init + args.n_init)]
    si, sn = (int(x) for x in args.shard.split("/"))
    out = runs(args.policy, args.tag, args.suite)
    ep_file = out / f"episodes.shard{si}of{sn}.jsonl"
    done = load_done_all(out)
    host, port = args.server.rsplit(":", 1)
    policy = RAAGPolicy(host, int(port), replan_steps=replan, bank=bank, record=args.raag_record, opts=opts)
    executor = ChunkExecutor(policy, replan)

    cur, sim, inits = None, None, None
    for t, k in todo[si::sn]:
        scene = f"task{t:02d}_i{k:02d}_nominal"
        if (scene, -1) in done:
            continue
        if t != cur:
            if sim is not None:
                sim.close()
            sim, inits = make_task_sim(suite, args.suite, t)
            policy.attach(sim)
            cur = t
        if plus is not None and k >= len(inits):   # (LIBERO-Plus: one init state a task)
            continue
        # (fixed seed strings: every episode's reset and policy seeds derive from them)
        obs = reset_official(sim, inits[k], seed_base=stable_int("fb-reset", args.suite, t, k))
        seed = stable_int("fb-policy", args.suite, t, k)
        policy.set_episode(args.suite, t, k)
        executor.reset(sim.instruction, seed=seed)
        # (mode, category, trial and condition: fixed values the record readers select on)
        base = {"scene": scene, "task_id": t, "init": k, "task": sim.instruction, "policy": args.policy,
                "suite": args.suite, "mode": "nominal", "category": None, "limit": limit, "extended": extended}
        if plus is not None:   # which task of LIBERO-Plus: its name, kind of perturbation, level, original task
            base["plus"] = dict(plus[t])

        frames = ("wrist" if args.video_wrist else True) if args.video else False
        res = run_episode(sim, executor, obs, max_steps=extended, keep_frames=frames)
        rec = {**base, "trial": -1, "condition": "nominal", "success": res.success, "steps": res.steps,
               "success_official": res.success and res.steps <= limit, "success_extended": res.success,
               "wall_s": round(res.wall_seconds, 1), "policy_s": round(res.policy_seconds, 1),
               "progress": res.progress}
        rec["raag"] = policy.end_episode(scene, res.success)
        record_episode(out, ep_file, jsonable(rec), res, save_video=args.video)
        print(f"[fb] {scene} {'SUCCESS' if res.success else 'fail'} steps={res.steps}", flush=True)
    if sim is not None:
        sim.close()
    print(f"[done] {ep_file}", flush=True)


if __name__ == "__main__":
    main()
