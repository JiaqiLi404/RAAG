"""Evaluation drivers and their setup: the FailureBench states to run, the retrieval indices built from the config,
the frozen policy's rollouts and the lock-step RAAG runs over FailureBench states and the official conditions.
Every episode is run twice from the same start, once by the frozen policy alone and once with RAAG; each arm is
scored on its own.

The SceneAdapter class arrives as ``scene_cls`` (from ``raag.envs.scene_class``); the official conditions
are that class's ``eval_conditions()``.
"""
from __future__ import annotations

import glob
import os
from collections import OrderedDict

from raag import paths
from raag.evaluation.records import episode_artifacts, episode_record
from raag.memory.phases import n_close_onsets
from raag.method.episode import episode_gen, grasp_index_kwargs, index_kwargs, make_guides, scene_kwargs
from raag.method.lockstep import BatchDriver, episode_budget


def failbench_points(only, per_cond, shard):
    """Sorted FailureBench state files, filtered: ``only`` condition substring(s), ``per_cond`` states per
    condition (the same number per condition keeps the mean over conditions unbiased; 0 = all) and ``shard``
    "r/ns" (pts[r::ns])."""
    pts = sorted(glob.glob(os.path.join(paths.path("FAILURE_BENCH"), "oft-base__*", "obj*", "fail*.pt")))
    if only:
        subs = [s.strip() for s in only.split(",")]
        pts = [p for p in pts if any(s in p for s in subs)]
    if per_cond > 0:
        bycond = OrderedDict()
        for p in pts:
            cond = p.split("oft-base__", 1)[1].split(os.sep, 1)[0]
            bycond.setdefault(cond, []).append(p)
        pts = sorted(q for ps in bycond.values() for q in sorted(ps)[:per_cond])
    if shard:
        r, ns = (int(x) for x in shard.split("/"))
        pts = pts[r::ns]
    return pts


def load_retrieval_indices(cfg, bank):
    """The (localize, grasp, transport) retrieval indices over a loaded MemoryBank."""
    from raag.method.grasp import GraspIndex
    from raag.method.localize import LocalizeIndex

    idx = LocalizeIndex(bank, **index_kwargs(cfg["localize"]["index"]))
    gidx = GraspIndex(bank, **grasp_index_kwargs(cfg["grasp"]["index"])) if cfg["grasp"]["enabled"] else None
    tidx = (LocalizeIndex(bank, reference="tgt", **index_kwargs(cfg["transport"]["index"]))
            if cfg["transport"]["enabled"] else None)
    return idx, gidx, tidx


def official_conds(scene_cls):
    """The scene's official evaluation conditions as (env_id, obj_set, column) tuples."""
    return [(c["env_id"], c["split"], c["column"]) for c in scene_cls.eval_conditions()]


def group_failure_points(pts):
    """Load every failure payload and group them by env_id (only states of one condition share an
    environment): OrderedDict env_id -> [(pt_path, payload), ...], in the order of ``pts``."""
    import torch

    import raag.envs.maniskill.grid as L  # ENV_ID: the condition of payloads that do not name one
    groups = OrderedDict()
    for pt in pts:
        p = torch.load(pt, map_location="cpu", weights_only=False)
        groups.setdefault(p.get("env_id") or L.ENV_ID, []).append((pt, p))
    return groups


def restore_failure_batch(scene, batch, NE, split):
    """Pad a [(pt, payload)] batch to NE (repeating the first item) and restore the failure states in one
    call. Returns the batched observation; only the first len(batch) environments are active."""
    pad = batch + [batch[0]] * (NE - len(batch))
    eids = [int(p["episode_id"]) for _, p in pad]
    seeds = [int(p["ep_seed"]) for _, p in pad]
    states = [p["state"] for _, p in pad]
    return scene.restore_state_batch(seeds, split, states, eids)


def close_scene(scene):
    """Close a finished environment and release PyTorch's cached GPU memory (the next environment's renderer
    allocates outside PyTorch's pool)."""
    if scene is not None:
        try:
            scene.env.close()
        except Exception:  # noqa: BLE001 -- closing a finished environment must not end the run
            pass
        try:
            import gc

            import torch
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001 -- best effort
            pass


def _crashed(name, base_ok):
    """The record of an episode whose RAAG run raised (e.g. diverged physics): a failure."""
    return {"name": name, "sample": -1, "status": "crashed", "base_ok": None if base_ok is None else bool(base_ok),
            "grasp_aligned": False,
            "endpoint_dxy": float("inf"), "final_e_xyz": float("inf"), "grasp_status": None,
            "transport_status": "crashed", "transport_success": False, "attempts": 0}


def _base_rollout(scene, policy, obs, max_steps=80, collect_frames=True):
    """The frozen policy alone from ``obs`` (one environment). Returns (frames, succeeded, n_close): n_close
    counts gripper close onsets (open -> close), i.e. distinct grasp attempts, by the rule the memory collector
    uses."""
    frames = [scene.rgb_frame(obs)] if collect_frames else []
    hard = getattr(scene, "hard_horizon", False)   # SIMPLER: the TimeLimit ends the episode
    limit = episode_budget(scene, max_steps)       # the budget RAAG gets too (None: the TimeLimit)
    ok, steps, acts = False, 0, []
    while (limit is None or steps < limit) and not ok and not (hard and scene.terminated()):
        chunk = policy.predict_chunk(scene.policy_input(obs))
        for c in range(len(chunk)):
            acts.append(chunk[c])
            obs = scene.step(chunk[c])
            steps += 1
            if collect_frames:
                frames.append(scene.rgb_frame(obs))
            if scene.success():
                ok = True
            if ok or (limit is not None and steps >= limit) or (hard and scene.terminated()):
                break
    return frames, ok, n_close_onsets(acts, policy.is_close_cmd)


def _base_rollout_batch(scene, policy, obs, n_active, max_steps=80, frames=None):
    """The frozen policy alone in every environment of a batched start; success of the first n_active
    (padding environments are rolled for the batch shape only). ``frames`` (--video): one list per environment
    it covers, which receives that environment's start frame and a frame per step until its episode ends."""
    import numpy as _np
    N = scene.num_envs
    hard = getattr(scene, "hard_horizon", False)   # SIMPLER: the TimeLimit ends the episode
    limit = episode_budget(scene, max_steps)       # the budget RAAG gets too (None: the TimeLimit)
    ok = [False] * N
    done = [False] * N
    steps = 0
    for i, fr in enumerate(frames or []):
        fr.append(scene.rgb_frame(obs, i))
    while (limit is None or steps < limit) and not all(done):
        chunks = policy.predict_chunk_batch(scene.policy_input(obs))   # [N, chunk_len, 7]
        for c in range(chunks.shape[1]):
            obs = scene.step_batch(chunks[:, c])
            steps += 1
            sv = scene.success_vec()
            tv = scene.terminated_vec() if hard else None
            for i in range(N):
                if done[i]:
                    continue
                if frames is not None and i < len(frames):
                    frames[i].append(scene.rgb_frame(obs, i))
                if sv[i]:
                    ok[i] = True
                    done[i] = True
                elif (limit is not None and steps >= limit) or (hard and tv[i]):
                    done[i] = True
            if all(done):
                break
    return _np.asarray(ok[:n_active], bool)


def run_failbench_base(pts, policy, NE, max_steps, stats, cfg=None, *, scene_cls):
    """The frozen policy alone from FailureBench states, NE at a time."""
    groups = group_failure_points(pts)
    scene = None
    total = 0
    for env_id, items in groups.items():
        close_scene(scene)
        scene = scene_cls(env_id=env_id, num_envs=NE, **scene_kwargs(cfg))
        scene.make()
        split = items[0][1]["split"]
        for b in range(0, len(items), NE):
            batch = items[b:b + NE]
            n_active = len(batch)
            obs = restore_failure_batch(scene, batch, NE, split)
            policy.on_reset(scene.instruction())
            oks = _base_rollout_batch(scene, policy, obs, n_active, max_steps=max_steps)
            for (pt, p), ok in zip(batch, oks):
                stats.append({"column": p.get("column"), "env_id": env_id, "src": os.path.basename(pt)[:-3],
                              "fail_class": p.get("fail_class", "?"), "base_ok": bool(ok)})
            total += n_active
            if total % 64 < NE:
                print(f"[failrec-vec] {total}/{len(pts)} done ({env_id})", flush=True)
    close_scene(scene)


def run_failbench_retr(pts, policy, idx, gidx, tidx, cfg, NE, max_steps, stats,
                                   collect_frames=False, *, scene_cls, skip_base=False):
    """FailureBench states, NE at a time: the frozen policy alone, then RAAG from the same state (lock-step
    over the batch). One record per state with both outcomes (base_ok, transport_success); ``skip_base``: RAAG
    only (base_ok None), for arms whose frozen outcome another run of the same states already has."""
    groups = group_failure_points(pts)
    scene = driver = None
    total = 0
    for env_id, items in groups.items():
        close_scene(scene)
        scene = scene_cls(env_id=env_id, num_envs=NE, **scene_kwargs(cfg))
        scene.make()
        driver = BatchDriver(scene, policy, max_steps=max_steps)
        split = items[0][1]["split"]
        for b in range(0, len(items), NE):
            batch = items[b:b + NE]
            n_active = len(batch)
            base_frames = [[] for _ in range(n_active)] if collect_frames and not skip_base else None
            if skip_base:
                base_oks = [None] * NE
            else:
                obs = restore_failure_batch(scene, batch, NE, split)
                policy.on_reset(scene.instruction())
                base_oks = _base_rollout_batch(scene, policy, obs, NE, max_steps=max_steps, frames=base_frames)
            obs = restore_failure_batch(scene, batch, NE, split)   # RAAG's start: the RNG is reseeded here
            policy.on_reset(scene.instruction())
            guides = [make_guides(scene, policy, idx, gidx, tidx, cfg, env_i=j) for j in range(NE)]
            for j, gs in enumerate(guides):
                gs[0].episode_key = f"{env_id}:{os.path.basename(batch[min(j, n_active - 1)][0])}"
            gens = [episode_gen(scene, gs[0], gs[1], gs[2], cfg, obs, env_i=j, collect_frames=collect_frames)
                    for j, gs in enumerate(guides)]
            results = driver.run(gens, obs)
            for j, (pt, p) in enumerate(batch):
                label, tag = p.get("fail_class", "fail"), os.path.basename(pt)[:-3]
                if results[j] is None:
                    print(f"[guide] sample{total + j} {label} {tag} CRASHED -> failed", flush=True)
                    stt = _crashed(f"sample{total + j:02d}_{label}_{tag}", base_oks[j])
                else:
                    relobs0, trace, gtrace, ttrace, attempts = results[j]
                    if collect_frames:   # --video: a folder per state with its videos
                        out_base = paths.runs_dir("viz", "raag_failure_bench")
                        cell = os.path.basename(os.path.dirname(pt))   # the state's obj<k> folder
                        stt = episode_artifacts(total + j, relobs0, trace, base_frames[j] if base_frames else [],
                                                base_oks[j], idx.bank, idx, out_base, label, f"{cell}_{tag}",
                                                gtrace=gtrace, ttrace=ttrace, tidx=tidx, attempts=attempts)
                    else:
                        stt = episode_record(total + j, trace, base_oks[j], label, tag,
                                             gtrace=gtrace, ttrace=ttrace, attempts=attempts)
                stt["column"], stt["env_id"], stt["fail_class"] = p.get("column"), env_id, label
                stt["steps"] = int(driver.steps[j])   # steps RAAG took
                stats.append(stt)
            total += n_active
            print(f"[failrec-retr-vec] {total}/{len(pts)} done ({env_id})", flush=True)
    close_scene(scene)


def _exclude_own_config(scene, idx, guides, seed, env_i):
    """Leave the episode's own configuration out of its memory (SceneAdapter.own_memory_cell): every stage of
    this environment may retrieve only memories recorded on other configurations."""
    cell = scene.own_memory_cell(None, seed)
    if cell is None:
        return
    from raag.comparisons.ablations import set_allowed
    keep, n_out = idx.bank.samples_outside(cell)
    set_allowed(guides, keep)
    print(f"[memory] env {env_i}: own config {cell} left out ({n_out} of {n_out + len(keep)} memories)",
          flush=True)


def _official_batches(n_cond, NE):
    """A condition's batches, NE seeds at a time: (first seed, episodes, seeds padded with the first to NE). With
    RAAG_SEED_BATCHES="lo:hi" only those whose first seed b has lo <= b < hi (a chunk of a run; each batch is reset
    from its own seeds, so a chunk replays it as the full run does)."""
    sb = os.environ.get("RAAG_SEED_BATCHES")
    lo, hi = (int(x) for x in sb.split(":")) if sb else (0, n_cond)
    for b in range(0, n_cond, NE):
        if lo <= b < hi:
            ns = min(NE, n_cond - b)
            yield b, ns, [b + (j if j < ns else 0) for j in range(NE)]   # active seeds b..b+ns-1; pad with b


def _official_tag(env_id, obj_set, seed):
    """An official episode's name (the record's and the video folder's)."""
    return f"{env_id.replace('PutOnPlateInScene25', '').replace('-v', 'v')}_{obj_set}_seed{seed}"


def run_official_base(conds, n_cond, policy, NE, stats, cfg=None, *, scene_cls, max_steps=80):
    """The frozen policy alone on official (or validation) conditions: the episodes and batches of
    ``run_official_retr``, without RAAG."""
    scene = None
    for env_id, obj_set, column in conds:
        close_scene(scene)
        scene = scene_cls(env_id=env_id, num_envs=NE, **scene_kwargs(cfg))
        scene.make()
        for b, ns, seeds in _official_batches(n_cond, NE):
            obs = scene.reset_batch(None, seeds, obj_set)
            policy.on_reset(scene.instruction())
            oks = _base_rollout_batch(scene, policy, obs, NE, max_steps=max_steps)
            for j in range(ns):
                stats.append({"name": f"sample{b + j:02d}_{column}_{_official_tag(env_id, obj_set, b + j)}",
                              "column": column, "env_id": env_id, "base_ok": bool(oks[j])})
    close_scene(scene)


def run_official_retr(conds, n_cond, source, policy, idx, gidx, tidx, cfg, NE, stats,
                                  collect_frames=False, *, scene_cls, max_steps=80, skip_base=False):
    """Official (or validation) conditions from fresh starts, seed i -> sample i, NE seeds at a time: the frozen
    policy alone, then RAAG from the same start (lock-step over the batch). Its batches: ``_official_batches``."""
    scene = driver = None
    for env_id, obj_set, column in conds:
        short = env_id.replace("PutOnPlateInScene25", "").replace("-v", "v")
        close_scene(scene)
        scene = scene_cls(env_id=env_id, num_envs=NE, **scene_kwargs(cfg))
        scene.make()
        driver = BatchDriver(scene, policy, max_steps=max_steps)
        print(f"[{source}-vec] {column:9s} {short:26s} n={n_cond} NE={NE}", flush=True)
        for b, ns, seeds in _official_batches(n_cond, NE):
            base_frames = [[] for _ in range(ns)] if collect_frames and not skip_base else None
            if skip_base:   # RAAG only (base_ok None): another run of these seeds has the frozen outcome
                base_oks = [None] * NE
            else:
                obs = scene.reset_batch(None, seeds, obj_set)
                policy.on_reset(scene.instruction())
                base_oks = _base_rollout_batch(scene, policy, obs, NE, max_steps=max_steps, frames=base_frames)
            obs = scene.reset_batch(None, seeds, obj_set)           # the same start again (RNG reseeded)
            policy.on_reset(scene.instruction())
            guides = [make_guides(scene, policy, idx, gidx, tidx, cfg, env_i=j) for j in range(NE)]
            for j, gs in enumerate(guides):
                gs[0].episode_key = f"{env_id}:{seeds[j]}"   # seeds RAAG_MEM_SELECT=random's draw
                _exclude_own_config(scene, idx, gs, seeds[j], j)
            gens = [episode_gen(scene, gs[0], gs[1], gs[2], cfg, obs, env_i=j, collect_frames=collect_frames)
                    for j, gs in enumerate(guides)]
            results = driver.run(gens, obs)
            for j in range(ns):
                tag = _official_tag(env_id, obj_set, b + j)
                if results[j] is None:
                    print(f"[guide] {column} {tag} CRASHED -> failed", flush=True)
                    st = _crashed(f"sample{b + j:02d}_{column}_{tag}", base_oks[j])
                else:
                    relobs0, trace, gtrace, ttrace, attempts = results[j]
                    if collect_frames:   # --video: a folder per episode with its videos
                        out_base = paths.runs_dir("viz", f"raag_{source}")
                        st = episode_artifacts(b + j, relobs0, trace, base_frames[j] if base_frames else [],
                                               base_oks[j], idx.bank, idx, out_base, column, tag, gtrace=gtrace,
                                               ttrace=ttrace, tidx=tidx, attempts=attempts)
                    else:
                        st = episode_record(b + j, trace, base_oks[j], column, tag,
                                        gtrace=gtrace, ttrace=ttrace, attempts=attempts)
                st["column"], st["env_id"] = column, env_id
                st["steps"] = int(driver.steps[j])   # steps RAAG took
                stats.append(st)
    close_scene(scene)
