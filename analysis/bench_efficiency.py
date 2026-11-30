"""Per-stage wall-clock timing of a ``scripts.eval_retrieval`` run (tab:efficiency), aggregated into table rows.

    RAAG_CONFIG=contact python -m analysis.bench_efficiency --source failure_bench --policy oft-base --ne 1 \
        --per-cond 4 --label tim_contact
    python -m analysis.bench_efficiency --aggregate 'outputs/runs/maniskill_25main/timing_tim_*.jsonl' [--latex]

A run writes one JSON line per timed call (GPU forwards and encodes, named CPU calls), tagged with the pipeline
stage in flight; ``RAAG_FLOPS_PROFILE=1`` torch-profiles one call per GPU op (left out of the latency statistics).
"""
from __future__ import annotations

import argparse
import functools
import glob
import json
import os
import sys
import time


class _Timer:
    """The event sink: a stack of the stages in flight (exact at ne=1) and the JSONL file."""

    def __init__(self):
        self.stack = []
        self.fh = None
        self.ep = -1          # RAAG episode counter
        self.base_ep = -1     # frozen-rollout episode counter (the frozen arm runs in its own loop)
        self.t0 = time.perf_counter()

    def open(self, path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self.fh = open(path, "a", buffering=1)

    def emit(self, op, dt=None, **meta):
        if self.fh is None:
            return
        stage = self.stack[-1] if self.stack else None
        rec = {"t": round(time.perf_counter() - self.t0, 6), "op": op, "stage": stage,
               "ep": self.base_ep if stage == "base" else self.ep}
        if dt is not None:
            rec["dt"] = round(dt, 6)
        rec.update(meta)
        self.fh.write(json.dumps(rec) + "\n")


TIMER = _Timer()
_PROF_COUNTS: dict[str, int] = {}
_PARAMS_LOGGED = False


def _maybe_profiler(op):
    """With RAAG_FLOPS_PROFILE=1, a torch profiler for the 3rd VLA forward and the 1st encode; else None."""
    if not os.environ.get("RAAG_FLOPS_PROFILE"):
        return None
    n = _PROF_COUNTS.get(op, 0) + 1
    _PROF_COUNTS[op] = n
    if not ((op == "vla_forward" and n == 3) or (op in ("crop_encode", "clip_encode") and n == 1)):
        return None
    from torch.profiler import ProfilerActivity, profile
    return profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], with_flops=True)


def _timed(orig, op, meta_fn=None):
    """Wrap a call: one event with its wall time (and meta_fn's fields)."""
    @functools.wraps(orig)
    def wrapped(*a, **k):
        prof = _maybe_profiler(op)
        meta = {}
        t0 = time.perf_counter()
        if prof is not None:
            with prof as p:
                out = orig(*a, **k)
            dt = time.perf_counter() - t0
            fl = sum(e.flops for e in p.key_averages() if getattr(e, "flops", 0))
            meta = {"profiled": True, "tflops": round(fl / 1e12, 4)}
        else:
            out = orig(*a, **k)
            dt = time.perf_counter() - t0
        if meta_fn is not None:
            try:
                meta.update(meta_fn(a, k, out))
            except Exception:  # noqa: BLE001 -- meta is optional
                pass
        TIMER.emit(op, dt, **meta)
        return out
    return wrapped


def _stage_gen(orig, stage, mark_ep=False):
    """Wrap an episode generator: every call made while it is live, the driver's batched ones included, carries
    its stage."""
    @functools.wraps(orig)
    def wrapped(*a, **k):
        if mark_ep:
            TIMER.ep += 1
            TIMER.emit("ep_start")
        TIMER.stack.append(stage)
        TIMER.emit("stage_enter")
        t0 = time.perf_counter()
        try:
            return (yield from orig(*a, **k))
        finally:
            TIMER.emit("stage_exit", time.perf_counter() - t0)
            TIMER.stack.pop()
            if mark_ep:
                TIMER.emit("ep_end")
    return wrapped


def _stage_fn(orig, stage, bump_base=False):
    """Wrap a plain function as a stage."""
    @functools.wraps(orig)
    def wrapped(*a, **k):
        if bump_base:
            TIMER.base_ep += 1
        TIMER.stack.append(stage)
        TIMER.emit("stage_enter")
        t0 = time.perf_counter()
        try:
            return orig(*a, **k)
        finally:
            TIMER.emit("stage_exit", time.perf_counter() - t0)
            TIMER.stack.pop()
    return wrapped


def _rebind(module, name, value):
    """Replace a name a module imported by value; a name that is gone fails here instead of going untimed."""
    if not hasattr(module, name):
        raise AttributeError(f"[efficiency] {module.__name__} has no {name}: update analysis.bench_efficiency")
    setattr(module, name, value)


def install_patches():
    """Wrap the timed calls and the stages (after scripts.eval_retrieval is imported: it puts the fork on sys.path)."""
    import raag.comparisons.baselines as RT
    import raag.evaluation.drivers as R
    import raag.method.episode as P
    import raag.method.gate as CG
    import raag.method.grasp as G
    import raag.method.grasp_guide as GG
    import raag.method.localize as L
    import raag.method.localize_guide as LG
    import raag.method.transport_guide as TG
    from raag.envs.maniskill import scene as scene_maniskill
    from raag.policies import oft as policy_oft

    def _vla_meta(a, k, out):
        global _PARAMS_LOGGED
        pin = a[1]
        rows = int(len(pin["main_images"])) if pin.get("main_images") is not None else -1
        g = k.get("guides", a[2] if len(a) > 2 else None)
        m = {"rows": rows, "guided": bool(g is not None and any(x is not None for x in g))}
        mdl = getattr(a[0], "model", None)
        if mdl is not None and not _PARAMS_LOGGED:
            _PARAMS_LOGGED = True
            try:
                m["params_b"] = round(sum(p.numel() for p in mdl.parameters()) / 1e9, 3)
            except Exception:  # noqa: BLE001 -- meta is optional
                pass
        return m

    OP = policy_oft.OFTPolicy
    OP.predict_chunk_batch = _timed(OP.predict_chunk_batch, "vla_forward", _vla_meta)
    OP.encode_crops = _timed(OP.encode_crops, "crop_encode", lambda a, k, o: {"rows": int(len(a[1]))})
    OP._guide_bias = _timed(OP._guide_bias, "reg_bias")

    MS = scene_maniskill.ManiSkillScene
    MS.annotate = _timed(MS.annotate, "annotate")
    MS.step_batch = _timed(MS.step_batch, "sim_step")
    MS.policy_input_gather = _timed(MS.policy_input_gather, "vla_prep")
    MS.predict_chunk_pose = _timed(MS.predict_chunk_pose, "chunk_pose")

    L.LocalizeIndex.retrieve_target = _timed(L.LocalizeIndex.retrieve_target, "retrieve_bank")
    L.LocalizeIndex.match_topk = _timed(L.LocalizeIndex.match_topk, "retrieve_bank_topk")
    G.GraspIndex.match_topk = _timed(G.GraspIndex.match_topk, "retrieve_grasp")

    mc = _timed(LG.match_and_chunk, "retrieve_traj")
    LG.match_and_chunk = mc
    _rebind(TG, "match_and_chunk", mc)

    CG.PolicyRisk.__call__ = _timed(CG.PolicyRisk.__call__, "cg_risk")
    cr = _timed(CG.retrieval_confidence, "cg_ret")
    CG.retrieval_confidence = cr
    if hasattr(LG, "retrieval_confidence"):
        LG.retrieval_confidence = cr

    LG.LocalizeGuide.run_gen = _stage_gen(LG.LocalizeGuide.run_gen, "localize")
    GG.GraspGuide.run_gen = _stage_gen(GG.GraspGuide.run_gen, "grasp")
    _rebind(P, "policy_grasp_gen", _stage_gen(P.policy_grasp_gen, "grasp"))
    TG.TransportGuide.run_gen = _stage_gen(TG.TransportGuide.run_gen, "transport")

    pg = _stage_gen(P.episode_gen, "pipeline", mark_ep=True)
    P.episode_gen = pg
    _rebind(R, "episode_gen", pg)

    RT.rtcache_gen = _stage_gen(RT.rtcache_gen, "rtcache")

    R._base_rollout_batch = _stage_fn(R._base_rollout_batch, "base", bump_base=True)
    R._base_rollout = _stage_fn(R._base_rollout, "base", bump_base=True)

    _load_clip0 = RT._load_clip

    def _load_clip_timed():
        enc = _load_clip0()
        return None if enc is None else _timed(enc, "clip_encode")
    RT._load_clip = _load_clip_timed


# A localize round: PRE_OVL only feeds the decode logits (overlaps the forward), PRE_SERIAL gates it, POST_SERIAL follows.
PRE_OVL = {"annotate", "retrieve_bank", "retrieve_bank_topk", "retrieve_traj", "reg_bias"}
PRE_SERIAL = {"vla_prep"}
POST_SERIAL = {"chunk_pose", "cg_risk", "cg_ret"}
SKIP = {"ep_start", "ep_end", "stage_enter", "stage_exit", "meta"}
OP_LABEL = {
    "vla_forward": "VLA forward",
    "vla_prep": "policy-input gather",
    "reg_bias": "FG logit-bias build",
    "annotate": "mask geometry (annotate)",
    "retrieve_bank": "GR bank $k$NN",
    "retrieve_bank_topk": "GR bank $k$NN (top-$k$)",
    "retrieve_traj": "GR trajectory NN",
    "retrieve_grasp": "interaction retrieval",
    "crop_encode": "interaction crop encode",
    "clip_encode": "CLIP encode (RT-Cache)",
    "chunk_pose": "candidate kinematics",
    "cg_risk": "CG policy-risk $k$NN",
    "cg_ret": "CG retrieval confidence",
    "sim_step": "simulator step (excluded)",
}


def _pct(v, q):
    """The q-quantile as the nearest rank (no interpolation)."""
    if not v:
        return float("nan")
    s = sorted(v)
    return s[min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))]


def aggregate(files):
    """Per timing file: op statistics, stage totals and walls, the localize-round critical path, per-episode means."""
    out = {}
    for f in files:
        evs = [json.loads(x) for x in open(f, encoding="utf-8") if x.strip()]
        by_op, by_stage_op, walls = {}, {}, {}
        rounds, cur = [], [0.0, 0.0, 0.0]   # round: [gpu net, pre_ovl, pre_serial, post_serial]; cur: pre_ovl, pre_serial, bias
        eps = {}
        for e in evs:
            op, st, dt = e["op"], e.get("stage"), e.get("dt")
            if op in SKIP:
                if op == "stage_exit" and st and dt is not None:
                    walls.setdefault(st, []).append(dt)
                continue
            if e.get("profiled"):
                by_op.setdefault(f"tflops[{op}]", []).append(e.get("tflops", 0.0))
                continue
            if dt is None:
                continue
            by_op.setdefault(op, []).append(dt)
            by_stage_op.setdefault((st, op), []).append(dt)
            kind = "base" if st == "base" else "recov"
            d = eps.setdefault((kind, e.get("ep", -1)), {})
            d[op] = d.get(op, 0.0) + dt
            d["n_" + op] = d.get("n_" + op, 0) + 1
            if st == "localize":
                if op in PRE_OVL:
                    cur[0] += dt
                    if op == "reg_bias":
                        cur[2] += dt
                elif op in PRE_SERIAL:
                    cur[1] += dt
                elif op in POST_SERIAL and rounds:
                    rounds[-1][3] += dt
                elif op == "vla_forward":
                    rounds.append([dt - cur[2], cur[0], cur[1], 0.0])   # the bias is built inside the forward
                    cur = [0.0, 0.0, 0.0]
        stats = {op: {"n": len(v), "total_s": round(sum(v), 3),
                      "med_ms": round(_pct(v, 0.5) * 1e3, 2),
                      "p95_ms": round(_pct(v, 0.95) * 1e3, 2)}
                 for op, v in sorted(by_op.items())}
        stage_tot = {}
        for (st, op), v in sorted(by_stage_op.items()):
            stage_tot.setdefault(st, {})[op] = round(sum(v), 3)
        stage_walls = {st: {"n": len(v), "total_s": round(sum(v), 3),
                            "med_s": round(_pct(v, 0.5), 3)} for st, v in walls.items()}
        crit = None
        if rounds:
            gpu = [r[0] for r in rounds]
            pre = [r[1] for r in rounds]
            ser = [r[0] + r[1] + r[2] + r[3] for r in rounds]
            ovl = [max(r[0], r[1]) + r[2] + r[3] for r in rounds]
            crit = {"rounds": len(rounds),
                    "vla_net_med_ms": round(_pct(gpu, 0.5) * 1e3, 2),
                    "cpu_pre_ovl_med_ms": round(_pct(pre, 0.5) * 1e3, 2),
                    "serial_med_ms": round(_pct(ser, 0.5) * 1e3, 2),
                    "overlap_med_ms": round(_pct(ovl, 0.5) * 1e3, 2),
                    "added_vs_vla_serial_ms": round((_pct(ser, 0.5) - _pct(gpu, 0.5)) * 1e3, 2),
                    "added_vs_vla_overlap_ms": round((_pct(ovl, 0.5) - _pct(gpu, 0.5)) * 1e3, 2)}
        per_ep = {}
        for kind in ("recov", "base"):
            sel = [d for (k2, _), d in eps.items() if k2 == kind]
            if not sel:
                continue
            keys = sorted({k3 for d in sel for k3 in d if not k3.startswith("n_")})
            per_ep[kind] = {"n_episodes": len(sel)}
            per_ep[kind].update({k3: {"mean_s": round(sum(d.get(k3, 0.0) for d in sel) / len(sel), 3),
                                      "mean_calls": round(sum(d.get("n_" + k3, 0) for d in sel) / len(sel), 1)}
                                 for k3 in keys})
        out[os.path.basename(f)] = {"ops": stats, "stage_totals": stage_tot,
                                    "stage_walls": stage_walls,
                                    "localize_round_critical_path": crit,
                                    "per_episode_means": per_ep}
    return out


def latex(agg):
    """The aggregate as LaTeX op rows (op & calls & total s & med ms & p95 ms) and commented summary lines."""
    for run, d in agg.items():
        print(f"\n%% ================= {run} =================")
        ops = d["ops"]
        print("% op-level (appendix): op & calls & total s & med ms & p95 ms")
        for op, s in ops.items():
            if not op.startswith("tflops["):
                print(f"{OP_LABEL.get(op, op)} & {s['n']} & {s['total_s']:.1f} & {s['med_ms']:.2f} & {s['p95_ms']:.2f} \\\\")
        for op, s in ops.items():
            if op.startswith("tflops["):
                print(f"% {op}: {s}")
        crit = d.get("localize_round_critical_path")
        if crit:
            print(f"% localize round: vla {crit['vla_net_med_ms']} ms | cpu-pre {crit['cpu_pre_ovl_med_ms']} ms"
                  f" | serial {crit['serial_med_ms']} ms | critical-path {crit['overlap_med_ms']} ms"
                  f" | added(serial) {crit['added_vs_vla_serial_ms']} ms"
                  f" | added(overlap) {crit['added_vs_vla_overlap_ms']} ms  (n={crit['rounds']})")
        for kind, pe in d.get("per_episode_means", {}).items():
            fwd, sim = pe.get("vla_forward", {}), pe.get("sim_step", {})
            print(f"% per-episode[{kind}] n={pe.get('n_episodes')}: vla {fwd.get('mean_calls')}x/{fwd.get('mean_s')}s, "
                  f"sim {sim.get('mean_calls')}x/{sim.get('mean_s')}s")
        for st, w in d.get("stage_walls", {}).items():
            print(f"% stage wall[{st}]: n={w['n']} total={w['total_s']}s med={w['med_s']}s")


def main():
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--aggregate", nargs="*", default=None, help="timing JSONL files or globs: aggregate, no run")
    ap.add_argument("--latex", action="store_true", help="with --aggregate: table rows instead of JSON")
    ap.add_argument("--timing-out", default=None)
    args, rest = ap.parse_known_args()

    if args.aggregate is not None:
        agg = aggregate([g for pat in args.aggregate for g in sorted(glob.glob(pat))])
        if args.latex:
            latex(agg)
        else:
            print(json.dumps(agg, indent=1))
        return 0

    import scripts.eval_retrieval as ER
    install_patches()

    label = rest[rest.index("--label") + 1] if "--label" in rest else ""
    from raag import paths
    tpath = args.timing_out or os.path.join(paths.runs_dir(), f"timing_{label or 'run'}.jsonl")
    TIMER.open(tpath)
    TIMER.emit("meta", env={k: v for k, v in os.environ.items()
                            if k.startswith("RAAG_") and "PASS" not in k},
               argv=rest)
    print(f"[efficiency_bench] timing events -> {tpath}", flush=True)

    sys.argv = ["scripts.eval_retrieval"] + rest
    return ER.main()


if __name__ == "__main__":
    sys.exit(main())
