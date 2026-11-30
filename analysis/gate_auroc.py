"""Failure-prediction AUROC of the two confidence-gate signals, D_emb and D_rel (tab:embood: the OOD row).

The frozen policy runs the official conditions (or from FailureBench states); per episode it keeps the last decoder
layer's embedding and the localize retrieval distance, each averaged over the episode's last three chunks; D_emb is
the embedding's kNN distance to the successful episodes (leave-one-out, or an ID anchor), D_rel the distance itself.

    python -m analysis.gate_auroc --policy oft-grpo [--source failure_bench] [--ne 8]
    python -m analysis.gate_auroc --policy oft-grpo --from-json <embood_idood_*.json>   # re-score a recorded run
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np


def _auroc(scores, labels):
    """P(a failure scores above a success), ties counted half; episodes without a score are left out."""
    kept = [(s, l) for s, l in zip(scores, labels) if s is not None]
    pos = [s for s, l in kept if l]
    neg = [s for s, l in kept if not l]
    if not pos or not neg:
        return float("nan")
    return sum((a > b) + 0.5 * (a == b) for a in pos for b in neg) / (len(pos) * len(neg))


def emb_scores(test, anchor, k):
    """D_emb per test episode: to the other successes of test (anchor None; needs k + 1 of them), else to anchor's."""
    from raag.method.gate import knn_distance

    if anchor is None:
        succ = [e for e in test if e["succ"]]
        out = []
        for e in test:
            A = [s["last"] for s in succ if s is not e]
            out.append(knn_distance(e["last"], np.stack(A), k) if len(A) >= k + 1 else None)
        return out
    A = np.stack([a["last"] for a in anchor if a["succ"]])
    return [knn_distance(e["last"], A, min(k, len(A))) for e in test]


def print_table(policy, id_eps, ood_eps, k):
    """Success rates and the AUROC rows: ID and OOD leave-one-out, and an ID anchor judging OOD episodes."""
    def rate(eps):
        return 100 * sum(e["succ"] for e in eps) / max(1, len(eps))

    def report(name, test, anchor):
        fail = [0 if e["succ"] else 1 for e in test]
        print(f"  {name:22s} n={len(test):>4} fail={sum(fail):>3}  emb={_auroc(emb_scores(test, anchor, k), fail):.3f}"
              f"  rel={_auroc([e['rel_last'] for e in test], fail):.3f}")

    print(f"\n==== {policy}: {len(id_eps)} ID eps (succ {rate(id_eps):.1f}%), "
          f"{len(ood_eps)} OOD eps (succ {rate(ood_eps):.1f}%) -- AUROC(-> fail) ====")
    report("ID (LOO)", id_eps, None)
    report("OOD (LOO, tab:embood)", ood_eps, None)
    report("ID anchor -> OOD", ood_eps, id_eps)


def rollouts(args):
    """(ID episodes, OOD episodes) of the frozen policy, each {mean, last, rel_last, succ, column, env_id}."""
    os.environ.setdefault("RAAG_SIM_BACKEND", "gpu")
    os.environ.setdefault("RAAG_RENDER_BACKEND", "cpu")
    from raag.envs import scene_class
    scene_cls = scene_class("maniskill")   # first: puts the ManiSkill fork on sys.path

    from config import load_retrieval_config
    from raag.evaluation.drivers import close_scene, official_conds
    from raag.memory.bank import MemoryBank
    from raag.method.episode import index_kwargs, scene_kwargs
    from raag.method.gate import LastEmbHook
    from raag.method.localize import LocalizeIndex
    from raag.policies import make_policy

    cfg, _ = load_retrieval_config(os.environ.get("RAAG_CONFIG") or "default")
    pol = make_policy(args.policy, do_sample=False, temperature=1.0)
    pol.load()
    hook = LastEmbHook(pol.model)
    NE = args.ne
    bank = MemoryBank(tag=args.memory_tag, split="train")
    idx = LocalizeIndex(bank, **index_kwargs(cfg["localize"]["index"]))
    print(f"[embood] {bank.summary()} (relational baseline)", flush=True)

    conds = official_conds(scene_cls)
    id_conds = [c for c in conds if c[2] == "In-Dist"]
    ood_conds = [c for c in conds if c[2] != "In-Dist"]
    if args.only:
        subs = [s.strip() for s in args.only.split(",")]
        ood_conds = [c for c in ood_conds if any(s in c[0] or s == c[2] for s in subs)]

    scene, cur_env = None, None

    def _ensure_scene(env_id):
        nonlocal scene, cur_env
        if env_id != cur_env:
            close_scene(scene)
            scene = scene_cls(env_id=env_id, num_envs=NE, **scene_kwargs(cfg))
            scene.make()
            cur_env = env_id

    def _rollout(obs, ns, column, env_id):
        """The policy from obs for max_steps; the first ns environments' episodes."""
        embs = [[] for _ in range(NE)]
        rels = [[] for _ in range(NE)]
        succ = [False] * NE
        steps = 0
        while steps < args.max_steps:
            pin = scene.policy_input_gather(obs, list(range(NE)))
            chunks = pol.predict_chunk_batch(pin)
            p = hook.pooled()
            for i in range(NE):
                if not succ[i]:
                    embs[i].append(p[i])
                    try:
                        rels[i].append(float(idx.match(scene.annotate(obs, i)).get("dist", float("inf"))))
                    except Exception:  # noqa: BLE001 -- a frame that cannot be annotated has no distance
                        rels[i].append(float("inf"))
            for t in range(chunks.shape[1]):
                obs = scene.step_batch(np.ascontiguousarray(chunks[:, t, :]))
                steps += 1
                for i in range(NE):
                    if scene.success(i):
                        succ[i] = True
                if steps >= args.max_steps:
                    break
        out = []
        for i in range(ns):
            if not embs[i]:
                continue
            E = np.stack(embs[i])
            R = [x for x in rels[i] if np.isfinite(x)] or [float("inf")]
            out.append({"mean": E.mean(0), "last": E[-min(3, len(E)):].mean(0),
                        "rel_last": float(np.mean(R[-min(3, len(R)):])),
                        "succ": bool(succ[i]), "column": column, "env_id": env_id})
        return out

    id_eps, ood_eps = [], []
    if args.source == "failure_bench":
        from raag.evaluation.drivers import failbench_points, group_failure_points, restore_failure_batch

        for env_id, items in group_failure_points(failbench_points(args.only, args.per_cond, None)).items():
            _ensure_scene(env_id)
            split, column = items[0][1]["split"], items[0][1].get("column")
            print(f"[embood] FB {env_id.replace('PutOnPlateInScene25', '')} ({column}) {len(items)} states ...",
                  flush=True)
            for b in range(0, len(items), NE):
                batch = items[b:b + NE]
                obs = restore_failure_batch(scene, batch, NE, split)
                (id_eps if column == "In-Dist" else ood_eps).extend(_rollout(obs, len(batch), column, env_id))
    else:
        def run_cond(env_id, obj_set, column, n_eps):
            _ensure_scene(env_id)
            out = []
            for b in range(0, n_eps, NE):
                ns = min(NE, n_eps - b)
                obs = scene.reset_batch(None, [b + (j if j < ns else 0) for j in range(NE)], obj_set)
                out += _rollout(obs, ns, column, env_id)
            return out
        for env_id, obj_set, column in id_conds:
            print(f"[embood] ID  {env_id} obj={obj_set} ...", flush=True)
            id_eps += run_cond(env_id, obj_set, column, args.id_eps)
        for env_id, obj_set, column in ood_conds:
            print(f"[embood] OOD {env_id.replace('PutOnPlateInScene25', '')} ({column}) ...", flush=True)
            ood_eps += run_cond(env_id, obj_set, column, args.ood_eps)
    close_scene(scene)
    return id_eps, ood_eps


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="oft-base")
    ap.add_argument("--memory-tag", default="v1")
    ap.add_argument("--source", default="official", choices=["official", "failure_bench"],
                    help="official: fresh ID/OOD episodes; failure_bench: the policy from recorded failure states")
    ap.add_argument("--per-cond", type=int, default=16, help="failure_bench: states per condition")
    ap.add_argument("--id-eps", type=int, default=48, help="official: In-Dist episodes")
    ap.add_argument("--ood-eps", type=int, default=16, help="official: episodes per OOD condition")
    ap.add_argument("--ne", type=int, default=8)
    ap.add_argument("--max-steps", type=int, default=80)
    ap.add_argument("--knn", type=int, default=5)
    ap.add_argument("--only", default=None, help="OOD conditions by env-id substring or column, comma-separated")
    ap.add_argument("--from-json", default=None, help="score the episodes of a recorded run instead of rolling out")
    args = ap.parse_args()

    if args.from_json:
        with open(args.from_json) as fh:
            eps = json.load(fh)
        for e in eps:
            e["last"] = np.asarray(e["last"], np.float32)
        print_table(args.policy, [e for e in eps if e["column"] == "In-Dist"],
                    [e for e in eps if e["column"] != "In-Dist"], args.knn)
        return 0

    id_eps, ood_eps = rollouts(args)
    print_table(args.policy, id_eps, ood_eps, args.knn)
    from raag import paths
    out = os.path.join(paths.runs_dir("embood", dataset="studies"), f"embood_idood_{args.source}_{args.policy}.json")
    with open(out, "w") as fh:
        json.dump([{k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in e.items()}
                   for e in id_eps + ood_eps], fh)
    print(f"[embood] per-episode embeddings -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
