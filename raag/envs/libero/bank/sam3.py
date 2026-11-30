"""RAAG's memory under SAM 3 perception, from episodes recorded with scripts.eval_libero --raag-record (a SAM 3 server
running: RAAG_SAM3_URL; raag.envs.libero.client.sam3 does the asking). Each episode is its first picture, reset as the
harness resets it; by default the record's successful memory episodes (inits 0 .. MEM_INITS - 1), with --episodes a
list of [suite, task, init] instead.

    cands    SAM 3's top-k instances of every named thing (near-duplicates dropped), both cameras, each with its score,
             seen middle, area, box, DINOv2 looks of two crops (the box; the mask, the rest grey) per --dino model, and
             the simulator's thing it covers (scoring only); the relation anchors' middles; the current choice
             (seg=sam3rel); the hand's grasp and release points (grasp_release) -> <out>.<i>of<n>.pkl
    looks    the memory's exemplars for seg=sam3look (sam3looks.pkl): each named thing's candidate where the hand later
             grasped (things picked) or let go (destinations), its look under one key (m<model>_<box|msk>_<cls|mean>),
             with the settings chosen on the memory alone
    relabel  which thing SAM 3 takes each name to be (--seg sam3id | sam3rel | sam3look; sam3look reads RAAG_LOOKS)
             -> a json; with --relabel <dir> a copy of the record whose wrongly chosen things' recorded middles
             (dec_oobj / dec_odst) are the chosen thing's first-frame middle

    python -m raag.envs.libero.bank.sam3 cands --record outputs/memory/libero/record \\
        --out outputs/memory/libero/sam3cands/mem [--shard i/n]
    python -m raag.envs.libero.bank.sam3 looks --cands outputs/memory/libero/sam3cands/mem \\
        --out outputs/memory/libero/sam3looks.pkl --key m0_box_cls --k 5 --pool max --lam 0 --delta 0.15 [--guard g]
    python -m raag.envs.libero.bank.sam3 relabel --record outputs/memory/libero/record \\
        --out outputs/memory/libero/sam3_ids.json [--seg sam3id] [--relabel outputs/memory/libero/record_sam3]
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import pickle
import shutil
from pathlib import Path

import numpy as np

from raag.envs.libero.tasks import MEM_INITS, SUITES

TOPK = 5


def _todo(args) -> tuple[list, int, int]:
    """This shard's (suite, task, init, record file or None), and the shard."""
    if args.episodes:
        todo = [(str(s), int(t), int(k), None) for s, t, k in json.load(open(args.episodes))]
    else:
        todo = []
        for s in args.suites:
            for f in sorted((Path(args.record) / s).glob("task*_i*_nominal.npz")):
                E = np.load(f, allow_pickle=True)
                if bool(E["success"]) and int(E["init"]) < MEM_INITS:
                    todo.append((s, int(E["task"]), int(E["init"]), f))
    si, sn = (int(x) for x in args.shard.split("/"))
    return todo[si::sn], si, sn


def _frames(todo):
    """(item, frame, names, plan, episode) per item: the first picture as the harness has it."""
    from raag.envs.libero.client.target import task_plan
    from raag.envs.libero.tasks import base_suite, base_task, first_frames
    from raag.envs.libero.things import Things, frame_view

    last = None
    for item, sim in first_frames(todo):
        if sim is not last:                                   # (a new task: its things and plan)
            geo, last = Things(sim), sim
            names = [e["name"] for e in geo.ents]
            plan = task_plan(sim, names)
        s, t, k = item[:3]
        episode = {"suite": s, "task": t, "init": k, "base_suite": base_suite(s), "base_task": base_task(s, t)}
        yield item, frame_view(sim.inner.sim, geo.own), names, plan, episode


def cands(args) -> None:
    from raag.envs.libero.client.sam3 import (
        RELATIONS,
        crops_of,
        dedupe,
        embed,
        grasp_release,
        identify,
        phrase,
        sam3_url,
        segment,
    )
    from raag.envs.libero.things import seen_points

    todo, si, sn = _todo(args)
    url = sam3_url()
    dst = Path(f"{args.out}.{si}of{sn}.pkl")
    out = pickle.load(open(dst, "rb")) if dst.exists() else []       # (resumes from the partial output)
    done = {(r["suite"], r["task"], r["init"]) for r in out}
    todo = [x for x in todo if (x[0], x[1], x[2]) not in done]
    dst.parent.mkdir(parents=True, exist_ok=True)

    def save():
        with open(f"{dst}.tmp", "wb") as fh:
            pickle.dump(out, fh, protocol=4)
        os.replace(f"{dst}.tmp", dst)

    for (s, t, k, f), (img, depth, ent, cam, _), names, plan, episode in _frames(todo):
        bs, bt = episode["base_suite"], episode["base_task"]
        _, current, _ = identify(img, ent, depth, cam, names=names, plan=plan, seg="sam3rel", episode=episode, url=url)
        want, picks, dsts = [], set(), set()
        for a, b in plan or []:
            if a is not None:
                picks.add(a)
            if b is not None:
                dsts.add(b)
            for x in (a, b):
                if x is not None and x not in want:
                    want.append(x)
        rel = RELATIONS.get((str(bs), int(bt)), {})
        phs = [phrase(names[x]) for x in want]
        anchors = sorted({a for x in want for a in rel.get(names[x], ("", []))[1]})
        rec = {"suite": s, "task": t, "init": k, "base_suite": bs, "base_task": bt, "names": names,
               "want": [names[x] for x in want], "picks": [names[x] for x in picks], "dsts": [names[x] for x in dsts],
               "rel": dict(rel), "current": current, "things": {}, "anchors": {}}
        crops, slots = [], []
        for c in (0, 1):
            masks = [dedupe(inst) for inst in segment(img[c], phs + anchors, args.topk, url, timeout=300)]

            def middle(M):
                P = seen_points(depth[c], cam[c], M & (depth[c] < 3.0))
                return np.median(P[:, :3], axis=0) if len(P) >= 4 else np.full(3, np.nan)

            for j, a in enumerate(anchors):
                inst = masks[len(phs) + j]
                rec["anchors"].setdefault(a, {})[c] = middle(inst[0][1]) if inst else np.full(3, np.nan)
            for i, x in enumerate(want):
                cs = []
                for sc, M in masks[i]:
                    E_ = ent[c][M]
                    E_ = E_[E_ >= 0]
                    y, iou = -1, 0.0
                    if len(E_):
                        cnt = np.bincount(E_, minlength=len(names))
                        if cnt.max() / M.sum() >= 0.3:
                            y = int(np.argmax(cnt))
                            G = ent[c] == y
                            iou = float((M & G).sum() / max(1, (M | G).sum()))
                    box, masked, bx = crops_of(img[c], M)
                    cs.append({"score": sc, "ent": names[y] if y >= 0 else None, "iou": round(iou, 3),
                               "mid": middle(M), "area": int(M.sum()), "box": bx})
                    crops += [box, masked]
                    slots.append((names[x], c, len(cs) - 1))
                rec["things"].setdefault(names[x], {})[c] = cs
        if crops:
            for mi, e in enumerate(embed(crops, url, dtype=np.float16)):
                for j, (nm, c, ci) in enumerate(slots):
                    cd = rec["things"][nm][c][ci]
                    cd[f"m{mi}_box_cls"], cd[f"m{mi}_box_mean"] = e["cls"][2 * j], e["mean"][2 * j]
                    cd[f"m{mi}_msk_cls"], cd[f"m{mi}_msk_mean"] = e["cls"][2 * j + 1], e["mean"][2 * j + 1]
        if f is not None:
            rec["grasps"], rec["releases"] = grasp_release(dict(np.load(f, allow_pickle=True)))
        out.append(rec)
        if len(out) % 10 == 0:
            save()
        print(f"[cands] {s} task {t} init {k}: {len(crops) // 2} candidates", flush=True)
    save()
    print(f"[cands] done: {len(out)} episodes in {dst}", flush=True)


def looks(args) -> None:
    from raag.envs.libero.client.sam3 import exemplars_of

    recs = []
    for f in sorted(glob.glob(f"{args.cands}.*of*.pkl")):
        recs += pickle.load(open(f, "rb"))
    bank = collections.defaultdict(lambda: {"init": [], "emb": []})
    found = right = 0
    for r in recs:
        for x, j in exemplars_of(r).items():
            cd = r["things"][x][0][j]
            b = bank[f"{r['base_suite']}|{int(r['base_task'])}|{x}"]
            b["init"].append(int(r["init"]))
            b["emb"].append(np.asarray(cd[args.key], np.float16))
            found += 1
            right += cd["ent"] == x                          # (the simulator's check, reported only)
    out = {k: {"init": np.asarray(v["init"]), "emb": np.stack(v["emb"])} for k, v in bank.items()}
    settings = {"key": args.key, "k": args.k, "pool": args.pool, "lam": args.lam, "delta": args.delta, "guard": args.guard}
    with open(args.out, "wb") as fh:
        pickle.dump({"settings": settings, "bank": out}, fh, protocol=4)
    print(f"[looks] {len(recs)} memory episodes, {found} exemplars ({right} the right thing by the simulator's labels) "
          f"for {len(out)} (task, thing) pairs -> {args.out}; settings {settings}")


def relabel(args) -> None:
    from raag.envs.libero.client.sam3 import Looks, identify
    from raag.envs.libero.things import SEEN_MIN, seen_points, thing_mask

    todo, si, sn = _todo(args)
    look = Looks(os.environ["RAAG_LOOKS"]) if args.seg == "sam3look" else None
    out = []
    for (s, t, k, f), (img, depth, ent, cam, _), names, plan, episode in _frames(todo):
        _, recs, _ = identify(img, ent, depth, cam, names=names, plan=plan, seg=args.seg, episode=episode, looks=look)
        rec = {"suite": s, "task": t, "init": k, "seg": recs, "wrong": [r["name"] for r in recs if r["id"] != r["name"]]}
        out.append(rec)
        if args.relabel and f is not None:
            dst = Path(args.relabel) / s / f.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            if rec["wrong"]:
                E = dict(np.load(f, allow_pickle=True))

                def middle(x):   # the chosen thing's seen middle on this first picture (both cameras)
                    pts = np.concatenate([seen_points(depth[c], cam[c], thing_mask(ent[c], depth[c], x))
                                          for c in (0, 1) if thing_mask(ent[c], depth[c], x).any()] or [np.zeros((0, 9))])
                    return np.median(pts[:, :3], axis=0) if len(pts) >= SEEN_MIN else np.full(3, np.nan)

                for r in recs:
                    if r["id"] == r["name"]:
                        continue
                    o = middle(names.index(r["id"])) if r["id"] else np.full(3, np.nan)
                    for key, col in (("dec_obj", "dec_oobj"), ("dec_dst", "dec_odst")):
                        m = np.asarray(E[key]) == r["name"]
                        E[col] = np.asarray(E[col]).copy()
                        E[col][m] = o
                np.savez_compressed(dst, **E)
            else:
                shutil.copy(f, dst)
        print(f"[bank-sam3] {s} task {t} init {k}: {'ok' if not rec['wrong'] else 'WRONG ' + str(rec['wrong'])}", flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    tag = f".{si}of{sn}" if sn > 1 else ""
    json.dump(out, open(str(args.out) + tag, "w"))


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("cands", "relabel"):
        q = sub.add_parser(name)
        q.add_argument("--record", required=True)
        q.add_argument("--suites", nargs="+", default=list(SUITES))
        q.add_argument("--episodes", default="", help="a json list of [suite, task, init]: these episodes' first "
                       "pictures instead of the memory's (one package a process: LIBERO or LIBERO-Plus)")
        q.add_argument("--shard", default="0/1")
        q.add_argument("--out", required=True, help="cands: the output prefix (<out>.<i>of<n>.pkl); relabel: a json")
        if name == "cands":
            q.add_argument("--topk", type=int, default=TOPK)
        else:
            q.add_argument("--seg", default="sam3id", choices=("sam3id", "sam3rel", "sam3look"))
            q.add_argument("--relabel", default="", help="a folder for the record's copy under SAM 3's choices")
    q = sub.add_parser("looks")
    q.add_argument("--cands", required=True, help="the memory records' prefix (<prefix>.<i>of<n>.pkl)")
    q.add_argument("--out", required=True)
    q.add_argument("--key", required=True)
    q.add_argument("--k", type=int, required=True)
    q.add_argument("--pool", required=True, choices=("max", "top3", "centroid"))
    q.add_argument("--lam", type=float, required=True)
    q.add_argument("--delta", type=float, required=True)
    q.add_argument("--guard", type=float, default=None, help="lookguard's threshold: a low percentile of the look "
                   "similarity of the memory's own choices that agree with its exemplars")
    args = p.parse_args()
    {"cands": cands, "looks": looks, "relabel": relabel}[args.cmd](args)


if __name__ == "__main__":
    main()
