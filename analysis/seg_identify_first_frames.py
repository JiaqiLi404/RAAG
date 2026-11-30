"""tab:sam3_tasks (ManiSkill): first-frame SAM 3 identification of the task's object and plate, on the evaluation
episodes' first frames and on the memory's trajectories, under the protocol's ideal tracking.

On a frame from seg_dump_first_frames the pick is the segmentation id whose mask best overlaps SAM 3's top mask;
right when it is the task's instance with IoU >= 0.5. On a memory trajectory's frame 0: right when the top mask has
IoU >= 0.5 with the labelled object (resp. plate).

    python -m analysis.seg_identify_first_frames --frames <dump dir> --outputs <repo outputs> \
        --model ft2=<snapshot> [--model stock=<snapshot>] --out <dir>
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
from collections import defaultdict

import numpy as np
from PIL import Image

from real_robot.perception.compare_segmenters import (
    Sam3Arm,
    iou,
    read_frames,
    scan,
)

BANK = "maniskill_25main/v1"   # the memory scripts.eval_retrieval reads by default


def phrase(instance_name: str) -> str:
    """The instruction's noun for an instance, read off its model name: "007_ketchup bottle_1" -> "ketchup bottle"."""
    name = re.sub(r"^\d+_", "", instance_name)
    name = re.sub(r"_(\d+|simpler)$", "", name)
    return name.lower().replace("zuchinni", "zucchini")


def _identify(arm, image, phrase, seg, gt_id):
    dets = arm.text(image, phrase)
    if not dets:
        return {"score": None, "picked": None, "picked_iou": 0.0, "gt_iou": 0.0, "correct": False}
    score, mask = dets[0]
    best, best_iou = None, 0.0
    for sid in np.unique(seg):
        v = iou(mask, seg == sid)
        if v > best_iou:
            best, best_iou = int(sid), v
    gt_iou = iou(mask, seg == gt_id)
    return {"score": score, "picked": best, "picked_iou": best_iou, "gt_iou": gt_iou,
            "correct": bool(best == gt_id and gt_iou >= 0.5)}


def eval_frames(arms, frames_dir, fh):
    """Per FailureBench state its task's first frame (task_start) and the failure state RAAG starts from
    (raag_start); per official episode its first frame."""
    rows = []
    for source in ("failure_bench", "official"):
        for path in sorted(glob.glob(os.path.join(frames_dir, source, "[0-9]*.npz"))):
            z = np.load(path, allow_pickle=True)
            meta = json.loads(str(z["meta"]))
            names = json.loads(str(z["id_names"]))
            prompts = {"obj": phrase(str(z["obj_name"])), "tgt": phrase(str(z["tgt_name"]))}
            if "rgb_t0" in z.files:
                frames = [("task_start", z["rgb_t0"], z["seg_t0"]), ("raag_start", z["rgb"], z["seg"])]
            else:
                frames = [("task_start", z["rgb"], z["seg"])]
            for frame, rgb, seg in frames:
                image = Image.fromarray(rgb)
                for model, arm in arms.items():
                    rec = {"model": model, "kind": "eval", "frame": frame, **meta, "file": os.path.basename(path),
                           "instruction": str(z["instruction"]), "prompts": prompts}
                    for role, gt in (("obj", int(z["obj_id"])), ("tgt", int(z["tgt_id"]))):
                        r = _identify(arm, image, prompts[role], seg, gt)
                        r["picked_name"] = names.get(str(r["picked"])) if r["picked"] is not None else None
                        r["gt_name"] = str(z["obj_name"] if role == "obj" else z["tgt_name"])
                        r["gt_px"] = int((seg == gt).sum())
                        r["gt_id"] = gt
                        rec[role] = r
                    rows.append(rec)
                    fh.write(json.dumps(rec) + "\n")
            if len(rows) % 200 < 2 * len(arms):
                print(f"[identify] {source} {len(rows)} rows", flush=True)
    return rows


def eval_bank(arms, outputs, fh):
    """Frame 0 of every trajectory of the memory, against its labelled object and plate."""
    rows = []
    for ep in scan(outputs, BANK):
        rgb = read_frames(ep["stem"] + "_raw.mp4", {0}, ep["n"])[0]
        labels = np.load(ep["stem"] + "_mask.npz")["mask"][0]
        image = Image.fromarray(rgb)
        for model, arm in arms.items():
            rec = {"model": model, "kind": "bank", "frame": "task_start", "stem": os.path.basename(ep["stem"]),
                   "cell": os.path.basename(os.path.dirname(ep["stem"]))}
            for role, label in (("obj", 1), ("tgt", 2)):
                gt = labels == label
                dets = arm.text(image, ep["prompts"][role])
                v = iou(dets[0][1], gt) if dets else 0.0
                rec[role] = {"score": dets[0][0] if dets else None, "gt_iou": v, "correct": bool(v >= 0.5),
                             "visible_px": int(gt.sum())}
            rows.append(rec)
            fh.write(json.dumps(rec) + "\n")
    print(f"[identify] bank {len(rows)} rows", flush=True)
    return rows


def picked_right(x):
    """Under ideal tracking only whether the picked instance is the task's decides (memory rows: the IoU rule)."""
    if "gt_id" in x:
        return x["picked"] == x["gt_id"]
    return x["correct"]


def summarize(rows):
    """Markdown: per model, frame, source and column the shares identified, then every misidentified frame."""
    lines = ["# First-frame SAM 3 identification on ManiSkill\n",
             "instance = the picked instance is the task's (exact protocol under ideal tracking); "
             "strict = also IoU >= 0.5 with it. Bank rows: strict only (IoU with the labelled object).\n"]
    acc = defaultdict(lambda: [0, 0, 0, 0, 0])   # key -> [n, obj, tgt, both strict, both instance]
    for r in rows:
        src = r.get("source", "bank")
        for col in (r.get("column", "-"), "ALL"):
            a = acc[(r["model"], r["frame"], src, col)]
            a[0] += 1
            a[1] += r["obj"]["correct"]
            a[2] += r["tgt"]["correct"]
            a[3] += r["obj"]["correct"] and r["tgt"]["correct"]
            a[4] += picked_right(r["obj"]) and picked_right(r["tgt"])
    lines.append("| model | frame | source | column | n | object (strict) | plate (strict) | both (strict) "
                 "| both (instance) |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for (m, k, s, c), (n, o, t, b, bi) in sorted(acc.items()):
        lines.append(f"| {m} | {k} | {s} | {c} | {n} | {100 * o / n:.1f} | {100 * t / n:.1f} | {100 * b / n:.1f} "
                     f"| {100 * bi / n:.1f} |")
    lines.append("\nMisidentified (eval frames):\n")
    for r in rows:
        if r["kind"] == "eval" and not (r["obj"]["correct"] and r["tgt"]["correct"]):
            for role in ("obj", "tgt"):
                x = r[role]
                if not x["correct"]:
                    lines.append(f"- {r['model']} {r['frame']} {r['source']} {r['column']} {r.get('name', r.get('idx'))} {role}: "
                                 f"wanted {x['gt_name']}, picked {x.get('picked_name')} (score {x['score']}, "
                                 f"IoU with wanted {x['gt_iou']:.2f})")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--frames", required=True, help="seg_dump_first_frames.py output dir")
    ap.add_argument("--outputs", required=True, help="repo outputs dir (for the bank's stored rollouts)")
    ap.add_argument("--model", action="append", required=True, help="name=snapshot_dir (repeatable)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-bank", action="store_true")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    arms = {}
    for spec in args.model:
        name, path = spec.split("=", 1)
        arms[name] = Sam3Arm(path, args.device)
    with open(os.path.join(args.out, "identify.jsonl"), "w") as fh:
        rows = eval_frames(arms, args.frames, fh)
        if not args.no_bank:
            rows += eval_bank(arms, args.outputs, fh)
    text = summarize(rows)
    with open(os.path.join(args.out, "summary.md"), "w") as fh:
        fh.write(text)
    print(text)


if __name__ == "__main__":
    main()
