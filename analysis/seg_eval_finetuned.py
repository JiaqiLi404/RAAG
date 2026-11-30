"""tab:sam3_segmentation: a fine-tuned SAM 3 on the test instances a compare_segmenters run scored, against the same
masks, with IoU matrices over (GT, GDINO+SAM 2, SAM 3, SAM 3 ft) and each benchmark's share recognized.

    python -m analysis.seg_eval_finetuned --outputs <repo>/outputs --run <compare_segmenters run> \
        --sam3 <fine-tuned snapshot> --out <dir>
"""
from __future__ import annotations

import argparse
import collections
import json
import os

import numpy as np

from real_robot.perception.compare_segmenters import (
    ROLES,
    SAM3_GATE,
    Sam3Arm,
    bank_file,
    iou,
    read_frames,
)
from real_robot.perception.finetune_sam3 import is_test, is_twin
from real_robot.perception.sam3_negatives import family

NAMES = ["GT", "GDINO+SAM2", "SAM 3", "SAM 3 ft"]


def reasons(row, meta, hw):
    """Why an instance leaves the filtered subset: hidden, tiny, a twin of another instance, or mislabelled."""
    out = []
    if row["vis_frac"] < 0.5:
        out.append("hidden")
    if row["gt_area"] < 0.002 * hw[0] * hw[1]:
        out.append("tiny")
    if is_twin(row["bank"], row["role"], meta["instruction"]):
        out.append("twin")
    if row["bank"].startswith("libero_10") and row["role"] == "obj" and meta["obj_moves"] is False:
        out.append("mislabel")
    return out


def bank_meta(outputs, stem):
    """The trajectory's instruction and whether its object moved (median of the first vs last five centres)."""
    bank = np.load(bank_file(outputs, stem) + ".npz")
    c = bank["obj_center"]
    ok = np.isfinite(c).all(1)
    moves = None
    if ok.sum() >= 4:
        v = c[ok]
        moves = bool(np.linalg.norm(np.median(v[-5:], 0) - np.median(v[:5], 0)) >= 0.08)
    return {"instruction": str(bank["instruction"]), "obj_moves": moves}


def boot(rows, a, b, mode, seed=0, n=2000):
    """Mean (b - a) IoU with GT and its 95 % interval from a trajectory bootstrap."""
    rng = np.random.default_rng(seed)
    by = collections.defaultdict(list)
    for r in rows:
        by[r["stem"]].append(r[mode][f"gt|{b}"] - r[mode][f"gt|{a}"])
    cl = list(by.values())
    draws = [np.mean(np.concatenate([cl[i] for i in rng.integers(0, len(cl), len(cl))])) for _ in range(n)]
    return float(np.mean(np.concatenate(cl))), float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def matrix(rows, mode):
    """Mean pairwise IoU over (GT, GDINO+SAM 2, SAM 3, SAM 3 ft)."""
    keys = ["gt", "gdino", "sam3", "ft"]
    m = np.eye(4)
    for i in range(4):
        for j in range(i + 1, 4):
            m[i, j] = m[j, i] = np.mean([r[mode][f"{keys[i]}|{keys[j]}"] for r in rows])
    return m


def table(m):
    lines = ["| | " + " | ".join(NAMES) + " |", "|---" * 5 + "|"]
    for i, name in enumerate(NAMES):
        lines.append(f"| {name} | " + " | ".join(f"{v:.3f}" for v in m[i]) + " |")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs", required=True)
    parser.add_argument("--run", required=True, help="compare_segmenters run dir (instances.jsonl, pred_masks.npz)")
    parser.add_argument("--sam3", required=True, help="fine-tuned SAM 3 snapshot")
    parser.add_argument("--out", required=True)
    parser.add_argument("--test-frac", type=float, default=0.5, help="must match finetune_sam3")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    from PIL import Image

    rows = [json.loads(line) for line in open(os.path.join(args.run, "instances.jsonl"), encoding="utf-8")]
    total = len(rows)
    rows = [r for r in rows if is_test(r["stem"], args.test_frac)]
    print(f"[evalft] {len(rows)} of {total} instances are on test trajectories", flush=True)
    if args.limit:
        rows = rows[: args.limit]
    z = np.load(os.path.join(args.run, "pred_masks.npz"), allow_pickle=True)
    index = {tuple(json.loads(s)): i for i, s in enumerate(z["keys"])}

    def stored(name, r):
        i = index[(r["stem"], r["frame"], r["role"])]
        h, w = z["shapes"][i]
        return np.unpackbits(z[name][i])[: h * w].reshape(h, w).astype(bool)

    arm = Sam3Arm(args.sam3, "cuda")
    by_stem = collections.defaultdict(list)
    for r in rows:
        by_stem[r["stem"]].append(r)
    done, ft_masks = 0, {}
    for stem, group in by_stem.items():
        meta = bank_meta(args.outputs, stem)
        base = bank_file(args.outputs, stem)
        frames = read_frames(base + "_raw.mp4", {r["frame"] for r in group}, group[0]["n_frames"])
        labels = np.load(base + "_mask.npz")["mask"]
        for r in group:
            r["sam3_score"] = float(r["text"]["sam3"]["best_score"])   # before r["text"] is replaced below
            gt = labels[r["frame"]] == ROLES[r["role"]]
            cands = arm.text(Image.fromarray(frames[r["frame"]]), r["prompt"])
            score, top = (cands[0][0], cands[0][1]) if cands else (0.0, None)
            gated = top if (top is not None and score >= SAM3_GATE) else None
            masks = {
                "text_top1": {"gt": gt, "gdino": stored("sam2_top1", r), "sam3": stored("sam3_top1", r), "ft": top},
                "text": {"gt": gt, "gdino": stored("sam2_text", r), "sam3": stored("sam3_text", r), "ft": gated},
            }
            for mode, ms in masks.items():
                # an all-false stored mask is compare_segmenters' "no detection"; iou() scores it as missing
                ms = {k: (v if v is None or v.any() else None) if k != "gt" else v for k, v in ms.items()}
                keys = list(ms)
                r[mode] = {f"{a}|{b}": iou(ms[a], ms[b]) for i, a in enumerate(keys) for b in keys[i + 1:]}
            ft_masks[(r["stem"], r["frame"], r["role"])] = top if top is not None else np.zeros_like(gt)
            r["ft_score"] = float(score)
            r["ft_scores"] = [round(s, 4) for s, _ in cands]
            r["reasons"] = reasons(r, meta, gt.shape)
            r["bench"] = family(r["bank"])
            done += 1
        if done % 200 < len(group):
            print(f"[evalft] {done}/{len(rows)} instances", flush=True)

    with open(os.path.join(args.out, "ft_instances.jsonl"), "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps({k: v for k, v in r.items() if k not in ("box",)}) + "\n")

    # top-1 masks, pickle-free: one flat bit array plus per-instance offsets and shapes
    keys = list(ft_masks)
    bits = [np.packbits(ft_masks[k]) for k in keys]
    np.savez_compressed(
        os.path.join(args.out, "ft_masks.npz"),
        keys=np.array([json.dumps(list(k)) for k in keys]),
        shapes=np.array([ft_masks[k].shape for k in keys]),
        offsets=np.cumsum([0] + [len(b) for b in bits]),
        bits=np.concatenate(bits) if bits else np.zeros(0, np.uint8),
    )

    lines = [f"# fine-tuned SAM 3 vs the stock models -- {len(rows)} instances of {args.run}", ""]
    summary = {}
    kept = [r for r in rows if not r["reasons"]]
    for subset, rs in (("all", rows), ("filtered", kept)):
        for mode, title in (("text_top1", "presence prior (best instance)"), ("text", "shipped gate")):
            m = matrix(rs, mode)
            d_s3 = boot(rs, "sam3", "ft", mode)
            d_g = boot(rs, "gdino", "ft", mode)
            summary[f"{subset}/{mode}"] = {"matrix": m.round(4).tolist(), "ft_minus_sam3": d_s3,
                                           "ft_minus_gdino": d_g, "n": len(rs)}
            lines += [f"## {subset} (n={len(rs)}), {title}", ""] + table(m) + [
                "",
                f"SAM 3 ft - SAM 3: {d_s3[0]:+.3f} [{d_s3[1]:+.3f}, {d_s3[2]:+.3f}];  "
                f"SAM 3 ft - GDINO+SAM2: {d_g[0]:+.3f} [{d_g[1]:+.3f}, {d_g[2]:+.3f}]",
                "",
            ]
    lines += [
        "## filtered, by benchmark: share right (IoU >= 0.5, presence prior) and score",
        "",
        "| benchmark | n | GDINO+SAM2 | SAM 3 | SAM 3 ft | SAM 3 score >= 0.5 | ft score >= 0.5 |",
        "|---|---|---|---|---|---|---|",
    ]
    for b in ("ManiSkill", "LIBERO", "SimplerEnv", None):
        rs = [r for r in kept if b is None or r["bench"] == b]

        def right(key, rs=rs):
            return np.mean([r["text_top1"][f"gt|{key}"] >= 0.5 for r in rs])

        lines.append(
            f"| {b or 'all'} | {len(rs)} | {right('gdino'):.1%} | {right('sam3'):.1%} | {right('ft'):.1%} | "
            f"{np.mean([r['sam3_score'] >= SAM3_GATE for r in rs]):.1%} | "
            f"{np.mean([r['ft_score'] >= SAM3_GATE for r in rs]):.1%} |"
        )
    lines.append("")
    per = collections.defaultdict(list)
    for r in kept:
        per[(r["bench"], r["role"], r["prompt"])].append(r)
    lines += [
        "## filtered, by prompt (mean IoU with GT, presence prior)",
        "",
        "| benchmark | role | prompt | n | GDINO+SAM2 | SAM 3 | SAM 3 ft |",
        "|---|---|---|---|---|---|---|",
    ]
    for k in sorted(per, key=lambda k: (k[0], -len(per[k]))):
        rs = per[k]
        mean = {key: np.mean([r["text_top1"][f"gt|{key}"] for r in rs]) for key in ("gdino", "sam3", "ft")}
        lines.append(f"| {k[0]} | {k[1]} | {k[2]} | {len(rs)} | {mean['gdino']:.3f} | {mean['sam3']:.3f} | "
                     f"{mean['ft']:.3f} |")
    with open(os.path.join(args.out, "summary.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=1)
    print("\n".join(lines), flush=True)
    print(f"[evalft] DONE -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
