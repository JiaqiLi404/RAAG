"""SAM 2 vs SAM 3 vs simulator ground truth on memory-bank frames: 3x3 mask-IoU matrices.

Each bank trajectory keeps its raw RGB video (`memN_eidX_raw.mp4`) and the renderer's per-frame
segmentation (`memN_eidX_mask.npz`: object=1, target=2, gripper=3), the ground truth here. Text
queries carry only the object's name: SAM 3 reads it itself (`Sam3Arm`); SAM 2 gets
GroundingDINO's box for it (`GroundedSam2Arm`). Rows/columns are GT, SAM 2, SAM 3; an entry is
the mean IoU over the scored instances, in three modes:

  text_top1  each model's best-scoring instance on every frame, however low (presence prior);
  text       the same queries under each model's shipped threshold (SAM 3 0.5, GroundingDINO
             0.30), below which it returns nothing;
  box        both prompted with the tight box of the true mask: mask quality alone.

Each text query also keeps its top-TOPK candidates (`oracle` = the best of them). A missing
prediction scores 0 against a real mask and two empty masks score 1. A role is scored on a frame
only when its visible area is at least MIN_FRAC of its largest in the trajectory and MIN_PX
pixels; a target with no visible mesh (`SIMPLER_PHRASE` None) is never scored.

    python -m real_robot.perception.compare_segmenters --outputs outputs --out <dir> --sam3 <snapshot>
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import time
from collections import defaultdict

import numpy as np

# Memory bank (dataset/tag) -> frames sampled from it.
QUOTA = {
    "maniskill_25main/v1": 400,
    "libero_spatial/s5": 100,
    "libero_object/s5": 100,
    "libero_goal/s5": 100,
    "libero_10/s5": 100,
    "simpler_bridge/v1_svla": 100,
    "simpler_bridge/v1_jepa": 100,
}
GROUP = {
    "maniskill_25main/v1": "ManiSkill",
    "libero_spatial/s5": "LIBERO-Spatial",
    "libero_object/s5": "LIBERO-Object",
    "libero_goal/s5": "LIBERO-Goal",
    "libero_10/s5": "LIBERO-Long",
    "simpler_bridge/v1_svla": "SimplerEnv",
    "simpler_bridge/v1_jepa": "SimplerEnv",
}
ROLES = {"obj": 1, "tgt": 2}  # labels in memN_mask.npz; the gripper (3) is not scored
MIN_PX, MIN_FRAC = 20, 0.10  # visibility rule, see the module docstring
SAM3_GATE = 0.5  # Sam3TrackerConfig.detection_threshold (SAM 3's shipped value)
GDINO_ID = "IDEA-Research/grounding-dino-base"
SAM2_ID = "facebook/sam2.1-hiera-large"
GDINO_BOX_THRESHOLD, GDINO_TEXT_THRESHOLD = 0.30, 0.25  # GroundingDINO's defaults
# Score floor (none) and candidates kept per query, best first.
FLOOR, TOPK = 0.0, 5

# LIBERO instance / SimplerEnv asset name -> the phrase a person would type.
LIBERO_PHRASE = {
    "akita_black_bowl": "black bowl",
    "flat_stove": "stove",
    "white_yellow_mug": "yellow and white mug",
}
SIMPLER_PHRASE = {
    "bridge_carrot_generated_modified": "carrot",
    "bridge_plate_objaverse_larger": "plate",
    "bridge_spoon_generated_modified": "spoon",
    "table_cloth_generated_shorter": "towel",
    "baked_green_cube_3cm": "green block",
    "baked_yellow_cube_3cm": "yellow block",
    "eggplant": "eggplant",
    "dummy_sink_target_plane": None,  # invisible plane; the basket is part of the backdrop photo
}


def phrases(dataset: str, meta: dict, instruction: str) -> dict:
    """The text prompt for each role, or None where there is nothing visible to segment."""
    if dataset.startswith("maniskill"):
        hit = re.fullmatch(r"put (.+) on plate", instruction.strip())
        if not hit:
            raise ValueError(f"unexpected ManiSkill instruction {instruction!r}")
        # "zuchinni" is how the task spells it; a person typing the prompt would not.
        return {
            "obj": hit.group(1).lower().replace("zuchinni", "zucchini"),
            "tgt": "plate",
        }
    if dataset.startswith("libero"):

        def name(instance):
            base = re.sub(r"_\d+$", "", instance)
            return LIBERO_PHRASE.get(base, base.replace("_", " "))

        return {
            "obj": name(meta["object_instance"]),
            "tgt": name(meta["target_instance"]),
        }
    # An unknown asset raises KeyError rather than being skipped.
    return {
        "obj": SIMPLER_PHRASE[meta["source_obj"]],
        "tgt": SIMPLER_PHRASE[meta["target_obj"]],
    }


def trajectory_id(stem: str) -> str:
    """A bank trajectory's name apart from the outputs layout: `<dataset>/<tag>/train/<cell>/<memN_eidX>`.

    `stem` is the trajectory's path relative to outputs/ as a run recorded it: `memory/<dataset>/<tag>/...`,
    or `oft/<dataset>/memory/<tag>/...` in runs made before outputs/ kept the memories in memory/.
    """
    parts = stem.replace("\\", "/").split("/")
    if parts[0] == "memory":
        parts = parts[1:]
    elif parts[0] == "oft" and len(parts) > 3 and parts[2] == "memory":
        parts = [parts[1], *parts[3:]]
    return "/".join(parts)


def bank_file(outputs: str, stem: str) -> str:
    """The path, without suffix, of the trajectory `stem` (as `trajectory_id` reads it) under `outputs` now."""
    return os.path.join(outputs, "memory", *trajectory_id(stem).split("/"))


# ---- sampling ------------------------------------------------------------------------------ #


def scan(outputs: str, key: str) -> list[dict]:
    """Every trajectory of one bank, with the frames on which each role is scorable."""
    dataset, tag = key.split("/")
    pattern = os.path.join(
        outputs, "memory", dataset, tag, "train", "*", "mem*_mask.npz"
    )
    episodes = []
    for mask_path in sorted(glob.glob(pattern)):
        stem = mask_path[: -len("_mask.npz")]
        mem = np.load(stem + ".npz", allow_pickle=True)
        prompts = phrases(
            dataset, json.loads(str(mem["metadata"])), str(mem["instruction"])
        )
        labels = np.load(mask_path)["mask"]
        areas, ok = {}, {}
        for role, label in ROLES.items():
            area = (labels == label).reshape(len(labels), -1).sum(1)
            areas[role] = area
            ok[role] = (
                (area >= max(MIN_PX, MIN_FRAC * area.max()))
                if prompts[role]
                else area < 0
            )
        frames = np.flatnonzero(ok["obj"] | ok["tgt"])
        episodes.append(
            {
                "stem": stem,
                "prompts": prompts,
                "ok": ok,
                "areas": areas,
                "frames": frames,
                "n": len(labels),
            }
        )
    if not episodes:
        raise FileNotFoundError(f"no bank trajectories under {pattern}")
    return episodes


def sample(outputs: str, quota: dict, seed: int) -> list[dict]:
    """Frames drawn uniformly (without replacement) from each bank's scorable frames."""
    rng = np.random.default_rng(seed)
    picks = []
    for key, n in quota.items():
        episodes = scan(outputs, key)
        pool = [(e, int(f)) for e in episodes for f in e["frames"]]
        chosen = rng.choice(len(pool), size=min(n, len(pool)), replace=False)
        for i in sorted(chosen):
            episode, frame = pool[i]
            roles = [r for r in ROLES if episode["ok"][r][frame]]
            picks.append(
                {
                    "bank": key,
                    "stem": os.path.relpath(episode["stem"], outputs),
                    "frame": frame,
                    "n_frames": episode["n"],
                    "prompts": {r: episode["prompts"][r] for r in roles},
                    "gt_area": {r: int(episode["areas"][r][frame]) for r in roles},
                    "vis_frac": {
                        r: float(episode["areas"][r][frame] / episode["areas"][r].max())
                        for r in roles
                    },
                }
            )
        print(
            f"[segcmp] {key}: {len(episodes)} trajectories, {len(pool)} scorable frames, "
            f"sampled {len(chosen)}",
            flush=True,
        )
    return picks


def read_frames(
    mp4: str, wanted: set[int], expected: int, tries: int = 3
) -> dict[int, np.ndarray]:
    """RGB frames `wanted` from one raw trajectory video, in up to `tries` read attempts."""
    import time

    import cv2

    for attempt in range(tries):
        cap = cv2.VideoCapture(mp4)
        try:
            count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if count != expected:
                raise ValueError(
                    f"{mp4}: {count} video frames but {expected} mask frames"
                )
            frames, index = {}, 0
            while index <= max(wanted):
                ok, bgr = cap.read()
                if not ok:
                    raise ValueError(f"{mp4}: decode stopped at frame {index}")
                if index in wanted:
                    frames[index] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                index += 1
            return frames
        except ValueError as error:
            if attempt == tries - 1:
                raise
            print(f"[read_frames] retrying after: {error}", flush=True)
            time.sleep(15)
        finally:
            cap.release()
    raise AssertionError("unreachable")


# ---- models -------------------------------------------------------------------------------- #


def _check_loaded(
    model, checkpoint: str, renames: list[tuple[str, str]], info: dict
) -> None:
    """Fail unless `from_pretrained` really loaded these modules from `checkpoint`.

    The image classes reach the video snapshot's `detector_model.` / `tracker_model.` /
    `tracker_neck.` weights through key renaming, so this requires no missing keys and, per
    (source, target) prefix pair in `renames`, one tensor equal to the checkpoint's.
    """
    import torch
    from safetensors import safe_open

    missing = [k for k in info.get("missing_keys", []) if "rotary" not in k]
    if missing:
        raise RuntimeError(
            f"{type(model).__name__}: {len(missing)} keys not loaded, e.g. {missing[:5]}"
        )
    state = model.state_dict()
    with safe_open(checkpoint, "pt") as handle:
        keys = list(handle.keys())
        for source, target in renames:
            src = next(
                (k for k in keys if k.startswith(source) and k.endswith("weight")), None
            )
            if src is None:
                raise KeyError(f"checkpoint has no {source}*weight")
            dst = target + src[len(source) :]
            if dst not in state:
                raise KeyError(f"{type(model).__name__} has no {dst} (from {src})")
            if not torch.equal(
                handle.get_tensor(src).float(), state[dst].detach().float().cpu()
            ):
                raise RuntimeError(
                    f"{type(model).__name__}.{dst} differs from checkpoint {src}"
                )


class GroundedSam2Arm:
    """Grounded-SAM-2: GroundingDINO turns the phrase into boxes, SAM 2 each box into a mask.

    Both run through their `transformers` implementations, one query per label.
    """

    def __init__(self, device: str):
        import torch
        from transformers import (
            AutoProcessor,
            GroundingDinoForObjectDetection,
            Sam2Model,
            Sam2Processor,
        )

        self.torch, self.device = torch, device
        self.gdino_processor = AutoProcessor.from_pretrained(GDINO_ID)
        self.gdino = (
            GroundingDinoForObjectDetection.from_pretrained(GDINO_ID, dtype=torch.float32)
            .to(device)
            .eval()
        )
        self.sam2_processor = Sam2Processor.from_pretrained(SAM2_ID)
        self.sam2 = (
            Sam2Model.from_pretrained(SAM2_ID, dtype=torch.float32).to(device).eval()
        )
        self.gate = GDINO_BOX_THRESHOLD
        self.fingerprint = {
            "gdino_id": GDINO_ID,
            "sam2_id": SAM2_ID,
            "box_threshold": GDINO_BOX_THRESHOLD,
            "text_threshold": GDINO_TEXT_THRESHOLD,
            "dtype": "float32",
        }

    def text(self, image, phrase: str) -> list[tuple[float, np.ndarray]]:
        """Best-first (score, mask) for the top-k boxes of a lowercase, period-terminated query."""
        torch = self.torch
        text = phrase.strip().lower()
        text = text if text.endswith(".") else text + "."
        inputs = self.gdino_processor(
            images=image, text=text, return_tensors="pt"
        ).to(self.device)
        with torch.inference_mode():
            outputs = self.gdino(**inputs)
        found = self.gdino_processor.post_process_grounded_object_detection(
            outputs,
            input_ids=inputs["input_ids"],
            threshold=FLOOR,
            text_threshold=GDINO_TEXT_THRESHOLD,
            target_sizes=[(image.height, image.width)],
        )[0]
        scores = found["scores"].detach().float().cpu().numpy()
        boxes = found["boxes"].detach().float().cpu().numpy()
        order = np.argsort(-scores)[:TOPK]
        if not len(order):
            return []
        masks = self._masks(image, boxes[order])
        return [(float(scores[i]), m) for i, m in zip(order, masks)]

    def box(self, image, box) -> np.ndarray:
        return self._masks(image, np.asarray([box], np.float32))[0]

    def _masks(self, image, boxes: np.ndarray) -> list[np.ndarray]:
        torch = self.torch
        inputs = self.sam2_processor(
            images=image, input_boxes=[[b.tolist() for b in boxes]], return_tensors="pt"
        ).to(self.device)
        with torch.inference_mode():
            outputs = self.sam2(**inputs, multimask_output=False)
        masks = self.sam2_processor.post_process_masks(
            outputs.pred_masks, inputs["original_sizes"]
        )[0]
        return [np.asarray(masks[i, 0].cpu().numpy(), bool) for i in range(len(boxes))]


class Sam3Arm:
    """SAM 3 from the snapshot `sam3_tracker` deploys: text head and box head."""

    def __init__(self, path: str, device: str):
        import torch
        from transformers import (
            Sam3Model,
            Sam3Processor,
            Sam3TrackerModel,
            Sam3TrackerProcessor,
        )

        self.torch, self.device = torch, device
        checkpoint = os.path.join(path, "model.safetensors")
        self.processor = Sam3Processor.from_pretrained(path)
        model, info = Sam3Model.from_pretrained(path, output_loading_info=True)
        _check_loaded(
            model,
            checkpoint,
            [
                ("detector_model.vision_encoder.", "vision_encoder."),
                ("detector_model.text_encoder.", "text_encoder."),
                ("detector_model.detr_decoder.", "detr_decoder."),
                ("detector_model.mask_decoder.", "mask_decoder."),
            ],
            info,
        )
        self.model = model.to(device).eval()
        self.tracker_processor = Sam3TrackerProcessor.from_pretrained(path)
        tracker, info = Sam3TrackerModel.from_pretrained(path, output_loading_info=True)
        _check_loaded(
            tracker,
            checkpoint,
            [
                ("detector_model.vision_encoder.backbone.", "vision_encoder.backbone."),
                ("tracker_neck.", "vision_encoder.neck."),
                ("tracker_model.mask_decoder.", "mask_decoder."),
                ("tracker_model.prompt_encoder.", "prompt_encoder."),
            ],
            info,
        )
        self.tracker = tracker.to(device).eval()
        self.fingerprint = {"model_path": path, "dtype": "float32", "gate": SAM3_GATE}

    def text(self, image, phrase: str) -> list[tuple[float, np.ndarray]]:
        """Best-first (score, mask) for the top-k instances of the concept."""
        inputs = self.processor(
            images=image, text=phrase.strip().lower(), return_tensors="pt"
        ).to(self.device)
        with self.torch.inference_mode():
            outputs = self.model(**inputs)
        found = self.processor.post_process_instance_segmentation(
            outputs,
            threshold=FLOOR,
            mask_threshold=0.5,
            target_sizes=[(image.height, image.width)],
        )[0]
        scores = found["scores"].detach().float().cpu().numpy()
        masks = found["masks"].detach().cpu().numpy()
        order = np.argsort(-scores)[:TOPK]
        return [(float(scores[i]), np.asarray(masks[i], bool)) for i in order]

    def box(self, image, box) -> np.ndarray:
        inputs = self.tracker_processor(
            images=image, input_boxes=[[list(map(float, box))]], return_tensors="pt"
        ).to(self.device)
        with self.torch.inference_mode():
            outputs = self.tracker(**inputs, multimask_output=False)
        masks = self.tracker_processor.post_process_masks(
            outputs.pred_masks.cpu(), inputs["original_sizes"].cpu()
        )[0]
        return np.asarray(masks[0, 0].numpy(), bool)


# ---- scoring ------------------------------------------------------------------------------- #


def iou(a: np.ndarray | None, b: np.ndarray | None) -> float:
    a_any = a is not None and bool(a.any())
    b_any = b is not None and bool(b.any())
    if not a_any and not b_any:
        return 1.0
    if not a_any or not b_any:
        return 0.0
    return float(np.logical_and(a, b).sum() / np.logical_or(a, b).sum())


def tight_box(mask: np.ndarray) -> list[float]:
    ys, xs = np.nonzero(mask)
    return [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]


def timed(torch, fn, *args):
    torch.cuda.synchronize()
    start = time.perf_counter()
    value = fn(*args)
    torch.cuda.synchronize()
    return value, 1000.0 * (time.perf_counter() - start)


def matrix(rows: list[dict], mode: str) -> dict:
    """Mean pairwise IoU of GT / SAM 2 / SAM 3 over `rows`, as a labelled 3x3."""
    a = float(np.mean([r[mode]["iou_gt_sam2"] for r in rows]))
    b = float(np.mean([r[mode]["iou_gt_sam3"] for r in rows]))
    c = float(np.mean([r[mode]["iou_sam2_sam3"] for r in rows]))
    return {
        "labels": ["GT", "SAM 2", "SAM 3"],
        "n": len(rows),
        "iou": [[1.0, a, b], [a, 1.0, c], [b, c, 1.0]],
    }


def bootstrap_delta(
    rows: list[dict], key_a: str, key_b: str, mode: str, seed: int, reps: int = 2000
):
    """95% CI of mean(b) - mean(a), resampling whole trajectories (frames of one are correlated)."""
    by_traj = defaultdict(list)
    for r in rows:
        by_traj[r["stem"]].append(r[mode][key_b] - r[mode][key_a])
    groups = [np.asarray(v) for v in by_traj.values()]
    sums = np.array([g.sum() for g in groups])
    counts = np.array([len(g) for g in groups])
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(reps):
        idx = rng.integers(0, len(groups), len(groups))
        draws.append(sums[idx].sum() / counts[idx].sum())
    return float(sums.sum() / counts.sum()), [
        float(np.percentile(draws, 2.5)),
        float(np.percentile(draws, 97.5)),
    ]


def breakdown(rows: list[dict]) -> list[dict]:
    out = []
    keys = sorted({(GROUP[r["bank"]], r["role"]) for r in rows}) + [("all", "all")]
    for group, role in keys:
        sub = [
            r
            for r in rows
            if group == "all" or (GROUP[r["bank"]] == group and r["role"] == role)
        ]
        if not sub:
            continue
        line = {"group": group, "role": role, "n": len(sub)}
        for arm in ("sam2", "sam3"):
            t = [r["text"][arm] for r in sub]
            line[f"text_{arm}"] = float(np.mean([x["deploy"] for x in t]))
            line[f"text_{arm}_top1"] = float(np.mean([x["top1"] for x in t]))
            line[f"text_{arm}_oracle"] = float(np.mean([x["oracle"] for x in t]))
            line[f"text_{arm}_miss"] = float(
                np.mean([x["n_cand"] == 0 or x["best_score"] < x["gate"] for x in t])
            )
            line[f"text_{arm}_hit50"] = float(np.mean([x["deploy"] >= 0.5 for x in t]))
            line[f"box_{arm}"] = float(
                np.mean([r["box"][f"iou_gt_{arm}"] for r in sub])
            )
        out.append(line)
    return out


def montage(
    picks_rows: list[dict], masks: dict, outputs: str, path: str, title: str
) -> None:
    """Crops of [RGB | GT | SAM 2 (text) | SAM 3 (text)] for the given instances."""
    import cv2

    tiles = []
    for r in picks_rows:
        rgb = read_frames(
            os.path.join(outputs, r["stem"] + "_raw.mp4"), {r["frame"]}, r["n_frames"]
        )[r["frame"]]
        gt = (
            np.load(os.path.join(outputs, r["stem"] + "_mask.npz"))["mask"][r["frame"]]
            == ROLES[r["role"]]
        )
        m2, m3 = masks[(r["stem"], r["frame"], r["role"])][4:6]  # presence-prior picks
        union = gt | m2 | m3
        ys, xs = np.nonzero(union)
        h, w = gt.shape
        pad = int(0.25 * max(np.ptp(xs) + 1, np.ptp(ys) + 1)) + 8
        y0, y1 = max(0, ys.min() - pad), min(h, ys.max() + pad)
        x0, x1 = max(0, xs.min() - pad), min(w, xs.max() + pad)
        panels = []
        for mask, colour in (
            (None, None),
            (gt, (0, 200, 0)),
            (m2, (230, 60, 60)),
            (m3, (60, 110, 240)),
        ):
            img = rgb.copy()
            if mask is not None:
                img[mask] = (0.45 * img[mask] + 0.55 * np.asarray(colour)).astype(
                    np.uint8
                )
            crop = cv2.resize(
                img[y0:y1, x0:x1], (160, 160), interpolation=cv2.INTER_NEAREST
            )
            panels.append(crop)
        strip = np.concatenate(panels, 1)
        label = (
            f"{GROUP[r['bank']]} {r['role']} '{r['prompt']}'  "
            f"S2 {r['text']['sam2']['top1']:.2f}  S3 {r['text']['sam3']['top1']:.2f}"
        )
        bar = np.full((18, strip.shape[1], 3), 255, np.uint8)
        cv2.putText(
            bar,
            label,
            (4, 13),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )
        tiles.append(np.concatenate([bar, strip], 0))
    cols = 2
    while len(tiles) % cols:
        tiles.append(np.full_like(tiles[0], 255))
    grid = np.concatenate(
        [np.concatenate(tiles[i : i + cols], 1) for i in range(0, len(tiles), cols)], 0
    )
    head = np.full((22, grid.shape[1], 3), 255, np.uint8)
    cv2.putText(
        head,
        title + "   [RGB | GT | SAM 2 | SAM 3]  text prompt + presence prior",
        (4, 16),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 0, 0),
        1,
        cv2.LINE_AA,
    )
    cv2.imwrite(path, cv2.cvtColor(np.concatenate([head, grid], 0), cv2.COLOR_RGB2BGR))


def write_summary(rows: list[dict], latency: dict, args, fingerprints: dict) -> dict:
    summary = {
        "n_frames": len({(r["stem"], r["frame"]) for r in rows}),
        "n_instances": len(rows),
        "text": matrix(rows, "text"),
        "text_top1": matrix(rows, "text_top1"),
        "box": matrix(rows, "box"),
        "delta_sam3_minus_sam2": {
            "text": bootstrap_delta(
                rows, "iou_gt_sam2", "iou_gt_sam3", "text", args.seed
            ),
            "text_top1": bootstrap_delta(
                rows, "iou_gt_sam2", "iou_gt_sam3", "text_top1", args.seed
            ),
            "box": bootstrap_delta(
                rows, "iou_gt_sam2", "iou_gt_sam3", "box", args.seed
            ),
        },
        "breakdown": breakdown(rows),
        "latency_ms_median": {
            k: float(np.median(v[3:])) for k, v in latency.items() if len(v) > 3
        },
        "config": {
            "quota": args.quota,
            "seed": args.seed,
            "min_px": MIN_PX,
            "min_frac": MIN_FRAC,
            "floor": FLOOR,
            "topk": TOPK,
            **fingerprints,
        },
    }
    with open(os.path.join(args.out, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1)

    lines = [
        f"# SAM 2 vs SAM 3 vs GT -- {summary['n_frames']} frames, {summary['n_instances']} instances",
        "",
    ]
    for mode, what in (
        (
            "text_top1",
            "text prompt + presence prior (every frame: each model's best instance)",
        ),
        (
            "text",
            "text prompt, shipped thresholds (SAM 3 0.5, GroundingDINO 0.30; the code today)",
        ),
        ("box", "GT-box prompt (control: mask quality only)"),
    ):
        m = summary[mode]["iou"]
        d, ci = summary["delta_sam3_minus_sam2"][mode]
        lines += [f"## {what}", "", "| | GT | SAM 2 | SAM 3 |", "|---|---|---|---|"]
        for name, row in zip(("GT", "SAM 2", "SAM 3"), m):
            lines.append(f"| {name} | " + " | ".join(f"{v:.3f}" for v in row) + " |")
        lines += [
            "",
            f"SAM 3 - SAM 2 (IoU with GT): {d:+.3f}  95% CI [{ci[0]:+.3f}, {ci[1]:+.3f}]",
            "",
        ]
    lines += [
        "## breakdown (mean IoU with GT)",
        "",
        "| group | role | n | S2 prior | S3 prior | S2 gated | S3 gated | S2 oracle@5 "
        "| S3 oracle@5 | S2 below gate | S3 below gate | S2 box | S3 box |",
        "|" + "---|" * 13,
    ]
    for b in summary["breakdown"]:
        lines.append(
            f"| {b['group']} | {b['role']} | {b['n']} | {b['text_sam2_top1']:.3f} | {b['text_sam3_top1']:.3f} | "
            f"{b['text_sam2']:.3f} | {b['text_sam3']:.3f} | {b['text_sam2_oracle']:.3f} | "
            f"{b['text_sam3_oracle']:.3f} | {b['text_sam2_miss']:.1%} | {b['text_sam3_miss']:.1%} | "
            f"{b['box_sam2']:.3f} | {b['box_sam3']:.3f} |"
        )
    lines += [
        "",
        "median latency per query (ms; fp32, image re-encoded every query, so relative "
        "only): "
        + ", ".join(f"{k} {v:.1f}" for k, v in summary["latency_ms_median"].items()),
    ]
    with open(os.path.join(args.out, "summary.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "--outputs", default="outputs", help="outputs root holding memory/<dataset>"
    )
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--sam3", default=None, help="SAM 3 snapshot dir (default: paths SAM3 key)"
    )
    ap.add_argument("--quota", type=json.loads, default=QUOTA)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--limit", type=int, default=0, help="score only this many frames (smoke)"
    )
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    import torch
    from PIL import Image

    sam3_path = args.sam3
    if sam3_path is None:
        from real_robot.perception.sam3_tracker import Sam3TrackerConfig

        sam3_path = Sam3TrackerConfig().resolve()

    picks = sample(args.outputs, args.quota, args.seed)
    if args.limit:
        picks = picks[:: max(1, len(picks) // args.limit)][: args.limit]
    with open(os.path.join(args.out, "frames.jsonl"), "w") as fh:
        for p in picks:
            fh.write(json.dumps(p) + "\n")

    sam2 = GroundedSam2Arm(args.device)
    sam3 = Sam3Arm(sam3_path, args.device)
    print(
        f"[segcmp] models loaded on {torch.cuda.get_device_name()}; scoring {len(picks)} frames",
        flush=True,
    )

    rows, latency, masks = [], defaultdict(list), {}
    by_stem = defaultdict(list)
    for p in picks:
        by_stem[p["stem"]].append(p)
    done, t0 = 0, time.time()
    with open(os.path.join(args.out, "instances.jsonl"), "w") as fh:
        for stem, items in by_stem.items():
            labels = np.load(os.path.join(args.outputs, stem + "_mask.npz"))["mask"]
            frames = read_frames(
                os.path.join(args.outputs, stem + "_raw.mp4"),
                {p["frame"] for p in items},
                items[0]["n_frames"],
            )
            for p in items:
                image = Image.fromarray(frames[p["frame"]])
                for role, phrase in p["prompts"].items():
                    gt = labels[p["frame"]] == ROLES[role]
                    row = {k: p[k] for k in ("bank", "stem", "frame", "n_frames")}
                    row.update(
                        role=role,
                        prompt=phrase,
                        gt_area=int(gt.sum()),
                        vis_frac=p["vis_frac"][role],
                    )
                    text, deployed, top1 = {}, {}, {}
                    for arm, model, gate in (
                        ("sam2", sam2, sam2.gate),
                        ("sam3", sam3, SAM3_GATE),
                    ):
                        cands, ms = timed(torch, model.text, image, phrase)
                        latency[f"{arm}_text"].append(ms)
                        if cands and cands[0][1].shape != gt.shape:
                            raise ValueError(
                                f"{arm} mask {cands[0][1].shape} vs GT {gt.shape}"
                            )
                        best = cands[0] if cands else (0.0, None)
                        top1[arm] = best[1]
                        deployed[arm] = best[1] if best[0] >= gate else None
                        text[arm] = {
                            "deploy": iou(gt, deployed[arm]),
                            "top1": iou(gt, best[1]),
                            "oracle": max([iou(gt, m) for _, m in cands], default=0.0),
                            "best_score": best[0],
                            "gate": gate,
                            "n_cand": len(cands),
                            "scores": [round(s, 4) for s, _ in cands],
                            "ms": round(ms, 1),
                        }
                    box = tight_box(gt)
                    m2b, ms2 = timed(torch, sam2.box, image, box)
                    m3b, ms3 = timed(torch, sam3.box, image, box)
                    latency["sam2_box"].append(ms2)
                    latency["sam3_box"].append(ms3)
                    row["text"] = {
                        **text,
                        "iou_gt_sam2": text["sam2"]["deploy"],
                        "iou_gt_sam3": text["sam3"]["deploy"],
                        "iou_sam2_sam3": iou(deployed["sam2"], deployed["sam3"]),
                    }
                    # same query with each model's gate removed: its best instance, always
                    row["text_top1"] = {
                        "iou_gt_sam2": text["sam2"]["top1"],
                        "iou_gt_sam3": text["sam3"]["top1"],
                        "iou_sam2_sam3": iou(top1["sam2"], top1["sam3"]),
                    }
                    row["box"] = {
                        "gt_box": box,
                        "iou_gt_sam2": iou(gt, m2b),
                        "iou_gt_sam3": iou(gt, m3b),
                        "iou_sam2_sam3": iou(m2b, m3b),
                    }
                    empty = np.zeros_like(gt)
                    masks[(stem, p["frame"], role)] = [
                        deployed["sam2"] if deployed["sam2"] is not None else empty,
                        deployed["sam3"] if deployed["sam3"] is not None else empty,
                        m2b,
                        m3b,
                        top1["sam2"] if top1["sam2"] is not None else empty,
                        top1["sam3"] if top1["sam3"] is not None else empty,
                    ]
                    rows.append(row)
                    fh.write(json.dumps(row) + "\n")
                done += 1
                if done % 50 == 0 or done == len(picks):
                    print(
                        f"[segcmp] {done}/{len(picks)} frames, {time.time() - t0:.0f}s",
                        flush=True,
                    )

    # every predicted mask, so the matrix can be re-cut or inspected without rerunning a model
    keys = list(masks)
    np.savez_compressed(
        os.path.join(args.out, "pred_masks.npz"),
        keys=np.array([json.dumps(list(k)) for k in keys]),
        shapes=np.array([masks[k][0].shape for k in keys]),
        **{
            name: np.array([np.packbits(masks[k][i]) for k in keys], dtype=object)
            for i, name in enumerate(
                (
                    "sam2_text",
                    "sam3_text",
                    "sam2_box",
                    "sam3_box",
                    "sam2_top1",
                    "sam3_top1",
                )
            )
        },
    )

    summary = write_summary(
        rows, latency, args, {"sam2": sam2.fingerprint, "sam3": sam3.fingerprint}
    )
    rng = np.random.default_rng(args.seed)
    shown = [
        rows[i] for i in rng.choice(len(rows), size=min(12, len(rows)), replace=False)
    ]
    montage(
        shown,
        masks,
        args.outputs,
        os.path.join(args.out, "examples_random.png"),
        "12 random instances",
    )
    gap = sorted(
        rows,
        key=lambda r: r["text_top1"]["iou_gt_sam3"] - r["text_top1"]["iou_gt_sam2"],
    )
    worst = gap[:6] + gap[-6:]
    montage(
        worst,
        masks,
        args.outputs,
        os.path.join(args.out, "examples_disagree.png"),
        "6 where SAM 2 wins most, 6 where SAM 3 wins most",
    )
    print(
        f"[segcmp] DONE -> {args.out} (text matrix n={summary['text']['n']})",
        flush=True,
    )


if __name__ == "__main__":
    main()
