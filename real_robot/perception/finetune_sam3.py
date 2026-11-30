"""Fine-tune SAM 3's text-prompted detector on simulator frames, labelled by the simulator.

Trained: the DETR encoder and decoder, the scoring and presence heads, the mask decoder and the
text projection. The vision backbone and the text encoder stay frozen, so the video tracker,
which shares the backbone, is unchanged.

Data: every bank trajectory except the test share of those a `compare_segmenters` run drew from
(--exclude, `is_test`) and a hash-chosen validation slice (`is_val`). Both draws hash `split_key`,
which does not depend on where outputs/ keeps the memories. A role's frame is used when
the object shows at least MIN_VIS of its best-frame area and MIN_IMG of the image, never for twin
objects (`is_twin`). Each image may also get absent phrases from `sam3_negatives`: with chance
--neg-hard an in-vocabulary name its table does not hold, with chance --neg-generic an everyday
object. The kept checkpoint maximises the validation `select` score (`validate`).

Loss, one instance per prompt: match the query with the lowest DETR cost (focal class + L1 +
GIoU on the box), then sigmoid focal over all queries, L1 + GIoU and BCE + dice on the matched
query, BCE on the presence logit. A negative prompt supervises only the presence logit.

The result is a full snapshot in the `facebook/sam3` layout (detector tensors replaced under
`detector_model.`), loadable through any SAM 3 model path.

    python -m real_robot.perception.finetune_sam3 --outputs <repo>/outputs --sam3 <snapshot> \\
        --exclude <compare_segmenters run>/frames.jsonl --out <dir>
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import os
import shutil
import time

import numpy as np

from real_robot.perception.compare_segmenters import (
    ROLES,
    bank_file,
    phrases,
    read_frames,
    trajectory_id,
)
from real_robot.perception.sam3_negatives import family, generic, hard_pool

BANKS = {  # sampling weight per memory bank (dataset/tag)
    "maniskill_25main/v1": 0.35,
    "libero_spatial/s5": 0.10,
    "libero_object/s5": 0.12,
    "libero_goal/s5": 0.10,
    "libero_10/s5": 0.13,
    "simpler_bridge/v1_svla": 0.08,
    "simpler_bridge/v1_jepa": 0.12,
}
MIN_VIS, MIN_IMG = 0.5, 0.002
W_CLS, W_L1, W_GIOU, W_BCE, W_DICE, W_PRES = 2.0, 5.0, 2.0, 5.0, 5.0, 1.0


def is_twin(key: str, role: str, instruction: str) -> bool:
    return role == "obj" and (
        key.startswith("libero_spatial") or "both moka pots" in instruction
    )


def scan_trainable(outputs: str, key: str) -> list[dict]:
    """Trajectories of one bank with, per role, the frames worth training on."""
    dataset, tag = key.split("/")
    pattern = os.path.join(
        outputs, "memory", dataset, tag, "train", "*", "mem*_mask.npz"
    )
    found = sorted(glob.glob(pattern))
    if not found:  # a missing memory would silently leave its benchmark out of training
        raise FileNotFoundError(f"no bank trajectories under {pattern}")
    episodes = []
    for mask_path in found:
        stem = mask_path[: -len("_mask.npz")]
        mem = np.load(stem + ".npz", allow_pickle=True)
        instruction = str(mem["instruction"])
        prompts = phrases(dataset, json.loads(str(mem["metadata"])), instruction)
        labels = np.load(mask_path)["mask"]
        h, w = labels.shape[1:]
        frames = {}
        for role, label in ROLES.items():
            if not prompts[role] or is_twin(key, role, instruction):
                continue
            area = (labels == label).reshape(len(labels), -1).sum(1)
            ok = (area >= MIN_VIS * area.max()) & (area >= MIN_IMG * h * w)
            if ok.any():
                frames[role] = np.flatnonzero(ok)
        if frames:
            episodes.append(
                {
                    "key": key,
                    "stem": os.path.relpath(stem, outputs),
                    "prompts": prompts,
                    "frames": frames,
                    "n": len(labels),
                }
            )
    return episodes


def _unit(text: str) -> float:
    return int(hashlib.md5(text.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def split_key(stem: str) -> str:
    """What the validation and test draws hash for a trajectory, wherever outputs/ keeps it.

    The trajectory's path in the outputs layout our fine-tuned SAM 3 was trained under
    (`oft/<dataset>/memory/<tag>/...`), so the split drawn now is the one it was trained with.
    """
    dataset, tag, rest = trajectory_id(stem).split("/", 2)
    return f"oft/{dataset}/memory/{tag}/{rest}"


def is_val(stem: str, frac: float) -> bool:
    return _unit(split_key(stem)) < frac


def is_test(stem: str, frac: float) -> bool:
    """Whether an evaluated trajectory is held out of training for testing.

    A fixed hash keeps `frac` of them; the rest may be trained on. analysis.seg_eval_finetuned
    scores only the held-out ones.
    """
    return _unit("test:" + split_key(stem)) < frac


def load_samples(outputs, ep, picks):
    """[(rgb, [(phrase, gt_mask), ...])] for frames `picks` of one trajectory."""
    stem = os.path.join(outputs, ep["stem"])
    rgb = read_frames(stem + "_raw.mp4", {int(f) for f in picks}, ep["n"])
    labels = np.load(stem + "_mask.npz")["mask"]
    out = []
    for f in picks:
        prompts = [
            (ep["prompts"][r], labels[f] == ROLES[r])
            for r in ROLES
            if r in ep["frames"] and f in set(ep["frames"][r].tolist())
        ]
        if prompts:
            out.append((rgb[int(f)], prompts))
    return out


def negatives_for(ep, rng, p_hard, p_generic, split="train"):
    """Absent phrases for one image of `ep`: maybe an in-vocabulary one, maybe a generic one."""
    out = []
    hard = hard_pool(family(ep["key"]), [p for p in ep["prompts"].values() if p])
    if hard and rng.random() < p_hard:
        out.append(("hard", hard[rng.integers(len(hard))]))
    words = generic(split)
    if rng.random() < p_generic:
        out.append(("generic", words[rng.integers(len(words))]))
    return out


def make_dataset(outputs, by_bank, seed, p_hard, p_generic):
    import torch

    class Stream(torch.utils.data.IterableDataset):
        """Endless weighted stream: pick a bank, a trajectory, two of its frames; shuffle buffer."""

        def __iter__(self):
            info = torch.utils.data.get_worker_info()
            rng = np.random.default_rng(seed + (info.id if info else 0) * 7919)
            keys = [k for k in BANKS if by_bank.get(k)]
            p = np.array([BANKS[k] for k in keys])
            p = p / p.sum()
            buffer = []
            while True:
                ep = by_bank[keys[rng.choice(len(keys), p=p)]]
                ep = ep[rng.integers(len(ep))]
                pool = np.unique(np.concatenate(list(ep["frames"].values())))
                picks = rng.choice(pool, size=min(2, len(pool)), replace=False)
                try:
                    samples = load_samples(outputs, ep, picks)
                except Exception as error:  # one unreadable video must not end the run
                    print(f"[ft] skipping {ep['stem']}: {error}", flush=True)
                    continue
                for rgb, prompts in samples:
                    negs = [w for _, w in negatives_for(ep, rng, p_hard, p_generic)]
                    buffer.append((rgb, prompts, negs))
                if len(buffer) >= 48:
                    yield buffer.pop(int(rng.integers(len(buffer))))

    return Stream()


# ---- loss ----------------------------------------------------------------------------------- #


def giou(a, b):
    """Generalised IoU of matching rows of two (N, 4) xyxy box sets."""
    import torch

    lt, rb = torch.max(a[:, :2], b[:, :2]), torch.min(a[:, 2:], b[:, 2:])
    inter = (rb - lt).clamp(min=0).prod(-1)
    area_a = (a[:, 2:] - a[:, :2]).clamp(min=0).prod(-1)
    area_b = (b[:, 2:] - b[:, :2]).clamp(min=0).prod(-1)
    union = area_a + area_b - inter
    iou = inter / union.clamp(min=1e-7)
    lt2, rb2 = torch.min(a[:, :2], b[:, :2]), torch.max(a[:, 2:], b[:, 2:])
    hull = (rb2 - lt2).clamp(min=0).prod(-1)
    return iou - (hull - union) / hull.clamp(min=1e-7)


def box_of(mask: np.ndarray) -> np.ndarray:
    ys, xs = np.nonzero(mask)
    h, w = mask.shape
    return np.array(
        [xs.min() / w, ys.min() / h, (xs.max() + 1) / w, (ys.max() + 1) / h], np.float32
    )


def losses(out, gt_boxes, gt_masks, positive):
    """DETR-style single-instance loss. gt_* are aligned with prompts; positive is a bool list."""
    import torch
    import torch.nn.functional as F

    logits = out.pred_logits.float()  # (P, Q)
    boxes = out.pred_boxes.float()  # (P, Q, 4) xyxy in [0, 1]
    presence = out.presence_logits.float().reshape(-1)
    device = logits.device
    pos = [i for i, p in enumerate(positive) if p]
    stats = {}
    l_pres = F.binary_cross_entropy_with_logits(
        presence, torch.tensor(positive, dtype=torch.float32, device=device)
    )
    if not pos:
        return W_PRES * l_pres, {"pres": float(l_pres)}
    idx = torch.tensor(pos, device=device)
    gtb = torch.stack([torch.as_tensor(gt_boxes[i], device=device) for i in pos])
    with torch.no_grad():
        prob = logits[idx].sigmoid()
        cost_cls = (
            0.25 * (1 - prob) ** 2 * -(prob + 1e-8).log()
            - 0.75 * prob**2 * -(1 - prob + 1e-8).log()
        )
        cost_l1 = (boxes[idx] - gtb[:, None]).abs().sum(-1)
        q = boxes.shape[1]
        cost_giou = -giou(
            boxes[idx].reshape(-1, 4), gtb.repeat_interleave(q, 0)
        ).reshape(len(pos), q)
        match = (W_CLS * cost_cls + W_L1 * cost_l1 + W_GIOU * cost_giou).argmin(-1)
    target = torch.zeros_like(logits[idx])
    target[torch.arange(len(pos)), match] = 1.0
    p = logits[idx].sigmoid()
    ce = F.binary_cross_entropy_with_logits(logits[idx], target, reduction="none")
    p_t = p * target + (1 - p) * (1 - target)
    focal = ce * (1 - p_t) ** 2 * (0.25 * target + 0.75 * (1 - target))
    l_cls = focal.sum() / len(pos)
    mb = boxes[idx, match]
    l_l1 = (mb - gtb).abs().sum(-1).mean()
    l_giou = (1 - giou(mb, gtb)).mean()
    ml = out.pred_masks[idx, match].float()  # (n, h, w) logits
    # frames differ in size across banks, so each mask goes to the prediction grid on its own
    gtm = torch.stack(
        [
            F.interpolate(
                torch.as_tensor(gt_masks[i], device=device, dtype=torch.float32)[
                    None, None
                ],
                size=ml.shape[-2:],
                mode="area",
            )[0, 0]
            for i in pos
        ]
    )
    l_bce = F.binary_cross_entropy_with_logits(ml, gtm)
    sig = ml.sigmoid()
    l_dice = (
        1 - (2 * (sig * gtm).sum((1, 2)) + 1) / (sig.sum((1, 2)) + gtm.sum((1, 2)) + 1)
    ).mean()
    total = (
        W_CLS * l_cls
        + W_L1 * l_l1
        + W_GIOU * l_giou
        + W_BCE * l_bce
        + W_DICE * l_dice
        + W_PRES * l_pres
    )
    with torch.no_grad():
        stats = {
            "cls": float(l_cls),
            "l1": float(l_l1),
            "giou": float(l_giou),
            "bce": float(l_bce),
            "dice": float(l_dice),
            "pres": float(l_pres),
        }
    return total, stats


# ---- model plumbing ------------------------------------------------------------------------- #


class Detector:
    """Sam3Model with a frozen backbone/text encoder; one forward over many (image, phrase) pairs."""

    def __init__(self, path, device):
        import torch
        from transformers import Sam3Model, Sam3Processor

        from real_robot.perception.compare_segmenters import _check_loaded

        self.torch, self.device = torch, device
        self.processor = Sam3Processor.from_pretrained(path)
        model, info = Sam3Model.from_pretrained(path, output_loading_info=True)
        _check_loaded(
            model,
            os.path.join(path, "model.safetensors"),
            [
                ("detector_model.vision_encoder.", "vision_encoder."),
                ("detector_model.text_encoder.", "text_encoder."),
                ("detector_model.detr_decoder.", "detr_decoder."),
                ("detector_model.mask_decoder.", "mask_decoder."),
            ],
            info,
        )
        self.model = model.to(device)
        for name, p in self.model.named_parameters():
            p.requires_grad = not name.startswith(
                ("vision_encoder.", "text_encoder.", "geometry_encoder.")
            )
        self.model.vision_encoder.to(torch.bfloat16).eval()
        self.model.text_encoder.to(torch.bfloat16).eval()

    def trainable(self):
        return [p for p in self.model.parameters() if p.requires_grad]

    def forward(self, images, texts, image_index):
        """images: list of RGB arrays; texts[i] is asked of images[image_index[i]]."""
        torch = self.torch
        from PIL import Image
        from transformers.modeling_outputs import BaseModelOutputWithPooling
        from transformers.models.sam3.modeling_sam3 import Sam3VisionEncoderOutput

        pix = self.processor(
            images=[Image.fromarray(x) for x in images], return_tensors="pt"
        )
        pix = pix["pixel_values"].to(self.device, torch.bfloat16)
        # the same call Sam3Processor.__call__ makes for text
        tok = self.processor.tokenizer(
            list(texts), return_tensors="pt", padding="max_length", max_length=32
        )
        ids, attn = (
            tok["input_ids"].to(self.device),
            tok["attention_mask"].to(self.device),
        )
        ix = torch.as_tensor(image_index, device=self.device)
        with torch.no_grad():
            vis = self.model.vision_encoder(pix)
            text = self.model.text_encoder(
                input_ids=ids, attention_mask=attn, return_dict=True
            )

        def pick(level):
            return (
                level[ix]
                if level.shape[0] == len(images)
                else level.expand(len(ix), *level.shape[1:])
            )

        vision = Sam3VisionEncoderOutput(
            fpn_hidden_states=tuple(pick(h) for h in vis.fpn_hidden_states),
            fpn_position_encoding=tuple(pick(p) for p in vis.fpn_position_encoding),
        )
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hidden = text.last_hidden_state
            embeds = BaseModelOutputWithPooling(
                last_hidden_state=hidden,
                pooler_output=self.model.text_projection(hidden),
            )
            return self.model(
                vision_embeds=vision, text_embeds=embeds, attention_mask=attn
            )

    def top1(self, out, hw):
        """(score, mask) of the best instance per prompt, as post_process_instance_segmentation."""
        import torch.nn.functional as F

        score = (
            out.pred_logits.float().sigmoid()
            * out.presence_logits.float().sigmoid().reshape(-1, 1)
        )
        best = score.argmax(-1)
        res = []
        for i in range(score.shape[0]):
            m = out.pred_masks[i, best[i]].float()[None, None]
            m = F.interpolate(m, size=hw[i], mode="bilinear", align_corners=False)[0, 0]
            res.append((float(score[i, best[i]]), (m.sigmoid() > 0.5).cpu().numpy()))
        return res

    def save(self, src, dst):
        """Full snapshot: the source checkpoint with this detector's trained tensors swapped in."""
        from safetensors.torch import load_file, save_file

        os.makedirs(dst, exist_ok=True)
        state = load_file(os.path.join(src, "model.safetensors"))
        changed = 0
        for name, p in self.model.named_parameters():
            if not p.requires_grad:
                continue
            key = "detector_model." + name
            if key not in state:
                raise KeyError(
                    f"{key} not in the source checkpoint; refusing to write a partial model"
                )
            state[key] = p.detach().to(state[key].dtype).cpu().contiguous()
            changed += 1
        save_file(
            state, os.path.join(dst, "model.safetensors"), metadata={"format": "pt"}
        )
        for f in os.listdir(src):
            if f not in ("model.safetensors", "sam3.pt") and os.path.isfile(
                os.path.join(src, f)
            ):
                shutil.copy2(os.path.join(src, f), os.path.join(dst, f))
        return changed


def validate(det, val, batch=8):
    """Validation metrics of the top-1 (presence prior) predictions.

    Positives: IoU with GT, mean score, share over the 0.5 / 0.7 gates, and `found` = IoU >= 0.5
    and score >= 0.5. Negatives (gt None), per kind: share whose top score clears 0.5 / 0.7.
    `select`, which picks the checkpoint, is `found` minus the mean negative share over 0.5.
    """
    torch = det.torch
    det.model.eval()
    ious, scores, neg = [], [], {}
    with torch.no_grad():
        for s in range(0, len(val), batch):
            chunk = val[s : s + batch]
            images = [c[0] for c in chunk]
            texts = [c[1] for c in chunk]
            out = det.forward(images, texts, list(range(len(chunk))))
            for (_, _, gt, kind), (score, mask) in zip(
                chunk, det.top1(out, [c[0].shape[:2] for c in chunk])
            ):
                if gt is None:
                    neg.setdefault(kind, []).append(score)
                    continue
                inter, union = (
                    np.logical_and(mask, gt).sum(),
                    np.logical_or(mask, gt).sum(),
                )
                ious.append(inter / union if union else 1.0)
                scores.append(score)
    det.model.train()
    ious, scores = np.array(ious), np.array(scores)
    res = {
        "iou": float(ious.mean()),
        "right": float((ious >= 0.5).mean()),
        "score": float(scores.mean()),
        "gate05": float((scores >= 0.5).mean()),
        "gate07": float((scores >= 0.7).mean()),
        "found": float(((ious >= 0.5) & (scores >= 0.5)).mean()),
        "n": len(ious),
    }
    for kind, s in sorted(neg.items()):
        s = np.array(s)
        res[f"neg_{kind}_05"] = float((s >= 0.5).mean())
        res[f"neg_{kind}_07"] = float((s >= 0.7).mean())
        res[f"neg_{kind}_n"] = len(s)
    fired = [float((np.array(s) >= 0.5).mean()) for s in neg.values()]
    res["select"] = res["found"] - (float(np.mean(fired)) if fired else 0.0)
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--outputs", required=True, help="repo outputs/ holding memory/<dataset>"
    )
    parser.add_argument("--sam3", required=True, help="source SAM 3 snapshot")
    parser.add_argument(
        "--exclude", required=True, help="frames.jsonl of the evaluation run"
    )
    parser.add_argument("--out", required=True)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch", type=int, default=8, help="images per step")
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument(
        "--test-frac",
        type=float,
        default=0.5,
        help="share of the evaluated trajectories kept out of training (is_test)",
    )
    parser.add_argument("--val-frac", type=float, default=0.05)
    parser.add_argument("--val-n", type=int, default=400)
    parser.add_argument("--val-every", type=int, default=500)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--neg-hard",
        type=float,
        default=0.7,
        help="chance an image also gets an absent in-vocabulary name",
    )
    parser.add_argument(
        "--neg-generic",
        type=float,
        default=0.5,
        help="chance an image also gets an absent everyday object",
    )
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    import torch

    torch.manual_seed(args.seed)
    evaluated = {
        trajectory_id(json.loads(line)["stem"])
        for line in open(args.exclude, encoding="utf-8")
    }
    absent = sorted(
        t
        for t in evaluated
        if not os.path.exists(bank_file(args.outputs, t) + "_mask.npz")
    )
    if absent:  # held-out trajectories that match nothing here would not be held out
        raise SystemExit(
            f"[ft] {len(absent)} of the {len(evaluated)} trajectories in {args.exclude} are not "
            f"in the memories under {args.outputs}, e.g. {absent[0]}"
        )
    excluded = {t for t in evaluated if is_test(t, args.test_frac)}
    print(
        f"[ft] {len(excluded)} of the {len(evaluated)} evaluated trajectories held out for testing",
        flush=True,
    )
    train, val_eps = {}, []
    for key in BANKS:
        eps = scan_trainable(args.outputs, key)
        kept = [e for e in eps if trajectory_id(e["stem"]) not in excluded]
        tr = [e for e in kept if not is_val(e["stem"], args.val_frac)]
        va = [e for e in kept if is_val(e["stem"], args.val_frac)]
        train[key] = tr
        val_eps += va
        print(
            f"[ft] {key}: {len(eps)} trajectories, {len(eps) - len(kept)} held out for "
            f"testing, {len(tr)} train / {len(va)} val",
            flush=True,
        )

    # fixed validation set: ~--val-n positives, per image a hard and a val-split generic negative
    rng = np.random.default_rng(args.seed + 1)
    val, n_pos = [], 0
    for ep in rng.permutation(np.array(val_eps, dtype=object)):
        pool = np.unique(np.concatenate(list(ep["frames"].values())))
        for rgb, prompts in load_samples(
            args.outputs, ep, rng.choice(pool, size=min(2, len(pool)), replace=False)
        ):
            val += [(rgb, phrase, gt, "pos") for phrase, gt in prompts]
            n_pos += len(prompts)
            val += [
                (rgb, word, None, kind)
                for kind, word in negatives_for(ep, rng, 1.0, 1.0, split="val")
            ]
        if n_pos >= args.val_n:
            break
    print(
        f"[ft] validation: {n_pos} positive and {len(val) - n_pos} negative prompts from "
        f"{len(val_eps)} held-out trajectories",
        flush=True,
    )

    det = Detector(args.sam3, "cuda")
    params = det.trainable()
    print(
        f"[ft] trainable {sum(p.numel() for p in params) / 1e6:.1f}M of "
        f"{sum(p.numel() for p in det.model.parameters()) / 1e6:.1f}M parameters on "
        f"{torch.cuda.get_device_name(0)}",
        flush=True,
    )
    history = {"val": [], "train": []}
    v0 = validate(det, val)
    history["val"].append({"step": 0, **v0})
    print(f"[ft] step 0 val {json.dumps(v0)}", flush=True)

    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4)
    warm = min(200, args.steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: min(1.0, (s + 1) / max(1, warm))
        * 0.5
        * (1 + math.cos(math.pi * min(s, args.steps) / args.steps)),
    )
    loader = torch.utils.data.DataLoader(
        make_dataset(args.outputs, train, args.seed, args.neg_hard, args.neg_generic),
        batch_size=args.batch,
        num_workers=args.workers,
        collate_fn=lambda b: b,
        prefetch_factor=4 if args.workers else None,
    )
    det.model.train()
    det.model.vision_encoder.eval()
    det.model.text_encoder.eval()
    start, running = time.time(), []
    best = (-float("inf"), 0)
    for step, batch in enumerate(loader, start=1):
        images, texts, index, gt_boxes, gt_masks, positive = [], [], [], [], [], []
        for i, (rgb, prompts, negs) in enumerate(batch):
            images.append(rgb)
            asks = [(phrase, gt) for phrase, gt in prompts] + [(w, None) for w in negs]
            for phrase, gt in asks:
                texts.append(phrase)
                index.append(i)
                gt_boxes.append(None if gt is None else box_of(gt))
                gt_masks.append(gt)
                positive.append(gt is not None)
        out = det.forward(images, texts, index)
        loss, stats = losses(out, gt_boxes, gt_masks, positive)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 0.1)
        opt.step()
        sched.step()
        running.append({"loss": float(loss), **stats})
        if step % 50 == 0:
            mean = {
                k: float(np.mean([r[k] for r in running if k in r]))
                for k in running[-1]
            }
            history["train"].append({"step": step, **mean})
            print(
                f"[ft] step {step}/{args.steps} {json.dumps({k: round(v, 4) for k, v in mean.items()})} "
                f"lr {sched.get_last_lr()[0]:.2e} {(time.time() - start) / step:.2f}s/step",
                flush=True,
            )
            running = []
        if step % args.val_every == 0 or step == args.steps:
            v = validate(det, val)
            history["val"].append({"step": step, **v})
            print(f"[ft] step {step} val {json.dumps(v)}", flush=True)
            if v["select"] > best[0]:
                best = (v["select"], step)
                torch.save(
                    {
                        n: p.detach().cpu()
                        for n, p in det.model.named_parameters()
                        if p.requires_grad
                    },
                    os.path.join(args.out, "best_trainable.pt"),
                )
        if step >= args.steps:
            break

    # write the best validation checkpoint as a full snapshot, then prove it loads bit-exactly
    state = torch.load(os.path.join(args.out, "best_trainable.pt"))
    with torch.no_grad():
        for n, p in det.model.named_parameters():
            if n in state:
                p.copy_(state[n].to(p.device, p.dtype))
    snap = os.path.join(args.out, "snapshot")
    changed = det.save(args.sam3, snap)
    from transformers import Sam3Model

    from real_robot.perception.compare_segmenters import _check_loaded

    back, info = Sam3Model.from_pretrained(snap, output_loading_info=True)
    _check_loaded(
        back,
        os.path.join(snap, "model.safetensors"),
        [
            ("detector_model.detr_decoder.", "detr_decoder."),
            ("detector_model.mask_decoder.", "mask_decoder."),
        ],
        info,
    )
    ref = dict(back.named_parameters())
    worst = max(float((ref[n].float() - state[n].float()).abs().max()) for n in state)
    with open(os.path.join(args.out, "history.json"), "w", encoding="utf-8") as fh:
        json.dump(
            {
                "args": vars(args),
                "best_step": best[1],
                "best_val_select": best[0],
                "history": history,
                "tensors_replaced": changed,
                "reload_max_abs_diff": worst,
            },
            fh,
            indent=1,
        )
    print(
        f"[ft] best val select {best[0]:.4f} at step {best[1]}; snapshot {snap} ({changed} tensors "
        f"replaced, reload max |diff| {worst:.2e})",
        flush=True,
    )
    print("[ft] DONE", flush=True)


if __name__ == "__main__":
    main()
