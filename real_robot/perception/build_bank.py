"""Build the SO101 relational memory bank from human demonstrations.

    RAAG_DATASET=so101_real python -m real_robot.perception.build_bank --tag v1 --split train

    # another collection: its LeRobot root and the calibration profile it was recorded with
    RAAG_DATASET=so101_real python -m real_robot.perception.build_bank \\
        --root <LeRobot dataset root> --profile <calibration profile> --tag <tag> --episodes 0-29

Each demonstration with a physical grasp is tracked with SAM 3 (the object and the plate its
instruction names), checked against forward kinematics and written in the format
`raag.memory.bank` reads; the metadata records the ground estimator and the tracker fingerprint.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from raag.core.embodiment import SO101, set_profile
from raag.memory.phases import soft_phase

from ..collection.session import CONTRACT_FILENAME, calibration_profile_fingerprint
from ..so101 import (
    PLATE_PHRASE,
    TABLE_Z_SAMPLE_XY,
    TOP_CAMERA,
    TRACK_PHRASES,
    estimator_identity,
    object_of,
    target_of,
)
from .annotate import SO101Annotator
from .episodes import find_grasp
from .lerobot_frames import LeRobotFrameTable, LeRobotVideoIndex
from .sam3_tracker import Sam3Tracker, Sam3TrackerConfig

# A second SAM 3 phrase per object, used when the primary phrase keeps missing it (choose_masks).
FALLBACK_PHRASES = {
    "carrot": "tapered carrot toy on the table",
    "banana": "banana",
    "orange": "sphere",
}
# Frame t falls back once the primary phrase has a mask on fewer than this share of frames 0..t.
FALLBACK_VIS = 0.5
# The first FALLBACK_WARMUP frames always use the primary phrase.
FALLBACK_WARMUP = 20


def _release_gpu() -> None:
    """Drop a finished tracking session's allocations before starting the next one."""
    import gc

    gc.collect()
    try:
        import torch

        torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001 -- no CUDA in a dry run; nothing to release
        pass


def check_profile_matches_recording(dataset_root: Path, profile: Path) -> str | None:
    """Refuse to annotate a dataset under a calibration other than the one it was recorded with.

    Compares `profile` with the fingerprint in the dataset's collection contract. Returns the
    recorded profile name, or None when the dataset has no contract or no fingerprint to check.
    """
    contract_path = Path(dataset_root) / CONTRACT_FILENAME
    if not contract_path.is_file():
        return None
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    recorded = contract.get("calibration_profile_sha256")
    if not recorded:
        return None
    # git checks the URDF out with CRLF or LF, the recording and this computer perhaps not alike
    actual = calibration_profile_fingerprint(Path(profile))
    if recorded != actual and recorded not in (
        calibration_profile_fingerprint(Path(profile), newline) for newline in (b"\n", b"\r\n")
    ):
        raise ValueError(
            f"{dataset_root} was recorded under calibration profile "
            f"{contract.get('calibration_profile')!r} (sha256 {recorded[:12]}), but --profile "
            f"{profile} fingerprints to {actual[:12]}: pass the profile it was recorded with, at "
            "the same place in the checkout, and the URDF it names"
        )
    return str(contract.get("calibration_profile"))


def choose_masks(primary, fallback):
    """Per-frame mask under the two-phrase rule, and whether each frame used the fallback.

    The choice at frame t reads only frames 0..t, so a live rollout can make the same one.
    """
    chosen, used_fallback = [], []
    seen = 0
    for index, (a, b) in enumerate(zip(primary, fallback), start=1):
        seen += a.mask is not None
        take_primary = index <= FALLBACK_WARMUP or seen / index >= FALLBACK_VIS
        chosen.append(a if take_primary else b)
        used_fallback.append(not take_primary)
    return chosen, used_fallback


def build_episode(episode, frames, joints, actions, task, annotator, tracker, phrase,
                  max_d_close_mm=60.0, max_follow_ratio=1.0, max_pre_wobble_mm=150.0,
                  fallback_phrase=None, target_phrase=PLATE_PHRASE):
    """Annotate one demonstration, or return (None, reason) if it is not a clean grasp."""
    span = find_grasp(joints[:, SO101.grip_idx])
    if span is None:
        return None, "no single close->release could be located"
    if not span.is_physical_grasp(SO101):
        return None, f"not a physical grasp (drop {span.drop():.3f}, post {span.post_ratio():.3f})"
    if len(frames) != len(joints):
        return None, f"{len(frames)} frames vs {len(joints)} states"

    # One video session at a time, with GPU memory freed in between.
    obj_masks = tracker.track_episode(frames, phrase)
    _release_gpu()
    used_fallback = [False] * len(obj_masks)
    if fallback_phrase:
        spare = tracker.track_episode(frames, fallback_phrase)
        _release_gpu()
        obj_masks, used_fallback = choose_masks(obj_masks, spare)
    tgt_masks = tracker.track_episode(frames, target_phrase)
    _release_gpu()
    height, width = frames[0].shape[:2]
    observations = [
        annotator.annotate(joints[f], obj_masks[f].mask, tgt_masks[f].mask, (height, width))
        for f in range(len(frames))
    ]

    # soft_phase gets frame indices and a closed predicate built from `span`; the -1 offset
    # matches its action->frame convention.
    closed = np.zeros(len(actions), bool)
    closed[max(span.close_f - 1, 0):max(span.release_f - 1, 0)] = True
    phases = soft_phase(observations, list(range(len(actions))), lambda t: bool(closed[t]))
    if phases["close_f"] != span.close_f or phases["release_f"] != span.release_f:
        return None, (f"phase disagreement: soft_phase {phases['close_f']}/{phases['release_f']} "
                      f"vs structural {span.close_f}/{span.release_f}")

    tracking = tracking_agreement(observations, joints, span, annotator)
    # NaN (no mask on the grasp frame) would pass the bound comparison below, so reject it first.
    if not np.isfinite(tracking["d_close_mm"]):
        return None, "no mask on the grasp frame, so the tracker cannot be checked against it"
    if tracking["d_close_mm"] > max_d_close_mm:
        return None, (f"mask is not on the object: {tracking['d_close_mm']:.0f} mm between the "
                      f"back-projected mask and the fingertips at the grasp frame")
    # The mask must also follow the hand through the carry, relative to how far the hand moved.
    if tracking["hand_travel_mm"] > 1.0:
        ratio = tracking["follow_err_mm"] / tracking["hand_travel_mm"]
        if ratio > max_follow_ratio:
            return None, (f"mask did not travel with the object: {tracking['follow_err_mm']:.0f} mm "
                          f"of error against {tracking['hand_travel_mm']:.0f} mm of hand travel "
                          f"({ratio:.2f}x)")
    if np.isfinite(tracking["pre_wobble_mm"]) and tracking["pre_wobble_mm"] > max_pre_wobble_mm:
        return None, (f"object estimate is not stationary before the grasp: "
                      f"{tracking['pre_wobble_mm']:.0f} mm of wobble")

    return {
        "obs": observations, "actions": actions, "phases": phases, "span": span,
        "task": task, "obj_masks": obj_masks, "tgt_masks": tgt_masks, "tracking": tracking,
        "used_fallback": used_fallback, "tgt_phrase": target_phrase,
        "fallback_phrase": fallback_phrase,
    }, None


def tracking_agreement(observations, joints, span, annotator) -> dict:
    """Check the object mask's ground XY against the tool XY from forward kinematics.

    Returns, in mm:
        d_close_mm: object ground XY to the tool XY at the close frame.
        follow_err_mm: object minus tool displacement over the carry.
        hand_travel_mm: tool displacement over the carry.
        pre_wobble_mm: largest deviation of the object ground XY from its median over up to 40
            frames before the close frame (NaN with fewer than two estimates).
    """
    ground = np.stack([
        o.obj_ground_xy if o.obj_ground_xy is not None else [np.nan, np.nan]
        for o in observations
    ]).astype(np.float64)
    hand = np.stack([annotator.base_to_tool(j)[:3, 3] for j in joints])[:, :2]
    close, release = span.close_f, span.release_f

    carried = ground[close:release] - ground[close]
    moved = hand[close:release] - hand[close]
    pre = ground[max(close - 40, 0):close]
    pre = pre[np.isfinite(pre).all(axis=1)]
    return {
        "d_close_mm": float(np.linalg.norm(ground[close] - hand[close]) * 1000),
        "follow_err_mm": float(np.linalg.norm(carried[-1] - moved[-1]) * 1000),
        "hand_travel_mm": float(np.linalg.norm(moved[-1]) * 1000),
        "pre_wobble_mm": (float(np.max(np.linalg.norm(pre - np.median(pre, 0), axis=1)) * 1000)
                          if len(pre) > 1 else float("nan")),
    }


def save_sample(out_dir: Path, index: int, episode: int, record, annotator, tracker, phrase,
                image_hw, recording: str | None = None):
    """Write the deployable memory, in the exact key set `raag.memory.bank` reads."""
    out_dir.mkdir(parents=True, exist_ok=True)
    observations, phases = record["obs"], record["phases"]
    span = record["span"]

    def stack(attribute):
        return np.stack([getattr(o, attribute) for o in observations])

    def column(attribute):
        return np.array([getattr(o, attribute) for o in observations])

    def ground(attribute):
        return np.stack([
            getattr(o, attribute) if getattr(o, attribute) is not None else [np.nan, np.nan]
            for o in observations
        ]).astype(np.float32)

    metadata = {
        "scene": "so101_real",
        **estimator_identity(image_hw),
        # MemoryBank attaches this as table_z: the tilted table's height under the workspace centre.
        "table_z": round(annotator.plane_z_at(TABLE_Z_SAMPLE_XY), 5),
        "source_obj": record["obj_name"],
        "recording": recording,   # the folder of the LeRobot dataset, which the live view reads the frames from
        "target_obj": record.get("tgt_phrase", PLATE_PHRASE),
        "track_phrases": {"obj": phrase, "tgt": record.get("tgt_phrase", PLATE_PHRASE),
                          "obj_fallback": record.get("fallback_phrase"),
                          "fallback_vis": FALLBACK_VIS, "fallback_warmup": FALLBACK_WARMUP},
        "frames_on_fallback": int(sum(record["used_fallback"])),
        "segmenter": tracker.config.fingerprint(),
        "calibration": annotator.fingerprint(),
        "grasp": {
            "close_f": span.close_f, "release_f": span.release_f,
            "plateau": round(span.plateau, 3), "drop": round(span.drop(), 4),
            "post_ratio": round(span.post_ratio(), 4),
        },
        # The tracking checks, kept so the bank can be audited after it is built.
        "tracking": {k: round(v, 2) for k, v in record["tracking"].items()},
    }

    path = out_dir / f"mem{index}_eid{episode}.npz"
    np.savez(
        path,
        obj_center=stack("obj_center").astype(np.float32), obj_area=column("obj_area").astype(np.float32),
        obj_bbox=stack("obj_bbox").astype(np.float32), obj_theta=column("obj_theta").astype(np.float32),
        obj_phi=stack("obj_phi").astype(np.uint8), obj_vis=column("obj_vis").astype(np.uint8),
        tgt_center=stack("tgt_center").astype(np.float32), tgt_area=column("tgt_area").astype(np.float32),
        tgt_bbox=stack("tgt_bbox").astype(np.float32), tgt_theta=column("tgt_theta").astype(np.float32),
        tgt_phi=stack("tgt_phi").astype(np.uint8), tgt_vis=column("tgt_vis").astype(np.uint8),
        grip_uv=stack("grip_uv").astype(np.float32), eef_pose=stack("eef_pose").astype(np.float32),
        grip_open=column("grip_open").astype(np.float32),
        obj_ground_xy=ground("obj_ground_xy"), tgt_ground_xy=ground("tgt_ground_xy"),
        obj_table_theta=column("obj_table_theta").astype(np.float32),
        obj_elong=column("obj_elong").astype(np.float32),
        obj_ground_xy_raw=ground("obj_ground_xy"), tgt_ground_xy_raw=ground("tgt_ground_xy"),
        obj_phi_raw=stack("obj_phi").astype(np.uint8), obj_bbox_raw=stack("obj_bbox").astype(np.float32),
        actions=np.asarray(record["actions"], np.float32),
        chunk_boundary=np.zeros(len(record["actions"]), bool),
        chunks=np.zeros((0, 1, SO101.action_dim), np.float32),
        alpha=phases["alpha"], w_topk=phases["w_topk"], dxy=phases["dxy"],
        close_f=phases["close_f"], release_f=phases["release_f"],
        episode_id=int(episode), cell_key=json.dumps([record["obj_name"]]),
        instruction=str(record["task"]), scene="so101_real", policy="human-demo",
        source="human-demonstration",
        metadata=json.dumps(metadata, default=str, sort_keys=True),
    )

    # Mask sidecar (its suffix keeps it out of the bank glob): annotation can rerun without SAM 3.
    def mask_stack(tracked):
        blank = np.zeros(image_hw, bool)
        return np.stack([m.mask if m.mask is not None else blank for m in tracked])

    np.savez_compressed(
        out_dir / f"mem{index}_eid{episode}_mask.npz",
        obj=mask_stack(record["obj_masks"]), tgt=mask_stack(record["tgt_masks"]),
        obj_score=np.array([m.score for m in record["obj_masks"]], np.float32),
        tgt_score=np.array([m.score for m in record["tgt_masks"]], np.float32),
    )
    return path


def require_empty(folder: Path) -> None:
    """Refuse to write a memory into one that is there: the files of both would be read as one."""
    if any(folder.glob("mem*.npz")):
        raise SystemExit(f"{folder} already holds a memory: give another --tag, or move it away")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    from raag import paths

    parser.add_argument("--root", default=os.environ.get(
        "SO101_LEROBOT_ROOT", paths.path("SO101_LEROBOT")))
    parser.add_argument(
        "--output-root",
        default=paths.path("SO101_MEMORY"),
        help="memory root containing <tag>/<split>/<object> (RAAG_SO101_MEMORY overrides it)",
    )
    parser.add_argument("--tag", default="v1")
    parser.add_argument("--split", default="train")
    parser.add_argument("--profile", default="real_robot/outputs/calibration_data/profiles/lab_20260813")
    parser.add_argument("--episodes", default="", help="comma/range list, e.g. 0-19,40 (default: all)")
    parser.add_argument("--limit", type=int, default=0, help="stop after this many episodes")
    parser.add_argument("--dry-run", action="store_true", help="segment and QC only, no tracking")
    parser.add_argument("--phrase", default="",
                        help="the object phrase for every episode of this run instead of "
                             "TRACK_PHRASES, with the fallback rule off: to score a prompt, or "
                             "to build the bank of a scene whose object is not the toy those "
                             "were tuned on (live RAAG must then ask SAM3 the same phrase: "
                             "raag.sam3_phrases)")
    parser.add_argument("--max-d-close-mm", type=float, default=60.0,
                        help="reject an episode whose mask sits further than this from the "
                             "fingertips at the grasp frame")
    parser.add_argument("--max-follow-ratio", type=float, default=1.0,
                        help="reject if mask drift exceeds this multiple of hand travel")
    parser.add_argument("--max-pre-wobble-mm", type=float, default=150.0,
                        help="reject if the resting object estimate moves more than this")
    args = parser.parse_args()

    set_profile(SO101)
    recorded_profile = check_profile_matches_recording(Path(args.root), Path(args.profile))
    if recorded_profile:
        print(f"[bank] calibration {args.profile} matches the recording ({recorded_profile})",
              flush=True)
    videos = LeRobotVideoIndex(args.root, camera=TOP_CAMERA)
    table = LeRobotFrameTable(args.root)
    annotator = SO101Annotator(args.profile)

    wanted = _parse_episodes(args.episodes) or videos.episode_indices
    if args.limit:
        wanted = wanted[: args.limit]

    tracker = None if args.dry_run else Sam3Tracker(Sam3TrackerConfig(assume_present=True))
    root = Path(args.output_root) / args.tag / args.split
    print(f"[bank] {len(wanted)} episodes -> {root}", flush=True)

    counts: dict[str, int] = {}
    rejected = []
    for episode in wanted:
        data = table.episode(episode)
        name = object_of(data["task"])
        joints = data["state"]

        if args.dry_run:
            span = find_grasp(joints[:, SO101.grip_idx])
            ok = span is not None and span.is_physical_grasp(SO101)
            print(f"[bank] ep{episode:>2} {name:<7} "
                  + (f"close {span.close_f:>3} release {span.release_f:>3} "
                     f"plateau {span.plateau:6.2f} drop {span.drop():.3f} "
                     f"post {span.post_ratio():.3f} {'OK' if ok else 'REJECT'}"
                     if span else "no grasp span REJECT"), flush=True)
            counts[name] = counts.get(name, 0) + int(ok)
            continue

        phrase = args.phrase or TRACK_PHRASES[name]
        # An explicit --phrase is for scoring one prompt on its own; the rule stays off then.
        fallback = None if args.phrase else FALLBACK_PHRASES.get(name)
        frames = list(videos.frames(episode))
        record, reason = build_episode(
            episode, frames, joints, data["action"], data["task"],
            annotator, tracker, phrase,
            max_d_close_mm=args.max_d_close_mm, max_follow_ratio=args.max_follow_ratio,
            max_pre_wobble_mm=args.max_pre_wobble_mm, fallback_phrase=fallback,
            target_phrase=target_of(data["task"]),
        )
        if record is None:
            rejected.append((episode, reason))
            print(f"[bank] ep{episode:>2} {name:<7} REJECT: {reason}", flush=True)
            continue
        record["obj_name"] = name
        index = counts.get(name, 0)
        if index == 0:
            require_empty(root / name)
        image_hw = frames[0].shape[:2]
        frames = None      # do not hold the decoded frames across episodes
        path = save_sample(root / name, index, episode, record, annotator, tracker,
                           phrase, image_hw, Path(args.root).resolve().name)
        counts[name] = index + 1
        visible = int(sum(o.obj_vis for o in record["obs"]))
        t = record["tracking"]
        print(f"[bank] ep{episode:>2} {name:<7} {len(record['obs']):>3} frames, "
              f"vis {visible}/{len(record['obs'])}, "
              f"close {record['phases']['close_f']} release {record['phases']['release_f']}, "
              f"fb {int(sum(record['used_fallback'])):>3}, "
              f"d_close {t['d_close_mm']:5.1f} mm  follow_err {t['follow_err_mm']:5.1f} "
              f"(hand {t['hand_travel_mm']:.0f})  wobble {t['pre_wobble_mm']:5.1f} "
              f"-> {path.name}", flush=True)

    print(f"[bank] kept {sum(counts.values())} of {len(wanted)}: "
          + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())), flush=True)
    for episode, reason in rejected:
        print(f"[bank] rejected ep{episode}: {reason}", flush=True)
    return 0


def _parse_episodes(spec: str) -> list[int]:
    """"0-19,40" or "0+20+40" or "0 20 40" -> [0, ..., 19, 40].

    `+` and spaces also separate, as alternatives to commas.
    """
    if not spec.strip():
        return []
    out: list[int] = []
    for piece in spec.replace("+", ",").replace(" ", ",").split(","):
        piece = piece.strip()
        if "-" in piece:
            lo, hi = piece.split("-")
            out.extend(range(int(lo), int(hi) + 1))
        elif piece:
            out.append(int(piece))
    return sorted(set(out))


if __name__ == "__main__":
    raise SystemExit(main())
