"""Convert one object's slice of a simulated (ManiSkill, WidowX) memory bank into an SO101 bank.

    python -m real_robot.perception.convert_sim_bank --source <fetched bank> --object carrot \\
        --tag <tag> [--tool-offset-m <m>] [--compare-tag <native SO101 bank tag>]

Poses move from the simulator world to the WidowX base frame (``--base-pose``), and the tool axes
are remapped so that SO101 tool +Z is the WidowX axis pointing down at pre-contact
(``--tool-remap``); ``--tool-offset-m`` optionally moves the tool point along that approach axis.
Memory actions are dropped (WidowX end-effector deltas are not SO101 joint targets), and ground XY
keeps the simulated pipeline's own estimate, moved into the base frame. Each sample records its
provenance and conversion in ``metadata.cross_domain`` (the SO101 controller loads such a bank only
with ``--allow-cross-domain-bank``). The source directory holds the bank's ``<cell>/memN_eidX``
files, ``MANIFEST.sha256`` (checked before anything is read) and ``SOURCE``; the output is
``<root>/<tag>/<split>/<object>/`` with the samples, their sidecars and ``conversion_report.json``,
and an existing non-empty output is never overwritten.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import re
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from raag.core.embodiment import SO101, WIDOWX, profile, set_profile
from raag.core.geometry import dxy_world, quat_mul, quat_rotate, rel_orient
from raag.memory.bank import PLANE_BACKPROJECT, MemoryBank
from raag.method.localize import grasp_endpoint, gripper_grasp_dist
from real_robot.so101 import REPO_ROOT, TRACK_PHRASES, memory_metadata, sha256_file

DEFAULT_TAG = "sim_ms25_v1"
# WidowX base pose in ManiSkill's bridge twins (BaseBridgeEnv._load_agent): x, y, z (m), yaw (deg).
DEFAULT_BASE_POSE = (0.127, 0.060, 0.85, 180.0)
# Not the bare PLANE_BACKPROJECT, which MemoryBank.load would re-project in the simulator's frame.
GROUND_ESTIMATOR = f"{PLANE_BACKPROJECT}:maniskill_world->so101_base"
# raag.endpoint_distance_m of the shipped evaluation config: the controller's QC uses it.
ENDPOINT_DISTANCE_M = 0.04
REMAP_AGREEMENT_MIN = 0.9
SIGNED_AXES = {
    "+x": (1.0, 0.0, 0.0), "-x": (-1.0, 0.0, 0.0),
    "+y": (0.0, 1.0, 0.0), "-y": (0.0, -1.0, 0.0),
    "+z": (0.0, 0.0, 1.0), "-z": (0.0, 0.0, -1.0),
}

# Image-space, phase and bookkeeping arrays: nothing in them depends on the world frame.
COPIED_KEYS = (
    "obj_center", "obj_area", "obj_bbox", "obj_theta", "obj_phi", "obj_vis",
    "tgt_center", "tgt_area", "tgt_bbox", "tgt_theta", "tgt_phi", "tgt_vis",
    "grip_uv", "obj_elong", "obj_phi_raw", "obj_bbox_raw",
    "chunk_boundary", "alpha", "w_topk", "dxy", "close_f", "release_f",
    "episode_id", "cell_key", "instruction", "scene", "policy",
)
# Frame- or robot-dependent arrays this module rewrites; a source key in neither list is dropped.
CONVERTED_KEYS = (
    "eef_pose", "obj_ground_xy", "tgt_ground_xy", "obj_ground_xy_raw", "tgt_ground_xy_raw",
    "obj_table_theta", "grip_open", "actions", "chunks", "source", "metadata",
)
# Attached by MemoryBank.load, not stored by the collector.
DERIVED_KEYS = ("table_z",)


class ConversionError(RuntimeError):
    """The source cannot be converted as asked; nothing has been written."""


# ---- geometry ---------------------------------------------------------------------------- #


def quat_about_y(degrees: float) -> np.ndarray:
    half = 0.5 * np.deg2rad(float(degrees))
    return np.array([np.cos(half), 0.0, np.sin(half), 0.0])


# WidowX axis pointing down at pre-contact -> quarter turn about local Y taking SO101 +Z onto it.
TOOL_REMAPS = {"+x": quat_about_y(90.0), "-x": quat_about_y(-90.0)}


def wrap_axis_angle(angle: np.ndarray) -> np.ndarray:
    """Wrap an undirected (pi-symmetric) table-plane angle to [-pi/2, pi/2)."""
    return (np.asarray(angle, float) + np.pi / 2.0) % np.pi - np.pi / 2.0


@dataclasses.dataclass(frozen=True)
class WorldToBase:
    """Simulator world -> robot base: ``p_base = Rz(yaw)^T (p_world - t)``."""

    x: float
    y: float
    z: float
    yaw_deg: float

    @property
    def yaw(self) -> float:
        return float(np.deg2rad(self.yaw_deg))

    def _rot2(self) -> np.ndarray:
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        return np.array([[c, -s], [s, c]])

    def points(self, p: np.ndarray) -> np.ndarray:
        out = np.asarray(p, float) - np.array([self.x, self.y, self.z])
        out[..., :2] = out[..., :2] @ self._rot2()     # row-vector form of R^T v
        return out

    def ground_xy(self, xy: np.ndarray) -> np.ndarray:
        return (np.asarray(xy, float) - np.array([self.x, self.y])) @ self._rot2()

    def quats(self, q: np.ndarray) -> np.ndarray:
        half = 0.5 * self.yaw
        inverse_yaw = np.array([np.cos(half), 0.0, 0.0, -np.sin(half)])
        return quat_mul(inverse_yaw, np.asarray(q, float))

    def theta(self, theta: np.ndarray) -> np.ndarray:
        return wrap_axis_angle(np.asarray(theta, float) - self.yaw)

    def height(self, z: float) -> float:
        return float(z) - self.z

    def as_dict(self) -> dict[str, Any]:
        return {"translation_m": [self.x, self.y, self.z], "yaw_deg": self.yaw_deg,
                "rule": "p_base = Rz(yaw)^T (p_world - translation); q_base = conj(q_yaw) * q_world"}


def down_axis(q: np.ndarray) -> tuple[str, float]:
    """The signed tool-local axis pointing most nearly straight down, and its tilt from vertical (deg)."""
    zs = {name: float(quat_rotate(q, axis)[2]) for name, axis in SIGNED_AXES.items()}
    name = min(zs, key=zs.get)
    return name, float(np.degrees(np.arccos(np.clip(-zs[name], -1.0, 1.0))))


def grip_to_so101(grip: np.ndarray) -> np.ndarray:
    """WidowX finger opening (m) -> SO101 gripper degrees, through both robots' measured anchors."""
    frac = (np.asarray(grip, float) - WIDOWX.grip_closed_empty) / (
        WIDOWX.grip_open_full - WIDOWX.grip_closed_empty)
    return SO101.grip_closed_empty + frac * (SO101.grip_open_full - SO101.grip_closed_empty)


GRIP_MAP = {
    "rule": "linear through (closed on nothing, fully open) of both robot profiles",
    "source_anchors": [WIDOWX.grip_closed_empty, WIDOWX.grip_open_full],
    "target_anchors": [SO101.grip_closed_empty, SO101.grip_open_full],
    "raw_kept_as": "grip_open_source",
}


def endpoint_of(eef: np.ndarray, close_f: int, endpoint_distance: float) -> tuple[int, int]:
    """The localize endpoint exactly as the SO101 controller's QC picks it."""
    eef = np.asarray(eef, float)
    cf = min(int(close_f), len(eef) - 1)
    return grasp_endpoint(gripper_grasp_dist(eef, cf)[:cf], cf, endpoint_distance), cf


def endpoint_diagnostics(eef, ground, theta, elong, visible, close_f, table_z,
                         endpoint_distance: float = ENDPOINT_DISTANCE_M) -> dict[str, Any]:
    """What the SO101 controller will see of one memory, in SO101 conventions (profile must be SO101)."""
    eef = np.asarray(eef, float)
    ground = np.asarray(ground, float)
    k, cf = endpoint_of(eef, close_f, endpoint_distance)
    finite = bool(np.all(np.isfinite(ground[k])))
    offset = dxy_world(ground[k], eef[k]) if finite else float("inf")
    qc = bool(np.asarray(visible)[k]) and finite and offset < endpoint_distance
    axis, tilt = down_axis(eef[k, 3:7])
    theta_k = float(np.asarray(theta, float)[k])
    relative = rel_orient(eef[k, 3:7], theta_k)
    return {
        "endpoint_frame": int(k), "close_frame": int(cf), "frames": int(len(eef)),
        "qc_endpoint_pass": qc,
        "down_axis": axis, "approach_tilt_deg": round(tilt, 1),
        "rel_orient_deg": None if not np.isfinite(relative) else round(float(np.degrees(relative)), 1),
        "elong": round(float(np.asarray(elong, float)[k]), 3),
        "tcp_height_above_table_mm": round(1000.0 * (float(eef[k, 2]) - float(table_z)), 1),
        "endpoint_xy_offset_mm": None if not finite else round(1000.0 * offset, 1),
        "endpoint_tcp_base_xy": [round(float(v), 4) for v in eef[k, :2]],
    }


# ---- source ------------------------------------------------------------------------------ #


def select_samples(source: Path, object_name: str) -> dict[str, str]:
    """The samples of a whole memory whose instruction names the object: {relative name: sha256} of their files."""
    digests: dict[str, str] = {}
    for sidecar in sorted(source.glob("*/mem*.json")):
        instruction = str(json.loads(sidecar.read_text(encoding="utf-8")).get("instruction", ""))
        if not re.search(rf"\b{re.escape(object_name)}\b", instruction, re.IGNORECASE):
            continue
        for suffix in (".json", ".npz", "_mask.npz", "_debug.npz", "_raw.mp4"):
            path = sidecar.with_name(sidecar.stem + suffix)
            if path.is_file():
                digests[path.relative_to(source).as_posix()] = sha256_file(path)
    if not digests:
        raise ConversionError(f"no sample under {source}/<cell>/ has an instruction that names {object_name!r}")
    return digests


def verify_manifest(source: Path) -> dict[str, str]:
    """Check every file the fetch listed against its sha256; return {relative name: digest}."""
    manifest = source / "MANIFEST.sha256"
    digests: dict[str, str] = {}
    problems: list[str] = []
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, name = line.split(None, 1)
        name = name.strip().lstrip("*")
        path = source / name
        if not path.is_file():
            problems.append(f"missing: {name}")
            continue
        if sha256_file(path) != digest.lower():
            problems.append(f"sha256 mismatch: {name}")
        digests[name] = digest.lower()
    if problems:
        raise ConversionError(f"{source} does not match its manifest -- refetch it:\n  "
                              + "\n  ".join(problems))
    if not digests:
        raise ConversionError(f"{manifest} lists no files")
    return digests


def read_source_record(source: Path) -> dict[str, str]:
    record: dict[str, str] = {}
    path = source / "SOURCE"
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            if "=" in line:
                key, value = line.split("=", 1)
                record[key.strip()] = value.strip()
    bank = record.setdefault("bank", str(Path(source).resolve())).replace("\\", "/")
    # <dataset>/<tag>/<split> of outputs/memory/<dataset>/<tag>/<split>, or of the older .../<dataset>/memory/<tag>/<split>
    match = (re.search(r"/memory/([^/]+)/([^/]+)/([^/]+)/?$", bank)
             or re.search(r"/([^/]+)/memory/([^/]+)/([^/]+)/?$", bank))
    record["source_bank"] = "/".join(match.groups()) if match else record.get("bank", str(source))
    return record


@dataclasses.dataclass
class SourceSample:
    name: str              # <cell>/memN_eidX, relative to the source directory
    path: Path
    loaded: dict[str, Any]  # what the simulated pipeline reads (MemoryBank.load)
    stored: dict[str, Any]  # what is on disk
    metadata: dict[str, Any]


def load_source(source: Path, digests: dict[str, str], object_name: str, whole: bool = False) -> list[SourceSample]:
    """The samples that ``digests`` lists; ``whole``: the source also holds others, which are left out."""
    previous = profile()
    set_profile(WIDOWX)   # MemoryBank.load falls back to the active profile's table height
    try:
        source = Path(source).resolve()
        bank = MemoryBank(tag="", split="", root=str(source))
        samples = []
        for index, raw_path in enumerate(bank.paths):
            path = Path(raw_path).resolve()
            name = path.relative_to(source).with_suffix("").as_posix()
            if f"{name}.npz" not in digests:
                if whole:
                    continue
                raise ConversionError(f"{path} is not in MANIFEST.sha256; refusing an unverified file")
            with np.load(path, allow_pickle=True) as data:
                stored = {key: data[key] for key in data.files}
            metadata = memory_metadata(stored)
            if metadata.get("cross_domain") is not None or metadata.get("robot") == SO101.name:
                raise ConversionError(f"{path} is already an SO101 memory; convert the simulated bank")
            instruction = str(np.asarray(stored.get("instruction", "")).item())
            if not re.search(rf"\b{re.escape(object_name)}\b", instruction, re.IGNORECASE):
                raise ConversionError(
                    f"{name}: instruction {instruction!r} does not name {object_name!r}; "
                    "the fetched slice holds another object")
            samples.append(SourceSample(name, path, bank.load(index), stored, metadata))
    finally:
        set_profile(previous)
    if not samples:
        raise ConversionError(f"no memN_eidX.npz samples under {source}/<cell>/")
    return samples


def choose_tool_remap(samples: list[SourceSample], frame: WorldToBase, requested: str,
                      endpoint_distance: float) -> dict[str, Any]:
    """Read the WidowX approach axis off every pre-contact endpoint and pick the matching remap."""
    axes = []
    for sample in samples:
        eef = np.asarray(sample.loaded["eef_pose"], float)
        k, _ = endpoint_of(eef, int(sample.loaded["close_f"]), endpoint_distance)
        axes.append(down_axis(frame.quats(eef[k, 3:7]))[0])
    counts = {axis: axes.count(axis) for axis in sorted(set(axes))}
    majority = max(counts, key=counts.get)
    agreement = counts[majority] / len(axes)
    if requested == "auto":
        if majority not in TOOL_REMAPS or agreement < REMAP_AGREEMENT_MIN:
            raise ConversionError(
                f"cannot read the WidowX approach axis from the data: the axis pointing down at the "
                f"pre-contact endpoints is {counts} over {len(axes)} memories (need >= "
                f"{REMAP_AGREEMENT_MIN:.0%} on +x or -x). Inspect the bank, then pass "
                "--tool-remap +x or -x explicitly.")
        chosen = majority
    else:
        chosen = requested
    return {
        "widowx_down_axis": chosen, "wxyz": TOOL_REMAPS[chosen].tolist(),
        "agreement": round(counts.get(chosen, 0) / len(axes), 3), "observed": counts,
        "selected_by": requested,
        "rule": "q_so101 = q_widowx_base * wxyz: SO101 tool +Z (approach) <- the WidowX axis that "
                "points down at pre-contact; tool Y (finger line) unchanged",
        "per_sample": dict(zip([s.name for s in samples], axes)),
    }


# ---- conversion -------------------------------------------------------------------------- #


def _git_state() -> dict[str, Any]:
    repo = REPO_ROOT
    try:
        head = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True, timeout=10).stdout.strip()
        dirty = bool(subprocess.run(["git", "-C", str(repo), "status", "--porcelain"],
                                    capture_output=True, text=True, check=True,
                                    timeout=30).stdout.strip())
        return {"git": head, "git_dirty": dirty}
    except (OSError, subprocess.SubprocessError):
        return {"git": None, "git_dirty": None}


def _first_visible(visible: np.ndarray, ground: np.ndarray) -> int | None:
    ok = np.asarray(visible).astype(bool) & np.all(np.isfinite(np.asarray(ground, float)), axis=1)
    return int(np.flatnonzero(ok)[0]) if ok.any() else None


def tool_point_offset(tool_offset_m: float) -> dict[str, Any]:
    """How the recalled tool point was moved, as recorded with every sample and in the report."""
    return {
        "m": float(tool_offset_m),
        "axis": "SO101 tool +Z (approach)",
        "rule": "p_so101 = p_widowx_base + m * R(q_so101) e_z, every frame",
    }


def convert_sample(sample: SourceSample, frame: WorldToBase, remap: dict[str, Any],
                   provenance: dict[str, Any], digests: dict[str, str],
                   endpoint_distance: float,
                   tool_offset_m: float = 0.0) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Arrays of the SO101-format sample and its diagnostics (no file is touched)."""
    loaded, stored, source_md = sample.loaded, sample.stored, sample.metadata
    eef_w = np.asarray(loaded["eef_pose"], float)
    q_fix = np.asarray(remap["wxyz"], float)
    position = frame.points(eef_w[:, :3])
    quats = quat_mul(frame.quats(eef_w[:, 3:7]), q_fix)
    quats /= np.linalg.norm(quats, axis=1, keepdims=True)
    if tool_offset_m:
        approach = np.stack([quat_rotate(q, (0.0, 0.0, 1.0)) for q in quats])
        position = position + float(tool_offset_m) * approach
    eef = np.concatenate([position, quats], axis=1)
    table_z_world = float(np.asarray(loaded["table_z"]).reshape(-1)[0])
    table_z = frame.height(table_z_world)
    obj_ground = frame.ground_xy(loaded["obj_ground_xy"])
    theta = frame.theta(loaded["obj_table_theta"])

    arrays: dict[str, np.ndarray] = {}
    for key in COPIED_KEYS:
        if key in stored:
            arrays[key] = np.asarray(stored[key])
    arrays["eef_pose"] = eef.astype(np.float32)
    arrays["obj_ground_xy"] = obj_ground.astype(np.float32)
    arrays["tgt_ground_xy"] = frame.ground_xy(loaded["tgt_ground_xy"]).astype(np.float32)
    for key in ("obj_ground_xy_raw", "tgt_ground_xy_raw"):
        if key in stored:
            arrays[key] = frame.ground_xy(stored[key]).astype(np.float32)
    arrays["obj_table_theta"] = theta.astype(np.float32)
    arrays["grip_open_source"] = np.asarray(stored["grip_open"], np.float32)
    arrays["grip_open"] = grip_to_so101(stored["grip_open"]).astype(np.float32)
    arrays["actions"] = np.zeros((0, SO101.action_dim), np.float32)
    arrays["chunks"] = np.zeros((0, 1, SO101.action_dim), np.float32)
    arrays["source"] = np.asarray(f"simulation:{np.asarray(stored.get('source', '')).item()}")
    dropped = sorted(set(stored) - set(COPIED_KEYS) - set(CONVERTED_KEYS) - set(DERIVED_KEYS))

    files = {name: digest for name, digest in digests.items()
             if name.startswith(sample.name + ".") or name.startswith(sample.name + "_")}
    metadata = {
        "scene": str(np.asarray(stored.get("scene", "")).item()),
        "robot": WIDOWX.name,
        "camera": f"maniskill:{source_md.get('camera', '3rd_view_camera')}",
        "image_hw": [int(v) for v in (source_md.get("image_hw") or [])],
        "ground_estimator": GROUND_ESTIMATOR,
        "two_view": False,
        "table_z": round(table_z, 5),
        "source_obj": source_md.get("source_obj"),
        "target_obj": source_md.get("target_obj"),
        "segmenter": {"backend": "maniskill_gt_segmentation"},
        "calibration": None,
        "tracking": None,
        "cross_domain": {
            **provenance,
            "source_sample": sample.name,
            "source_sha256": files,
            "source_robot": WIDOWX.name,
            "target_robot": SO101.name,
            "world_to_base": frame.as_dict(),
            "tool_remap": {k: v for k, v in remap.items() if k != "per_sample"},
            "tool_point_offset": tool_point_offset(tool_offset_m),
            "grip_open_map": GRIP_MAP,
            "actions": "dropped: WidowX end-effector deltas are not SO101 joint targets",
            "dropped_keys": dropped,
            "source_metadata": source_md,
        },
    }
    arrays["metadata"] = np.asarray(json.dumps(metadata, default=str, sort_keys=True))
    for key, value in arrays.items():
        if value.dtype == object:
            raise ConversionError(f"{sample.name}: {key} would be stored as a pickled object")

    previous = profile()
    set_profile(SO101)
    try:
        diag = endpoint_diagnostics(eef, obj_ground, theta, stored["obj_elong"], stored["obj_vis"],
                                    int(stored["close_f"]), table_z, endpoint_distance)
    finally:
        set_profile(previous)
    first = _first_visible(stored["obj_vis"], obj_ground)
    diag.update({
        "sample": sample.name,
        "episode_id": int(np.asarray(stored["episode_id"]).item()),
        "source_obj": source_md.get("source_obj"),
        "object_base_xy_first": None if first is None else [round(float(v), 4) for v in obj_ground[first]],
        "ground_rewritten_by_load": not np.allclose(
            np.asarray(loaded["obj_ground_xy"], float), np.asarray(stored["obj_ground_xy"], float),
            equal_nan=True),
        "dropped_keys": dropped,
    })
    debug = sample.path.with_name(sample.path.stem + "_debug.npz")
    if debug.is_file():
        with np.load(debug, allow_pickle=True) as data:
            truth = np.asarray(data["obj_xyz"], float)
        world_ground = np.asarray(loaded["obj_ground_xy"], float)

        def bias(i: int | None) -> float | None:
            if i is None or i >= len(truth) or not np.all(np.isfinite(world_ground[i])):
                return None
            return round(1000.0 * float(np.linalg.norm(world_ground[i] - truth[i, :2])), 1)

        diag["estimator_bias_first_mm"] = bias(first)
        diag["estimator_bias_endpoint_mm"] = bias(diag["endpoint_frame"])
    return arrays, diag


def _write_sidecars(sample: SourceSample, stem: Path, frame: WorldToBase) -> list[str]:
    written = []
    mask = sample.path.with_name(sample.path.stem + "_mask.npz")
    if mask.is_file():
        with np.load(mask, allow_pickle=False) as data:
            labels = np.asarray(data["mask"])
        # raag.memory.collect labels obj=1 / plate=2 / gripper=3; the SO101 readers want obj/tgt bools.
        np.savez_compressed(f"{stem}_mask.npz", obj=labels == 1, tgt=labels == 2)
        written.append(f"{stem.name}_mask.npz")
    video = sample.path.with_name(sample.path.stem + "_raw.mp4")
    if video.is_file():
        shutil.copy2(video, f"{stem}_raw.mp4")
        written.append(f"{stem.name}_raw.mp4")
    debug = sample.path.with_name(sample.path.stem + "_debug.npz")
    if debug.is_file():
        with np.load(debug, allow_pickle=True) as data:
            payload = {key: np.asarray(data[key]) for key in data.files}
        for key in ("obj_xyz", "tgt_xyz"):
            if key in payload:
                payload[key] = frame.points(payload[key]).astype(np.float32)
        np.savez(f"{stem}_debug.npz", **payload)
        written.append(f"{stem.name}_debug.npz")
    return written


def _median(values: list[Any]) -> float | None:
    finite = [float(v) for v in values if v is not None and np.isfinite(v)]
    return round(float(np.median(finite)), 1) if finite else None


def summarize(diagnostics: list[dict[str, Any]]) -> dict[str, Any]:
    rel = [abs(d["rel_orient_deg"]) for d in diagnostics if d.get("rel_orient_deg") is not None]
    objects = [d["object_base_xy_first"] for d in diagnostics if d.get("object_base_xy_first")]
    tcps = [d["endpoint_tcp_base_xy"] for d in diagnostics]
    return {
        "memories": len(diagnostics),
        "qc_endpoint_pass": int(sum(d["qc_endpoint_pass"] for d in diagnostics)),
        "median_abs_rel_orient_deg": _median(rel),
        "median_tcp_height_above_table_mm": _median([d["tcp_height_above_table_mm"] for d in diagnostics]),
        "median_endpoint_xy_offset_mm": _median([d["endpoint_xy_offset_mm"] for d in diagnostics]),
        "median_approach_tilt_deg": _median([d["approach_tilt_deg"] for d in diagnostics]),
        "down_axis": {a: sum(d["down_axis"] == a for d in diagnostics)
                      for a in sorted({d["down_axis"] for d in diagnostics})},
        "objects_in_front": [int(sum(xy[0] > 0 for xy in objects)), len(objects)],
        "endpoints_in_front": [int(sum(xy[0] > 0 for xy in tcps)), len(tcps)],
        "median_object_reach_m": (round(float(np.median([np.hypot(*xy) for xy in objects])), 3)
                                  if objects else None),
        "median_estimator_bias_first_mm": _median([d.get("estimator_bias_first_mm") for d in diagnostics]),
        "median_estimator_bias_endpoint_mm": _median([d.get("estimator_bias_endpoint_mm") for d in diagnostics]),
    }


def reference_summary(root: Path, tag: str, split: str, object_name: str,
                      endpoint_distance: float) -> dict[str, Any] | None:
    """The same numbers over a native SO101 bank, so the converted ones can be judged."""
    directory = root / tag / split / object_name
    paths = sorted(p for p in directory.glob("mem*.npz")
                   if not p.name.endswith(("_mask.npz", "_crop.npz", "_debug.npz")))
    if not paths:
        return None
    previous = profile()
    set_profile(SO101)
    rows = []
    try:
        for path in paths:
            with np.load(path, allow_pickle=False) as data:
                metadata = memory_metadata(data)
                if metadata.get("cross_domain") is not None:
                    return None
                row = endpoint_diagnostics(
                    data["eef_pose"], data["obj_ground_xy"], data["obj_table_theta"],
                    data["obj_elong"], data["obj_vis"], int(data["close_f"]),
                    float(metadata.get("table_z", 0.0)), endpoint_distance)
                first = _first_visible(data["obj_vis"], data["obj_ground_xy"])
                row["object_base_xy_first"] = (None if first is None else
                                               [float(v) for v in data["obj_ground_xy"][first]])
                rows.append(row)
    finally:
        set_profile(previous)
    summary = summarize(rows)
    summary["bank"] = f"{tag}/{split}/{object_name}"
    return summary


def plausibility_warnings(summary: dict[str, Any], remap: dict[str, Any]) -> list[str]:
    warnings = []
    for key, what in (("objects_in_front", "objects"), ("endpoints_in_front", "pre-contact TCPs")):
        front, total = summary[key]
        if total and front / total < 0.9:
            warnings.append(
                f"only {front}/{total} {what} lie in front of the base (x > 0) after the frame "
                "change: the --base-pose yaw is probably wrong for this simulator")
    if summary["down_axis"] != {"+z": summary["memories"]}:
        warnings.append(f"after the tool remap the downward tool axis is {summary['down_axis']}, "
                        "not +z everywhere: these grasps are not top-down on the SO101's convention")
    if remap["selected_by"] != "auto" and remap["agreement"] < REMAP_AGREEMENT_MIN:
        warnings.append(f"--tool-remap {remap['widowx_down_axis']} agrees with only "
                        f"{remap['agreement']:.0%} of the endpoints")
    return warnings


def convert_bank(source: Path, object_name: str, root: Path, tag: str = DEFAULT_TAG,
                 split: str = "train", base_pose: tuple[float, float, float, float] = DEFAULT_BASE_POSE,
                 tool_remap: str = "auto", endpoint_distance: float = ENDPOINT_DISTANCE_M,
                 dry_run: bool = False, compare_tag: str | None = "v1",
                 tool_offset_m: float = 0.0) -> dict[str, Any]:
    """Verify, convert and (unless ``dry_run``) write one object's memories. Returns the report."""
    source, root = Path(source), Path(root)
    if tool_remap not in ("auto", *TOOL_REMAPS):
        raise ConversionError(f"--tool-remap must be auto, +x or -x, not {tool_remap!r}")
    out_dir = root / tag / split / object_name
    if out_dir.exists() and any(out_dir.iterdir()) and not dry_run:
        raise ConversionError(f"{out_dir} is not empty; choose another --tag or move it away")
    whole = not (source / "MANIFEST.sha256").is_file()
    digests = select_samples(source, object_name) if whole else verify_manifest(source)
    record = read_source_record(source)
    samples = load_source(source, digests, object_name, whole)
    frame = WorldToBase(*(float(v) for v in base_pose))
    remap = choose_tool_remap(samples, frame, tool_remap, endpoint_distance)
    provenance = {
        "source_bank": record["source_bank"], "source_path": record.get("bank"),
        "source_host": record.get("host"), "fetched_utc": record.get("fetched_utc"),
        "selection": record.get("selection"),
        "converter": "real_robot.perception.convert_sim_bank",
        "converted_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        **_git_state(),
    }
    converted = [convert_sample(s, frame, remap, provenance, digests, endpoint_distance,
                                tool_offset_m)
                 for s in samples]
    diagnostics = [diag for _, diag in converted]
    summary = summarize(diagnostics)
    report = {
        "object": object_name, "output": str(out_dir), "dry_run": bool(dry_run),
        "provenance": provenance, "world_to_base": frame.as_dict(), "tool_remap": remap,
        "tool_point_offset": tool_point_offset(tool_offset_m),
        "endpoint_distance_m": endpoint_distance, "summary": summary,
        "reference": (reference_summary(root, compare_tag, split, object_name, endpoint_distance)
                      if compare_tag else None),
        "samples": diagnostics,
    }
    report["warnings"] = plausibility_warnings(summary, remap)
    if dry_run:
        return report
    out_dir.mkdir(parents=True, exist_ok=True)
    for index, (sample, (arrays, diag)) in enumerate(zip(samples, converted)):
        stem = out_dir / f"mem{index}_eid{diag['episode_id']}"
        np.savez(f"{stem}.npz", **arrays)
        diag["written"] = [f"{stem.name}.npz", *_write_sidecars(sample, stem, frame)]
    (out_dir / "conversion_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return report


def _num(value: Any) -> float:
    return float("nan") if value is None else float(value)


def print_report(report: dict[str, Any]) -> None:
    summary, remap = report["summary"], report["tool_remap"]
    frame = report["world_to_base"]
    print(f"{report['provenance']['source_bank']} -> {report['output']}"
          f"{'  (dry run: nothing written)' if report['dry_run'] else ''}")
    print(f"world->base: t={frame['translation_m']} yaw={frame['yaw_deg']} deg; "
          f"objects in front {summary['objects_in_front'][0]}/{summary['objects_in_front'][1]}, "
          f"pre-contact TCPs in front {summary['endpoints_in_front'][0]}/{summary['endpoints_in_front'][1]}, "
          f"median object reach {summary['median_object_reach_m']} m")
    print(f"tool remap: WidowX {remap['widowx_down_axis']} down ({remap['selected_by']}, "
          f"agreement {remap['agreement']:.0%}, observed {remap['observed']}) -> q_fix {remap['wxyz']}")
    offset = report.get("tool_point_offset") or {}
    if offset.get("m"):
        print(f"tool point moved {1000.0 * offset['m']:.1f} mm along the SO101 approach axis (tool +Z)")
    print(f"{'sample':24s} {'ep':>5s} {'end':>4s} {'down':>4s} {'tilt':>5s} {'rel':>6s} "
          f"{'h(mm)':>6s} {'xy(mm)':>6s} {'QC':>4s} {'bias0':>6s} {'biasE':>6s}")
    for d in report["samples"]:
        print(f"{d['sample'][-24:]:24s} {d['episode_id']:5d} {d['endpoint_frame']:4d} "
              f"{d['down_axis']:>4s} {d['approach_tilt_deg']:5.1f} "
              f"{_num(d['rel_orient_deg']):6.1f} {d['tcp_height_above_table_mm']:6.1f} "
              f"{_num(d['endpoint_xy_offset_mm']):6.1f} "
              f"{'ok' if d['qc_endpoint_pass'] else 'REJ':>4s} "
              f"{_num(d.get('estimator_bias_first_mm')):6.1f} "
              f"{_num(d.get('estimator_bias_endpoint_mm')):6.1f}")
    keys = ("qc_endpoint_pass", "median_abs_rel_orient_deg", "median_tcp_height_above_table_mm",
            "median_endpoint_xy_offset_mm", "median_approach_tilt_deg")
    print("converted: " + ", ".join(f"{k}={summary[k]}" for k in keys) + f" of {summary['memories']}")
    reference = report.get("reference")
    if reference:
        print(f"reference {reference['bank']}: "
              + ", ".join(f"{k}={reference[k]}" for k in keys) + f" of {reference['memories']}")
    if summary["median_estimator_bias_first_mm"] is not None:
        print(f"sim ground-XY estimator vs simulator truth: median {summary['median_estimator_bias_first_mm']} mm "
              f"(first frame), {summary['median_estimator_bias_endpoint_mm']} mm (endpoint)")
    for warning in report["warnings"]:
        print(f"WARNING: {warning}")


def main(argv: list[str] | None = None) -> int:
    from raag import paths

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, required=True,
                        help="a ManiSkill3 memory's split folder (outputs/memory/maniskill_25main/v1/train), of which "
                             "the samples whose instruction names the object are taken, or a fetched slice of one "
                             "with its MANIFEST.sha256")
    parser.add_argument("--object", default="carrot",
                        help="object the slice holds; also the output subdirectory the controller filters on")
    parser.add_argument("--tag", default=DEFAULT_TAG)
    parser.add_argument("--split", default="train")
    parser.add_argument("--root", type=Path, default=Path(paths.path("SO101_MEMORY")),
                        help="SO101 memory root (RAAG_SO101_MEMORY overrides the default)")
    parser.add_argument("--base-pose", type=float, nargs=4, metavar=("X", "Y", "Z", "YAW_DEG"),
                        default=DEFAULT_BASE_POSE,
                        help="robot base pose in the simulator world (default: ManiSkill bridge twin)")
    parser.add_argument("--tool-remap", choices=("auto", *TOOL_REMAPS), default="auto",
                        help="which WidowX tool axis is the approach axis (auto: read from the data)")
    parser.add_argument("--endpoint-distance", type=float, default=ENDPOINT_DISTANCE_M)
    parser.add_argument("--compare-tag", default="v1",
                        help="native SO101 bank to print the same diagnostics for ('' to skip)")
    parser.add_argument("--tool-offset-m", type=float, default=0.0,
                        help="move the recalled tool point this far along the SO101 approach axis "
                             "(tool +Z, toward the fingertips), e.g. 0.024")
    parser.add_argument("--dry-run", action="store_true", help="verify and report; write nothing")
    args = parser.parse_args(argv)

    if args.object not in TRACK_PHRASES:
        parser.error(f"the SO101 controller has no SAM3 prompt for {args.object!r}; "
                     f"choose one of {sorted(TRACK_PHRASES)}")
    try:
        report = convert_bank(args.source, args.object, args.root, args.tag, args.split,
                              tuple(args.base_pose), args.tool_remap, args.endpoint_distance,
                              args.dry_run, args.compare_tag or None, args.tool_offset_m)
    except ConversionError as exc:
        print(f"ERROR: {exc}")
        return 2
    print_report(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
