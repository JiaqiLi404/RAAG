"""SAM 3 video tracking: seed a concept with text once, follow it through the episode.

Tracking carries the object through the grasp and the carry, where the gripper covers it. Each
role gets its own session, since a joint session reports instances by object id without saying
which phrase each belongs to. `Sam3Stream` runs the same model one frame at a time on the robot,
so the bank and the live policy share one perception path.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class TrackedMask:
    """One role's mask on one frame. `mask=None` means the tracker lost it.

    `candidates` holds every instance on the frame, best score first, so a caller can choose on
    something other than score; `mask`/`score`/`object_id` mirror `candidates[0]`.
    """

    mask: np.ndarray | None
    score: float
    object_id: int | None
    candidates: list = field(default_factory=list)


@dataclass
class Candidate:
    """One instance on one frame."""

    mask: np.ndarray
    score: float
    object_id: int


@dataclass
class Sam3TrackerConfig:
    model_path: str | None = None      # snapshot dir; the SAM3 paths key when None
    device: str = "cuda"
    dtype: str = "float32"
    # Keep the highest-scoring instance per frame: the scene holds one of each object.
    keep_best_only: bool = True

    # assume_present: write the gates below into the model config and check the modules use them.
    assume_present: bool = False
    detection_threshold: float = 0.5         # SAM 3's shipped values, all three
    new_detection_threshold: float = 0.7
    high_confidence_threshold: float = 0.8

    def resolve(self) -> str:
        if self.model_path:
            path = Path(self.model_path).expanduser()
        else:
            from raag import paths

            path = Path(paths.path("SAM3")).expanduser()
        if not path.is_dir():
            raise FileNotFoundError(
                f"SAM 3 snapshot not found: {path}. facebook/sam3 is gated: request access on its page, then run "
                "`bash requirements/download.sh login` and `bash requirements/download.sh models sam3`, "
                "or set RAAG_SAM3 to the folder of your copy."
            )
        return str(path.resolve())

    def fingerprint(self) -> dict[str, Any]:
        """Recorded in the bank; deployment must match it exactly."""
        return {
            "backend": "sam3_video",
            "model_path": self.resolve(),
            "model_revision": model_revision(Path(self.resolve())),
            "dtype": self.dtype,
            "keep_best_only": self.keep_best_only,
            "assume_present": self.assume_present,
            "detection_threshold": self.detection_threshold,
            "new_detection_threshold": self.new_detection_threshold,
            "high_confidence_threshold": self.high_confidence_threshold,
        }


def model_revision(folder: Path) -> str:
    """A snapshot's revision: the commit that `hf download --local-dir` noted beside its files, else the folder's name,
    which in the Hugging Face cache is the commit."""
    noted = folder / ".cache/huggingface/download/config.json.metadata"
    if noted.is_file():
        commit = noted.read_text(encoding="utf-8").split("\n", 1)[0].strip()
        if re.fullmatch(r"[0-9a-f]{40}", commit):
            return commit
    return folder.name


def portable_segmenter_fingerprint(value: dict[str, Any] | None) -> dict[str, Any] | None:
    """A segmenter fingerprint without its host path; float32 and bfloat16 count as one mode."""
    if not value:
        return value
    out = dict(value)
    model_path = out.pop("model_path", None)
    if model_path and not out.get("model_revision"):
        out["model_revision"] = re.split(r"[\\/]", str(model_path).rstrip("\\/"))[-1]
    if out.get("backend") == "sam3_video" and out.get("dtype") in {
        "float32",
        "bfloat16",
    }:
        out["dtype"] = "float32-or-bfloat16"
    return out


class Sam3Tracker:
    """Load once; run `track_episode` per (episode, role)."""

    def __init__(self, config: Sam3TrackerConfig | None = None):
        self.config = config or Sam3TrackerConfig()
        import torch
        from transformers import AutoConfig, Sam3VideoModel, Sam3VideoProcessor

        path = self.config.resolve()
        self._torch = torch
        self.dtype = getattr(torch, self.config.dtype)
        self.processor = Sam3VideoProcessor.from_pretrained(path)

        model_config = AutoConfig.from_pretrained(path)
        self.requested_gates = self._gate_values() if self.config.assume_present else {}
        for name, value in self.requested_gates.items():
            if not hasattr(model_config, name):
                raise AttributeError(
                    f"SAM 3 video config has no {name!r}; the gate names changed and the "
                    "'object is always present' prior would silently stop applying."
                )
            setattr(model_config, name, value)

        self.model = (
            Sam3VideoModel.from_pretrained(path, config=model_config, dtype=self.dtype)
            .to(self.config.device)
            .eval()
        )
        if self.requested_gates:
            self.applied_gates = self._verify_gates()

    def _gate_values(self) -> dict[str, float]:
        return {
            "score_threshold_detection": self.config.detection_threshold,
            "new_det_thresh": self.config.new_detection_threshold,
            "high_conf_thresh": self.config.high_confidence_threshold,
        }

    def _verify_gates(self) -> dict[str, Any]:
        """Check that the configured gates reached the modules that read them.

        `Sam3VideoModel.__init__` copies the gates from the config into module attributes, so
        they are set in the config before construction and read back here.
        """
        found: dict[str, Any] = {}
        for name, wanted in self.requested_gates.items():
            holders = [
                module for module in self.model.modules() if hasattr(module, name)
            ]
            if not holders:
                raise AttributeError(
                    f"No module carries {name!r} after construction; the prior cannot be "
                    "verified, so it must not be assumed to hold."
                )
            actual = {float(getattr(module, name)) for module in holders}
            if actual != {float(wanted)}:
                raise RuntimeError(
                    f"{name}: modules report {sorted(actual)}, expected {wanted}. The "
                    "'object is always present' prior did not take effect."
                )
            found[name] = {"value": float(wanted), "modules": len(holders)}
        return found

    def track_episode(
        self, frames: list[np.ndarray], phrase: str
    ) -> list[TrackedMask]:
        """Track one concept through one episode.

        Args:
            frames: the episode's RGB frames, in order, each (H, W, 3) uint8.
            phrase: the text prompt that seeds the concept.

        Returns:
            One `TrackedMask` per input frame, in order.
        """
        torch = self._torch
        if not frames:
            return []
        height, width = frames[0].shape[:2]

        session = self.processor.init_video_session(
            video=frames,
            inference_device=self.config.device,
            dtype=self.dtype,
        )
        self.processor.add_text_prompt(session, phrase)

        results: list[TrackedMask] = []
        for index in range(len(frames)):
            with torch.inference_mode():
                raw = self.model(inference_session=session, frame_idx=index)
            output = self.processor.postprocess_outputs(
                session, raw, original_sizes=[[height, width]]
            )
            results.append(self._pick(output))
        return results

    # ---- streaming: the same tracker, one frame at a time --------------------------- #

    def start_stream(self, phrase: str, image_hw: tuple[int, int]) -> "Sam3Stream":
        """Open a live session seeded with `phrase`, fed one frame at a time.

        Same weights, gates and per-frame model call as `track_episode`, with the frames
        arriving one by one.
        """
        session = self.processor.init_video_session(
            inference_device=self.config.device, dtype=self.dtype
        )
        self.processor.add_text_prompt(session, phrase)
        return Sam3Stream(self, session, image_hw)

    def _pick(self, output) -> TrackedMask:
        """Every instance on this frame, highest score first.

        Reads the plain dict `postprocess_outputs` returns (parallel `object_ids` / `scores` /
        `masks`), not the model's raw output.
        """
        if not isinstance(output, dict):
            raise TypeError(
                f"expected the postprocessed dict, got {type(output).__name__}; "
                "the processor's return shape changed"
            )
        missing = {"object_ids", "scores", "masks"} - set(output)
        if missing:
            raise KeyError(f"postprocessed output is missing {sorted(missing)}; has {sorted(output)}")

        ids = output["object_ids"]
        if ids is None or len(ids) == 0:
            return TrackedMask(mask=None, score=0.0, object_id=None)

        scores = np.asarray(_to_numpy(output["scores"])).reshape(-1)
        masks = _to_numpy(output["masks"])
        identifiers = np.asarray(_to_numpy(ids)).reshape(-1)

        candidates = []
        for index in np.argsort(-scores):
            mask = np.asarray(masks[index]).astype(bool)
            while mask.ndim > 2:
                mask = mask[0]
            candidates.append(Candidate(mask=mask, score=float(scores[index]),
                                        object_id=int(identifiers[index])))
        best = candidates[0]
        return TrackedMask(mask=best.mask, score=best.score, object_id=best.object_id,
                           candidates=candidates)


def _to_numpy(value):
    return value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)


class Sam3Stream:
    """One live tracking session. `push` returns that frame's mask, as the bank would have it."""

    def __init__(self, tracker: Sam3Tracker, session, image_hw: tuple[int, int]):
        self.tracker = tracker
        self.session = session
        self.image_hw = (int(image_hw[0]), int(image_hw[1]))

    def push(self, rgb: np.ndarray) -> TrackedMask:
        """Feed one RGB frame; get the tracked mask for it."""
        torch = self.tracker._torch
        if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError(f"expected (H, W, 3) uint8 RGB, got {rgb.shape} {rgb.dtype}")
        if rgb.shape[:2] != self.image_hw:
            raise ValueError(
                f"frame is {rgb.shape[:2]}, session was opened for {self.image_hw}; the mask "
                "geometry and the camera calibration both assume one frame size"
            )
        # The streaming API takes the processed frame in the model call.
        inputs = self.tracker.processor(
            images=rgb,
            device=self.tracker.config.device,
            return_tensors="pt",
        ).to(self.tracker.model.device)
        with torch.inference_mode():
            raw = self.tracker.model(
                inference_session=self.session,
                frame=inputs.pixel_values[0],
                reverse=False,
            )
        output = self.tracker.processor.postprocess_outputs(
            self.session, raw, original_sizes=inputs.original_sizes
        )
        return self.tracker._pick(output)
