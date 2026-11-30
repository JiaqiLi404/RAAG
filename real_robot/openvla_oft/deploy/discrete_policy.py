"""Official parallel-discrete OFT wrapper exposing SO101 action-bin logits."""

from __future__ import annotations

import contextlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from ...collection.images import image_to_uint8_hwc
from ..delta_guidance import ACTION_SEMANTICS, DELTA_REFERENCE
from .platform_guard import load_so101_constants

DEFAULT_UNNORM_KEY = "so101_raag_pick_place"


@contextlib.contextmanager
def _in_openvla_oft_checkout():
    """Run with the OpenVLA-OFT checkout as the working directory.

    Upstream ``get_vla`` syncs the OFT model code into the checkpoint by walking ``./prismatic/``
    relative to the working directory, and silently skips the sync anywhere else.
    """
    import prismatic

    root = Path(prismatic.__file__).resolve().parents[1]
    if not (root / "prismatic").is_dir():
        raise RuntimeError(
            f"{root} does not look like an OpenVLA-OFT checkout (no prismatic/ inside); "
            "the upstream model-code sync would silently not run"
        )
    previous = os.getcwd()
    os.chdir(root)
    try:
        yield root
    finally:
        os.chdir(previous)


def causal_action_logits(full_logits, action_tokens: int):
    """Align causal LM positions with all action labels, excluding the stop label."""
    if full_logits.shape[0] != 1 or full_logits.shape[1] < action_tokens + 2:
        raise RuntimeError(f"unexpected OFT logits shape: {tuple(full_logits.shape)}")
    result = full_logits[0, -(action_tokens + 2) : -2]
    if result.shape[0] != action_tokens:
        raise RuntimeError(
            f"causal action-logit slice has {result.shape[0]} positions, expected {action_tokens}"
        )
    return result


@dataclass
class SO101DiscretePolicyConfig:
    pretrained_checkpoint: str | Path
    unnorm_key: str = DEFAULT_UNNORM_KEY
    use_film: bool = True
    use_proprio: bool = True
    num_images_in_input: int = 2
    lora_rank: int = 32
    center_crop: bool = True
    export_image_size: int = 256
    load_in_8bit: bool = False
    load_in_4bit: bool = False
    use_l1_regression: bool = False
    use_diffusion: bool = False

    def __post_init__(self) -> None:
        if self.use_l1_regression or self.use_diffusion:
            raise ValueError(
                "parallel discrete policy cannot load a continuous action head"
            )
        if self.num_images_in_input != 2 or not self.use_proprio:
            raise ValueError(
                "SO101 discrete OFT requires top+wrist images and 6-D proprio"
            )


class SO101DiscretePolicy:
    """Load the official OFT model and return one logits tensor per observation."""

    action_semantics = ACTION_SEMANTICS

    def __init__(
        self,
        config: SO101DiscretePolicyConfig,
        openvla_oft_root: str | Path | None = None,
    ) -> None:
        self.config = config
        self.constants = load_so101_constants(openvla_oft_root)
        self.action_dim = int(self.constants.ACTION_DIM)
        self.chunk_size = int(self.constants.NUM_ACTIONS_CHUNK)

        from experiments.robot.openvla_utils import (  # noqa: PLC0415
            get_processor,
            get_proprio_projector,
            get_vla,
        )

        checkpoint = Path(config.pretrained_checkpoint)
        if not checkpoint.is_dir():
            raise FileNotFoundError(f"Checkpoint directory not found: {checkpoint}")
        config.pretrained_checkpoint = str(checkpoint)
        with _in_openvla_oft_checkout():
            self.vla = get_vla(config)
        self.processor = get_processor(config)
        self.proprio_projector = get_proprio_projector(
            config, self.vla.llm_dim, proprio_dim=int(self.constants.PROPRIO_DIM)
        )
        stats = getattr(self.vla, "norm_stats", None)
        if not stats or config.unnorm_key not in stats:
            raise RuntimeError(
                f"checkpoint has no normalization statistics for {config.unnorm_key!r}"
            )

    def prepare_camera_frame(self, frame: np.ndarray) -> np.ndarray:
        return image_to_uint8_hwc(frame, self.config.export_image_size)

    def _model_inputs(
        self,
        top_image: np.ndarray,
        wrist_image: np.ndarray,
        state: np.ndarray,
        instruction: str,
    ):
        import torch
        from experiments.robot.openvla_utils import (  # noqa: PLC0415
            DEVICE,
            normalize_proprio,
            prepare_images_for_vla,
        )

        images = prepare_images_for_vla(
            [
                self.prepare_camera_frame(top_image),
                self.prepare_camera_frame(wrist_image),
            ],
            self.config,
        )
        primary = images[0]
        prompt = (
            f"In: What action should the robot take to {instruction.lower()}?\nOut:"
        )
        inputs = self.processor(prompt, primary).to(DEVICE, dtype=torch.bfloat16)
        wrist_inputs = self.processor(prompt, images[1]).to(
            DEVICE, dtype=torch.bfloat16
        )
        inputs["pixel_values"] = torch.cat(
            [inputs["pixel_values"], wrist_inputs["pixel_values"]], dim=1
        )
        proprio_stats = self.vla.norm_stats[self.config.unnorm_key]["proprio"]
        normalized_state = normalize_proprio(state.copy(), proprio_stats)
        return inputs, normalized_state

    def _raw_bin_values(self, action_token_ids: np.ndarray) -> np.ndarray:
        discretized = self.vla.vocab_size - action_token_ids
        discretized = np.clip(
            discretized - 1,
            a_min=0,
            a_max=self.vla.bin_centers.shape[0] - 1,
        )
        normalized = np.asarray(self.vla.bin_centers[discretized], dtype=np.float64)
        normalized_actions = np.repeat(normalized[:, None], self.action_dim, axis=1)
        raw = self.vla._unnormalize_actions(normalized_actions, self.config.unnorm_key)
        return np.asarray(raw, dtype=np.float32).T

    def predict_action_logits(
        self,
        top_image: np.ndarray,
        wrist_image: np.ndarray,
        joint_state_deg: Sequence[float],
        instruction: str,
    ) -> dict[str, np.ndarray | str | int]:
        """Return ``[K,D,B]`` logits and the raw delta represented by every bin."""
        import torch

        state = np.asarray(joint_state_deg, dtype=np.float32).reshape(-1)
        if state.shape != (self.action_dim,) or not np.isfinite(state).all():
            raise ValueError(f"joint state must be finite ({self.action_dim},)")
        inputs, proprio = self._model_inputs(top_image, wrist_image, state, instruction)
        captured: dict[str, torch.Tensor] = {}

        def capture_logits(_module, _args, output):
            captured["logits"] = output.logits

        handle = self.vla.language_model.register_forward_hook(capture_logits)
        try:
            with torch.inference_mode():
                # Run the official forward; its own decoded actions are not used.
                self.vla.predict_action(
                    **inputs,
                    unnorm_key=self.config.unnorm_key,
                    proprio=proprio,
                    proprio_projector=self.proprio_projector,
                    action_head=None,
                    noisy_action_projector=None,
                    use_film=self.config.use_film,
                    do_sample=False,
                )
        finally:
            handle.remove()
        if "logits" not in captured:
            raise RuntimeError("official OFT language model did not expose logits")

        action_tokens = self.chunk_size * self.action_dim
        full_logits = captured["logits"]
        # Logits at the positions before each action label (causal LM shift, as in training).
        action_logits = causal_action_logits(full_logits, action_tokens)
        bins = int(self.vla.config.n_action_bins)
        token_ids = np.arange(
            int(self.vla.vocab_size) - bins,
            int(self.vla.vocab_size),
            dtype=np.int64,
        )
        if token_ids[0] < 0 or token_ids[-1] >= action_logits.shape[-1]:
            raise RuntimeError(
                f"action token ids {token_ids[[0, -1]].tolist()} do not fit "
                f"logits vocabulary {action_logits.shape[-1]}"
            )
        # Restrict every position to the action-bin tokens.
        unrestricted_ids = action_logits.argmax(dim=-1).cpu().numpy()
        selected = action_logits[:, token_ids].reshape(
            self.chunk_size, self.action_dim, bins
        )
        selected_ids = token_ids[selected.argmax(dim=-1).cpu().numpy()]
        decoded_greedy = self._raw_bin_values(token_ids)[
            np.arange(self.action_dim)[None, :],
            selected.argmax(dim=-1).cpu().numpy(),
        ]
        return {
            "action_bin_logits": selected.float().cpu().numpy(),
            "action_bin_values": self._raw_bin_values(token_ids),
            "greedy_delta_actions": decoded_greedy.astype(np.float32),
            "greedy_action_token_ids": selected_ids,
            "unrestricted_argmax_token_ids": unrestricted_ids.reshape(
                self.chunk_size, self.action_dim
            ),
            "action_token_log_mass": (
                torch.logsumexp(selected.float(), dim=-1)
                - torch.logsumexp(
                    action_logits.float(), dim=-1
                ).reshape(self.chunk_size, self.action_dim)
            ).cpu().numpy(),
            "action_semantics": self.action_semantics,
            "action_space": "delta",
            "delta_reference": DELTA_REFERENCE,
            "action_chunk_size": self.chunk_size,
            "action_dim": self.action_dim,
        }
