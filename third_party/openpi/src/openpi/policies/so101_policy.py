"""Transforms for the physical SO-ARM101, adapted from `libero_policy`.

The arm has six joints -- five for the arm, one for the gripper -- and two cameras: a base-fixed
top view and a wrist view. Both are stored at 256x256, matching the export the OpenVLA-OFT arm
trains from, so the two policies see the same pixels and a difference in results is about the
model rather than the image pipeline.

The one thing worth reading carefully is the action space. The SO101 records ABSOLUTE joint
targets in degrees, and pi0 models are trained on deltas relative to the first state of each
chunk. The conversion is applied in the data config, not here, but it is the reason this
platform needs one: with absolute targets, `actions[t:t+H]` is very nearly `state[t]` plus a
small increment, so the state alone almost determines the answer. An OpenVLA-OFT run on the same
data converged onto exactly that shortcut -- swapping the entire scene moved its output by 0.01
degrees while swapping proprioception moved it by up to 23 -- and never learned to use its
cameras at all. Taking the delta removes the shortcut rather than hoping the model ignores it.
"""

import dataclasses

import einops
import numpy as np

from openpi import transforms
from openpi.models import model as _model

SO101_ACTION_DIM = 6


def make_so101_example() -> dict:
    """A random input in the shape the policy server receives."""
    return {
        "observation/state": np.random.rand(SO101_ACTION_DIM),
        "observation/image": np.random.randint(256, size=(256, 256, 3), dtype=np.uint8),
        "observation/wrist_image": np.random.randint(256, size=(256, 256, 3), dtype=np.uint8),
        "prompt": "Put the carrot on the black plate.",
    }


def _parse_image(image) -> np.ndarray:
    image = np.asarray(image)
    if np.issubdtype(image.dtype, np.floating):
        image = (255 * image).astype(np.uint8)
    if image.shape[0] == 3:
        image = einops.rearrange(image, "c h w -> h w c")
    return image


@dataclasses.dataclass(frozen=True)
class SO101Inputs(transforms.DataTransformFn):
    """Dataset and live observations into the shape the model expects."""

    model_type: _model.ModelType

    def __call__(self, data: dict) -> dict:
        base_image = _parse_image(data["observation/image"])
        wrist_image = _parse_image(data["observation/wrist_image"])

        inputs = {
            "state": data["observation/state"],
            "image": {
                "base_0_rgb": base_image,
                "left_wrist_0_rgb": wrist_image,
                # This arm has one wrist camera; the second slot is zero-filled and masked off.
                "right_wrist_0_rgb": np.zeros_like(base_image),
            },
            "image_mask": {
                "base_0_rgb": np.True_,
                "left_wrist_0_rgb": np.True_,
                "right_wrist_0_rgb": np.True_
                if self.model_type == _model.ModelType.PI0_FAST
                else np.False_,
            },
        }

        # Only present during training.
        if "actions" in data:
            inputs["actions"] = data["actions"]
        if "prompt" in data:
            inputs["prompt"] = data["prompt"]
        return inputs


@dataclasses.dataclass(frozen=True)
class SO101Outputs(transforms.DataTransformFn):
    """Model output back to the six joint values the robot takes. Inference only."""

    def __call__(self, data: dict) -> dict:
        # The model emits its full action dimension; everything past the sixth is padding.
        return {"actions": np.asarray(data["actions"][:, :SO101_ACTION_DIM])}
