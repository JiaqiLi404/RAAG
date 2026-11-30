"""PolicyAdapters over the SIMPLER policies' own released inference code: the SimplerEnv fork's OpenVLA-7B and
SpatialVLA wrappers, so preprocessing, de-normalization and the gripper mapping are the published ones. The
wrappers are single-step and keep per-episode state (``on_reset``); each step's world_vector (3) + rot_axangle (3)
+ gripper (1, {-1 close, +1 open}) is one env-ready action. simpler_env is imported inside ``load()`` only.
"""
from __future__ import annotations

import numpy as np

from raag.core.interfaces import PolicyAdapter


class _SimplerBridgePolicy(PolicyAdapter):
    """Shared shell over a single-step WidowX bridge inference object."""

    chunk_len = 1

    def __init__(self, init=None, policy_setup="widowx_bridge", **_ignored):
        # **_ignored: the OFT sampling kwargs (temperature / do_sample / top_k) the drivers pass to every policy
        self.init = init or self.name
        self.name = self.init
        self.policy_setup = policy_setup
        self.model = None

    def load(self):   # subclass builds self.model; returns self
        raise NotImplementedError

    def on_reset(self, task_description=None):
        """Re-arm the wrapper's per-episode state; the rollout loops call it after every reset."""
        if self.model is not None and task_description is not None:
            self.model.reset(str(task_description))

    def _step_once(self, image, task, eef_pos):
        try:
            _raw, action = self.model.step(image, task, eef_pos=eef_pos)
        except TypeError:   # wrappers without the eef_pos argument take image + language only
            _raw, action = self.model.step(image, task)
        return np.concatenate([np.asarray(action["world_vector"], np.float32).reshape(3),
                               np.asarray(action["rot_axangle"], np.float32).reshape(3),
                               np.asarray(action["gripper"], np.float32).reshape(-1)[:1]]
                              ).reshape(1, 7).astype(np.float32)

    def predict_chunk(self, policy_input):
        return self._step_once(policy_input["image"], policy_input["task_descriptions"][0],
                               policy_input.get("eef_pos"))

    def predict_chunk_batch(self, policy_input, guides=None):
        """[N, 1, 7]: one wrapper step per row; every row shares the single env's image."""
        if guides is not None:
            raise NotImplementedError("decode-time guidance needs a token-decoding head (OFT)")
        tasks = policy_input["task_descriptions"]
        image, eef = policy_input["image"], policy_input.get("eef_pos")
        return np.stack([self._step_once(image, t, eef) for t in tasks], 0)

    def is_close_cmd(self, action):
        return float(np.asarray(action).reshape(-1)[6]) < 0.0

    def encode_crops(self, crops):
        # one policy-independent encoder (raag.memory.crop_encoder) for every SIMPLER policy and its bank
        from raag.memory.crop_encoder import encode_crops
        return encode_crops(crops)


class SimplerOpenVLAPolicy(_SimplerBridgePolicy):
    name = "simpler-openvla"

    def load(self):
        if self.model is not None:
            return self
        from simpler_env.policies.openvla.openvla_model import OpenVLAInference

        from raag import paths
        self.model = OpenVLAInference(saved_model_path=paths.path("OPENVLA_7B"),
                                      policy_setup=self.policy_setup)
        return self


class SimplerSpatialVLAPolicy(_SimplerBridgePolicy):
    name = "simpler-spatialvla"

    def load(self):
        if self.model is not None:
            return self
        from simpler_env.policies.spatialvla.spatialvla_model import SpatialVLAInference

        from raag import paths
        self.model = SpatialVLAInference(saved_model_path=paths.path("SPATIALVLA_BRIDGE"),
                                         policy_setup=self.policy_setup)
        return self
