"""The interfaces the method consumes, so it ports across models and environments.

  SceneAdapter  = the environment-specific logic (cameras, annotation, action space, success, object and
                  receptacle identity, episode grid, policy-input packing).
  PolicyAdapter = the model-specific logic (load, predict an action chunk, gripper convention).
  RelationalObs = the per-frame annotation a SceneAdapter produces and the stages consume.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


@dataclass
class RelationalObs:
    """One frame of standardized annotation. 2D fields are image-normalized to [0,1]; a field is
    nan / vis=0 when its mask is unavailable. The core never sees raw pixels or sim internals."""

    # grasp-target object
    obj_center: np.ndarray   # (2,) uv
    obj_area: float
    obj_bbox: np.ndarray     # (2,) w,h frac
    obj_theta: float
    obj_phi: np.ndarray      # (16,16) uint8 texture-free shape
    obj_vis: int

    # place target (e.g. plate); tgt_vis=0 if the task has no place target
    tgt_center: np.ndarray
    tgt_area: float
    tgt_bbox: np.ndarray
    tgt_theta: float
    tgt_phi: np.ndarray
    tgt_vis: int

    # gripper / proprio
    grip_uv: np.ndarray      # (2,) projected TCP / fixed wrist ref (nan if behind cam)
    eef_pose: np.ndarray     # (7,) p(3)+quat(4 wxyz)
    grip_open: float         # gripper openness scalar (adapter-normalized; episode starts open)

    # deployable ground positions (x, y): a mask's centroid back-projected onto the table plane (nan if absent)
    obj_ground_xy: np.ndarray | None = None
    tgt_ground_xy: np.ndarray | None = None
    obj_table_theta: float | None = None    # object long-axis angle in the TABLE plane (mask PCA back-projected)
    obj_elong: float | None = None          # object elongation 0..1 (0=round -> orientation term ignored)
    table_z: float | None = None

    # not saved: video overlays and the online occlusion test
    rgb: np.ndarray | None = None
    obj_mask: np.ndarray | None = None
    tgt_mask: np.ndarray | None = None
    grip_mask: np.ndarray | None = None    # gripper segmentation (online occlusion-skip of obj/tgt ground)

    # deployable object estimate (the mask-centroid ray cut at the gripper's height), read by the grasp checks;
    # tgt_xyz is unused (None)
    obj_xyz: np.ndarray | None = None
    tgt_xyz: np.ndarray | None = None

    # the simulator's object / receptacle positions (None on real robots): scoring and diagnosis only
    sim_obj_xyz: np.ndarray | None = None
    sim_tgt_xyz: np.ndarray | None = None


class SceneAdapter(ABC):
    """Dataset/environment plugin, one subclass per environment (ManiSkill, SIMPLER, the real robot).

    Besides the methods below, the stages and the batched evaluation call: ``robot`` (a RobotProfile),
    ``annotate(obs, i)`` / ``rgb_frame(obs, i)`` / ``success(i)`` per batch row, ``frame_obs(obs, i=)`` (mask,
    object+gripper crop), ``servo_action(eef_star, q_star, i=)``, ``predict_chunk_pose(chunk, i)``,
    ``retarget_chunk(..., i=)``, and ``num_envs``, ``hard_horizon``, ``step_batch``, ``reset_batch``,
    ``restore_state_batch``, ``success_vec``, ``terminated_vec``, ``policy_input_gather``."""

    name: str = "scene"
    action_dim: int = 7

    @abstractmethod
    def make(self):
        """Build the environment / connect the robot. Returns self."""

    @abstractmethod
    def episode_grid(self, split: str, n_pos: int) -> list:
        """[(cell_key, [episode_id, ...]), ...] defining collection coverage cells."""

    @abstractmethod
    def reset(self, episode_id: int, seed: int, split: str):
        """Reset to an episode; return the raw obs."""

    @abstractmethod
    def step(self, action):
        """Apply one env-ready action; return the raw obs."""

    @abstractmethod
    def terminated(self) -> bool:
        """Whether the last step terminated/truncated the episode."""

    @abstractmethod
    def success(self) -> bool:
        """Task success at the current state."""

    @abstractmethod
    def annotate(self, obs) -> RelationalObs:
        """Standardized per-frame annotation (GT segmentation in sim, SAM on a real robot)."""

    @abstractmethod
    def policy_input(self, obs) -> dict:
        """Pack the obs into the model-neutral dict a PolicyAdapter consumes
        ({main_images, wrist_images, states, task_descriptions})."""

    @abstractmethod
    def instruction(self) -> str:
        ...

    @abstractmethod
    def metadata(self) -> dict:
        """Reproducibility metadata (backend, camera params, object ids, ...)."""

    def cell_dirname(self, cell_key) -> str:
        return "_".join(str(x) for x in (cell_key if isinstance(cell_key, (tuple, list)) else (cell_key,)))

    def own_memory_cell(self, episode_id, seed) -> str | None:
        """The memory cell recorded on THIS episode's own configuration, or None when the evaluation's
        configurations are disjoint from the memory's by construction (ManiSkill's OOD grid). The evaluation never
        retrieves from that cell."""
        return None

    def rgb_frame(self, obs) -> np.ndarray:
        """RGB frame for eval video. Default derives from annotate(); adapters may override (cheaper)."""
        return self.annotate(obs).rgb

    # ---- eval / failure-collection conditions (env-specific; the generic drivers read ONLY these) ----
    @staticmethod
    def eval_conditions() -> list:
        """Opaque condition dicts (each >= {'label','column','split'}). Drivers iterate them and rebuild
        a scene per condition via make_for_condition(). Override per env (e.g. ManiSkill's 16 conditions)."""
        raise NotImplementedError

    @classmethod
    def make_for_condition(cls, cond: dict):
        """Build + make() a scene instance for one eval_conditions() entry. Override per env."""
        raise NotImplementedError

    def current_object_id(self) -> int:
        """Id of the manipulated object this episode (for per-object failure bucketing). Default 0."""
        return 0

    def failure_features(self) -> dict:
        """Env-GT geometry for failure classification (object/target pose, quat, bbox). Default {}."""
        return {}

    def classify_failure(self, init_feats: dict, obs=None) -> tuple:
        """Classify the CURRENT failure state vs init_feats -> (label, dbg) using env GT (+ obs seg mask if
        the adapter uses it, e.g. mask-adjacency for Adjacent). Default Position."""
        return "Position", {}

    def dump_state(self) -> dict:
        """Replayable payload saved per failure (e.g. sim get_state_dict). Default {}."""
        return {}

    def retarget_chunk(self, chunk, q_mem, q_cur):
        """Rotate a memory chunk's translation deltas from the memory's gripper orientation ``q_mem`` to the current
        one ``q_cur`` (default: unchanged; see ManiSkillScene.retarget_chunk)."""
        return chunk


class PolicyAdapter(ABC):
    """Model plugin, one subclass per VLA. The batched evaluation also calls ``predict_chunk_batch(policy_input,
    guides=None)`` and, for the grasp stage, ``encode_crops(crops)``."""

    name: str = "policy"
    chunk_len: int = 1

    @abstractmethod
    def load(self):
        """Load weights; return self."""

    @abstractmethod
    def predict_chunk(self, policy_input: dict) -> np.ndarray:
        """Return an env-ready action chunk [H, action_dim] (normalization + gripper convention applied)."""

    @abstractmethod
    def is_close_cmd(self, action) -> bool:
        """Whether one env-ready action commands the gripper to CLOSE (model gripper convention)."""

    def on_reset(self, task_description=None):
        """Called after every scene reset / restore; an adapter with per-episode state re-arms it here."""
        pass
