"""SceneAdapter for the SIMPLER WidowX bridge tasks on the original simpler_env (ManiSkill2 / SAPIEN 2) stack,
with the published visual-matching scenes, configs and horizons. Single env; the *_batch API delegates to it.
Actions are base-frame [dpos(3), rot axis-angle(3), gripper(1, +1 open)], the convention of ManiSkillScene with
axis-angle instead of Euler rotation deltas.
"""
from __future__ import annotations

import numpy as np

import raag.envs.widowx as WX
from raag.core.embodiment import WIDOWX, set_profile
from raag.core.geometry import quat2mat
from raag.core.interfaces import SceneAdapter


class SimplerEnvScene(SceneAdapter):
    name = "simpler_env_bridge"
    cameras = ("3rd_view_camera",)
    has_target = True
    action_dim = 7
    robot = WIDOWX

    # (simpler_env task, gym env id, label, configs, official max steps, robot init xy, table_z); table_z is the
    # calibrated table plane per task (the height where mask centroids back-project onto the objects).
    TASKS = (
        ("widowx_carrot_on_plate", "PutCarrotOnPlateInScene-v0", "carrot_plate",
         24, 60, (0.147, 0.028), 0.885),
        ("widowx_spoon_on_towel", "PutSpoonOnTableClothInScene-v0", "spoon_cloth",
         24, 60, (0.147, 0.028), 0.880),
        ("widowx_stack_cube", "StackGreenCubeOnYellowCubeBakedTexInScene-v0", "stack_cube",
         24, 60, (0.147, 0.028), 0.885),
        ("widowx_put_eggplant_in_basket", "PutEggplantInBasketScene-v0", "eggplant_basket",
         24, 120, (0.127, 0.06), 0.940),
    )

    # TimeLimit truncation ends the episode; drivers never step a terminated env.
    hard_horizon = True

    def __init__(self, env_id=None, num_envs=1, table_z=None, orient_n_px_span=8.0, crop_box=300,
                 servo_max_step=0.025, servo_max_rot=0.12, off_table_margin=None,
                 failure_appearance_quat_tau=None, failure_adjacent_gap_tau=None):
        """``off_table_margin`` and ``failure_*`` come with the config's annotation block; they only matter for
        ManiSkill's failure collection."""
        if int(num_envs) != 1:
            raise ValueError(f"SimplerEnvScene runs one env (SAPIEN 2 has no batching); got num_envs={num_envs}")
        key = env_id or self.TASKS[0][0]   # the simpler_env task name or the gym env id
        task = next((t for t in self.TASKS if key in (t[0], t[1])), None)
        if task is None:
            raise ValueError(f"unknown SimplerEnv bridge task '{key}'; known: "
                             f"{[t[0] for t in self.TASKS]} / {[t[1] for t in self.TASKS]}")
        self.task_name, self.env_id, self.task_label, self.n_configs, self.max_steps, \
            self.robot_init_xy, task_table_z = task[0], task[1], task[2], task[3], task[4], task[5], task[6]
        self.num_envs = 1
        self.table_z = float(table_z) if table_z is not None else float(task_table_z)
        self.orient_n_px_span = float(orient_n_px_span)   # mask_table_orientation axis-endpoint pixel span
        self.crop_box = int(crop_box)                     # object+gripper crop edge (px), as in the bank
        self.servo_max_step = float(servo_max_step)       # servo_action per-step translation cap (m)
        self.servo_max_rot = float(servo_max_rot)         # servo_action per-step rotation cap (rad)
        self.env = None
        self.base = None
        self._cam = None
        self._K = None
        self._E = None
        self._obj_id = None
        self._tgt_id = None
        self._grip_ids = None
        self._image_hw = None
        self._src_name = None
        self._tgt_name = None
        self._term = False
        self._succ = False
        self._backend = None

    def make(self):
        # the SAPIEN 2 stack lives in its own venv: imported here only
        import simpler_env
        set_profile(self.robot)
        self.env = simpler_env.make(self.task_name)   # prepackaged visual-matching scene, overlay, camera, controller
        self.base = self.env.unwrapped
        w = self.env
        while w is not None and w is not self.base:   # the horizon on the env's own TimeLimit too
            if hasattr(w, "_max_episode_steps"):
                w._max_episode_steps = int(self.max_steps)
            w = getattr(w, "env", None)
        self._backend = {"stack": "simpler_env-ms2", "sim_backend": "sapien2-cpu",
                         "env_id": self.env_id, "task": self.task_name,
                         "control_mode": str(getattr(self.base.agent, "control_mode", None)),
                         "robot_uid": str(getattr(self.base, "robot_uid", None))}
        return self

    def episode_grid(self, split, n_pos):
        """One cell per episode config; the n_pos tries of a cell replay its (deterministic) layout."""
        return [((cfg,), [cfg] * max(1, int(n_pos))) for cfg in range(self.n_configs)]

    def cell_dirname(self, cell_key):
        return f"{self.task_label}_cfg{int(cell_key[0]):03d}"   # task-prefixed: the four tasks share one bank

    def own_memory_cell(self, episode_id, seed):
        """The bank is collected on the evaluated configs: an episode's own config cell (as reset() maps it)."""
        cfg = int(seed) % int(self.n_configs) if episode_id is None else int(episode_id)
        return self.cell_dirname((cfg,))

    def _cache_episode(self, obs):
        """Per-episode caches: camera and its K/E, actor-level segmentation ids, gripper link ids."""
        b = self.base
        self._cam = "3rd_view_camera" if "3rd_view_camera" in obs["image"] else next(iter(obs["image"]))
        self._image_hw = tuple(int(x) for x in self._rgb(obs).shape[:2])
        self._src_name = str(b.episode_source_obj.name)
        self._tgt_name = str(b.episode_target_obj.name)
        self._obj_id = int(b.episode_source_obj.id)
        self._tgt_id = int(b.episode_target_obj.id)
        self._grip_ids = np.array([int(lk.id) for lk in b.agent.robot.get_links()
                                   if any(k in str(lk.name) for k in ("gripper", "finger"))], int)
        p = obs["camera_param"][self._cam]
        self._K = np.asarray(p["intrinsic_cv"], np.float64).reshape(3, 3)
        self._E = np.asarray(p["extrinsic_cv"], np.float64)[:3, :4]

    def reset(self, episode_id, seed, split):
        np.random.seed(int(seed))   # the policy-sampling stream
        if episode_id is None:   # seed % n_configs: the official enumeration of the config grid
            episode_id = int(seed) % int(self.n_configs)
        options = {"obj_init_options": {"episode_id": int(episode_id)}, "robot_init_options": {
            "init_xy": np.asarray(self.robot_init_xy, np.float64), "init_rot_quat": [0, 0, 0, 1]}}
        obs, _info = self.env.reset(seed=int(seed), options=options)
        self._term = False
        self._succ = False
        self._cache_episode(obs)
        return obs

    def reset_batch(self, episode_ids, ep_seeds, split):
        eid = None if episode_ids is None else int(np.asarray(episode_ids).reshape(-1)[0])
        return self.reset(eid, int(ep_seeds[0]), split)

    def step(self, action):
        a = np.asarray(action, np.float32).reshape(-1)
        obs, _r, term, trunc, info = self.env.step(a)
        self._term = bool(term) or bool(trunc)   # term = success, trunc = TimeLimit
        self._succ = bool(info.get("success", False))
        return obs

    def step_batch(self, actions):
        return self.step(np.asarray(actions, np.float32).reshape(1, -1)[0])

    def terminated(self):
        return self._term

    def terminated_vec(self):
        return np.array([self._term], bool)

    def success(self, i=0):
        """The task's official criterion from the last step's info (evaluate() is not re-run: it advances the
        env's grasp counters)."""
        return bool(self._succ)

    def success_vec(self):
        return np.array([self._succ], bool)

    def _rgb(self, obs, i=0):
        return np.asarray(obs["image"][self._cam or next(iter(obs["image"]))]["rgb"])[..., :3]

    def rgb_frame(self, obs, i=0):
        return self._rgb(obs, i)

    def _seg_rgb(self, obs, i=0):
        seg = np.asarray(obs["image"][self._cam]["Segmentation"])
        return seg[..., 1].astype(np.int64), self._rgb(obs, i)   # [..., 1]: actor-level ids

    def frame_obs(self, obs, box=None, i=0):
        """(mask, crop) for the crop encoder (``raag.envs.widowx.mask_and_crop``)."""
        seg2d, rgb = self._seg_rgb(obs, i)
        return WX.mask_and_crop(rgb, seg2d == self._obj_id, seg2d == self._tgt_id, np.isin(seg2d, self._grip_ids),
                                self._K, self._E, np.asarray(self.base.tcp.pose.p, np.float64),
                                self.crop_box if box is None else int(box))

    def annotate(self, obs, i=0):
        """RelationalObs from the simulator's segmentation (the eggplant task's target plane is invisible:
        tgt_vis 0)."""
        seg2d, rgb = self._seg_rgb(obs, i)
        return WX.relational_obs(
            rgb, seg2d == self._obj_id, seg2d == self._tgt_id, np.isin(seg2d, self._grip_ids), self._K, self._E,
            np.asarray(self.base.tcp.pose.p, np.float64), np.asarray(self.base.tcp.pose.q, np.float32),
            float(np.asarray(self.base.agent.robot.get_qpos(), np.float64)[-2:].sum()), self.table_z,
            self.orient_n_px_span, np.asarray(self.base.episode_source_obj.pose.p, np.float32),
            np.asarray(self.base.episode_target_obj.pose.p, np.float32))

    def policy_input(self, obs):
        """{'image', 'task_descriptions', 'eef_pos'} for raag.policies.simpler; eef_pos is obs['agent']['eef_pos']
        (base frame) where the SimplerEnv build provides it, else None."""
        agent = obs.get("agent", {})
        return {"image": self._rgb(obs), "task_descriptions": [self.instruction()],
                "eef_pos": agent.get("eef_pos") if hasattr(agent, "get") else None}

    def policy_input_gather(self, obs, rows):
        """Every row is the single env. The BatchDriver re-slices only by OFT tensor keys above its
        vla_batch_cap (8), so localize k_samples must stay <= 8 here."""
        pin = self.policy_input(obs)
        return {"image": pin["image"], "task_descriptions": pin["task_descriptions"] * len(rows),
                "eef_pos": pin["eef_pos"]}

    def instruction(self, i=0):
        return str(self.base.get_language_instruction())

    def metadata(self, i=0):
        m = dict(self._backend or {})
        m["camera_K"] = self._K.tolist() if self._K is not None else None
        m["camera_E"] = self._E.tolist() if self._E is not None else None
        m["image_hw"] = self._image_hw
        m["table_z"] = self.table_z
        m["source_obj"] = self._src_name
        m["target_obj"] = self._tgt_name
        m["obj_seg_id"] = self._obj_id
        m["tgt_seg_id"] = self._tgt_id
        m["n_configs"] = self.n_configs
        m["max_steps"] = self.max_steps
        return m

    @staticmethod
    def eval_conditions():
        """The four official tasks; column = the task, so a run's table is per task plus their mean."""
        return [{"label": t[2], "column": t[2], "env_id": t[1], "split": "all"} for t in SimplerEnvScene.TASKS]

    def _base_q(self):
        """Robot base (articulation root) orientation, wxyz."""
        return np.asarray(self.base.agent.robot.pose.q, np.float64)

    def _tcp_pq(self):
        p = np.asarray(self.base.tcp.pose.p, np.float64)
        q = np.asarray(self.base.tcp.pose.q, np.float64)
        return p, q

    # The arm controller integrates commanded deltas into its target exactly; the measured pose follows the
    # target with first-order lag (fraction TRACK_BETA_* per control step).
    TRACK_BETA_POS = 0.60
    TRACK_BETA_ROT = 0.55

    def _arm_target_world(self):
        """The arm controller's accumulated target pose in the world frame (else the measured TCP)."""
        try:
            tp = self.base.agent.controller.controllers["arm"]._target_pose   # ee pose at the base
            tw = self.base.agent.robot.pose * tp
            p, q = np.asarray(tw.p, np.float64), np.asarray(tw.q, np.float64)
            if np.all(np.isfinite(p)) and np.all(np.isfinite(q)):
                return p, q
        except Exception:
            pass
        return self._tcp_pq()

    def predict_chunk_pose(self, chunk, i=0):
        """Measured world eef (pos[3], quat[4] wxyz) after the chunk. Per step: target R_T <- R_b·R(drot)·R_b^T·R_T,
        p_T <- R_delta_w·(p_T - p_m) + p_m + R_b·dp; measured p_m <- p_m + beta_pos·(p_T - p_m),
        R_m <- slerp(R_m -> R_T, beta_rot)."""
        from scipy.spatial.transform import Rotation, Slerp
        p_m, q_m = self._tcp_pq()
        ch = np.asarray(chunk, np.float64).reshape(-1, 7)
        if not (np.all(np.isfinite(q_m)) and np.all(np.isfinite(ch[:, :6]))):   # diverged env
            return (p_m + quat2mat(self._base_q()) @ ch[:, :3].sum(0)).astype(np.float32), \
                np.asarray(q_m, np.float32)
        Rb = quat2mat(self._base_q())
        p_T, q_T = self._arm_target_world()
        R_T, R_m = quat2mat(q_T), quat2mat(q_m)
        for step in ch:
            Rd_w = Rb @ Rotation.from_rotvec(step[3:6]).as_matrix() @ Rb.T
            p_T = Rd_w @ (p_T - p_m) + p_m + Rb @ step[:3]
            R_T = Rd_w @ R_T
            p_m = p_m + self.TRACK_BETA_POS * (p_T - p_m)
            try:
                rots = Rotation.from_matrix(np.stack([R_m, R_T]))
                R_m = Slerp([0.0, 1.0], rots)(self.TRACK_BETA_ROT).as_matrix()
            except (ValueError, np.linalg.LinAlgError):
                pass   # near-singular -> keep R_m
        try:
            qx = Rotation.from_matrix(R_m).as_quat()                                   # xyzw
        except (ValueError, np.linalg.LinAlgError):
            return p_m.astype(np.float32), np.asarray(q_m, np.float32)
        return p_m.astype(np.float32), np.array([qx[3], qx[0], qx[1], qx[2]], np.float32)

    def retarget_chunk(self, chunk, q_mem, q_cur, i=0):
        return WX.retarget_chunk(chunk, quat2mat(self._base_q()), q_mem, q_cur)

    def servo_action(self, eef_star_world, q_star=None, max_step=None, max_rot=None, i=0):
        """``raag.envs.widowx.servo_action`` with axis-angle rotation deltas."""
        eef_w, qc = self._tcp_pq()
        return WX.servo_action(quat2mat(self._base_q()), eef_w, qc, eef_star_world, q_star,
                               self.servo_max_step if max_step is None else float(max_step),
                               self.servo_max_rot if max_rot is None else float(max_rot),
                               self.robot.flip_quat_np(), rotvec=True)
