"""SceneAdapter for ManiSkill3 PutOnPlateInScene25 (the RL4VLA fork): one fixed third-person camera; the object
(carrot) and target (plate) masks from the simulator's segmentation, or from SAM 3 tracking
(RAAG_PERCEPTION=sam3track); the gripper from proprioception projected through the calibration.
"""
from __future__ import annotations

import os
import sys

import numpy as np

os.environ.setdefault("VK_ICD_FILENAMES", "/usr/share/vulkan/icd.d/lvp_icd.json")
os.environ.setdefault("VK_DRIVER_FILES", "/usr/share/vulkan/icd.d/lvp_icd.json")

# the RL4VLA ManiSkill fork registers PutOnPlateInScene25*: on sys.path before mani_skill is imported
from raag import paths  # noqa: E402

_RL4VLA_MS = paths.path("RL4VLA_MS")
if os.path.isdir(_RL4VLA_MS) and _RL4VLA_MS not in sys.path:
    sys.path.insert(0, _RL4VLA_MS)

import raag.core.image as IU  # noqa: E402
import raag.envs.maniskill.grid as L  # noqa: E402
import raag.envs.widowx as WX  # noqa: E402
from raag.core.embodiment import WIDOWX, set_profile  # noqa: E402
from raag.core.geometry import quat2mat, quat_angle  # noqa: E402
from raag.core.interfaces import SceneAdapter  # noqa: E402


def default_sim_backend() -> str:
    """RAAG_SIM_BACKEND, else CPU PhysX."""
    return os.environ.get("RAAG_SIM_BACKEND", "physx_cpu")


def default_render_backend() -> str:
    """RAAG_RENDER_BACKEND, else the CPU renderer."""
    return os.environ.get("RAAG_RENDER_BACKEND", "cpu")


def env_metadata(base, sim_backend: str, render_backend: str, env_id: str) -> dict[str, str]:
    """The env id, the backends as the env resolved them, and its controller."""
    control_mode = getattr(getattr(base, "agent", None), "control_mode", None)
    backend = getattr(base, "backend", None)
    sim_backend = getattr(backend, "sim_backend", sim_backend)
    render_backend = getattr(backend, "render_backend", render_backend)
    return {
        "env_id": str(env_id),
        "sim_backend": str(sim_backend),
        "render_backend": str(render_backend),
        "control_mode": str(control_mode),
    }


_CALIB_RNG = None
_ANCHOR = None
_ANCHOR_EDGE_MIN_PX = 80   # gripper-mask centroids closer than this to the image border are not used


def _self_calib_pose_on():
    """RAAG_SELF_CALIB=pnp: RAAG's camera pose is re-estimated online from the gripper (``_self_calib_pose``)."""
    return os.environ.get("RAAG_SELF_CALIB") == "pnp"


def _sam3track_on():
    """RAAG_PERCEPTION=sam3track: object/receptacle masks from the SAM 3 tracker; the gripper mask is rendered from
    the robot model."""
    return os.environ.get("RAAG_PERCEPTION", "gt").lower() == "sam3track"


def _sam3_phrase(instance_name):
    """The instruction's noun for an instance: "007_ketchup bottle_1" -> "ketchup bottle"."""
    import re
    name = re.sub(r"^\d+_", "", str(instance_name))
    name = re.sub(r"_(\d+|simpler)$", "", name)
    return name.lower().replace("zuchinni", "zucchini")


def _fit_camera_pose(K, E_believed, X, uv, prior=1.0):
    """The camera pose that maps the gripper anchor's 3D points X to the observed centroids uv, started at and
    weakly pulled toward the believed pose (1 px ~ 1 deg ~ 1 cm)."""
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation

    R0, t0 = E_believed[:, :3], E_believed[:, 3]

    def unpack(x):
        return np.hstack([Rotation.from_rotvec(x[:3]).as_matrix() @ R0, (t0 + x[3:])[:, None]])

    def res(x):
        E = unpack(x)
        Pc = X @ E[:, :3].T + E[:, 3]
        p = Pc @ K.T
        r = (p[:, :2] / p[:, 2:3] - uv).reshape(-1)
        return np.concatenate([r, prior * np.concatenate([x[:3] / np.deg2rad(1.0), x[3:] / 0.01])])

    return unpack(least_squares(res, np.zeros(6), loss="soft_l1", f_scale=3.0).x)


def _gripper_anchor():
    """The gripper's visual anchor in the TCP frame (m), fitted by ``python -m raag.envs.maniskill.gripper_anchor``."""
    global _ANCHOR
    if _ANCHOR is None:
        import json

        p = os.path.join(L.memory_root(), "gripper_anchor.json")
        with open(p) as fh:
            _ANCHOR = np.asarray(json.load(fh)["anchor_tcp"], np.float64)
        print(f"[selfcalib] gripper anchor {np.round(_ANCHOR, 4).tolist()} m (TCP frame) from {p}", flush=True)
    return _ANCHOR


def _perturb_extrinsics(E_v, spec):
    """World->camera extrinsics [N,3,4] with the camera pose off by ``spec`` = "deg,cm": rotated by exactly deg
    about a random axis and shifted by exactly cm in a random direction (camera frame), a fresh draw per episode
    from a generator seeded 0. Only RAAG's calibration is wrong; the rendered camera does not move."""
    global _CALIB_RNG
    deg, cm = (float(x) for x in str(spec).split(","))
    if _CALIB_RNG is None:
        _CALIB_RNG = np.random.default_rng(0)
        print(f"[calib] RAAG sees a camera pose off by {deg} deg + {cm} cm (random direction per episode, "
              f"seed 0); rendering is unchanged", flush=True)
    out = np.array(E_v, np.float64, copy=True)
    for i in range(len(out)):
        R, t = out[i][:, :3], out[i][:, 3]
        axis = _CALIB_RNG.normal(size=3)
        axis /= np.linalg.norm(axis) + 1e-12
        ang = np.deg2rad(deg)
        Kx = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
        dR = np.eye(3) + np.sin(ang) * Kx + (1 - np.cos(ang)) * (Kx @ Kx)   # Rodrigues
        d = _CALIB_RNG.normal(size=3)
        dt = d / (np.linalg.norm(d) + 1e-12) * cm / 100.0
        # camera->world pose (Rc, C); perturb it in the camera frame, then invert back to world->camera
        Rc, C = R.T, -R.T @ t
        Rc2, C2 = Rc @ dR, C + Rc @ dt
        out[i][:, :3] = Rc2.T
        out[i][:, 3] = -Rc2.T @ C2
    return out


# Success requires the object resting on the target (contact), the official criterion.
SUCCESS_REQUIRE_CONTACT = True


class ManiSkillScene(SceneAdapter):
    name = "maniskill_put_on_plate_25"
    cameras = ("3rd_view_camera",)
    has_target = True
    action_dim = 7
    robot = WIDOWX

    def __init__(self, env_id=None, sim_backend=None, render_backend=None, control_mode=None, table_z=0.86,
                 num_envs=1, orient_n_px_span=8.0, crop_box=300, servo_max_step=0.025, servo_max_rot=0.12,
                 off_table_margin=0.05, failure_appearance_quat_tau=1.05, failure_adjacent_gap_tau=0.01):
        self.env_id = env_id or L.ENV_ID   # Main-v3 or an OOD variant
        self.sim_backend = sim_backend or default_sim_backend()
        self.render_backend = render_backend or default_render_backend()
        self.control_mode = control_mode   # None: the task's own controller
        self.table_z = table_z             # table-surface height (m)
        self.num_envs = int(num_envs)
        self.orient_n_px_span = float(orient_n_px_span)   # mask_table_orientation axis-endpoint pixel span
        self.crop_box = int(crop_box)                     # object+gripper crop edge (px), as in the bank
        self.servo_max_step = float(servo_max_step)       # servo_action per-step translation cap (m)
        self.servo_max_rot = float(servo_max_rot)         # servo_action per-step rotation cap (rad)
        self.off_table_margin = float(off_table_margin)   # drop below table_z that marks an object off the table
        self.failure_appearance_quat_tau = float(failure_appearance_quat_tau)   # Appearance: flip angle (rad)
        self.failure_adjacent_gap_tau = float(failure_adjacent_gap_tau)         # Adjacent: boundary gap (m)
        self.env = None
        self.base = None
        self._cam = self.cameras[0]
        self._backend = None
        self._term = False
        self._term_v = None
        self._succ_cache = None   # per-env success, cached until the next step/reset/restore
        self._obj_id_v = None
        self._tgt_id_v = None
        self._grip_ids_v = None
        self._K_v = None
        self._E_v = None
        self._image_hw = None
        self._src_names = None
        self._tgt_names = None
        self._grip_meshes = None
        self._trk_new_v = None     # sam3track, per env: the next frame opens a new tracking episode
        self._trk_cache_v = None   # sam3track, per env: (frame hash, object, receptacle and gripper masks)

    def make(self):
        import gymnasium as gym
        self._grip_meshes = None
        import mani_skill.envs  # noqa: F401
        # the fork on sys.path registers the task ids; rlinf's copy (a different implementation) only if not
        if self.env_id not in gym.registry:
            try:
                import rlinf.envs.maniskill  # noqa: F401  (side effect: register_env)
            except ImportError:
                pass
        set_profile(self.robot)
        self.env = gym.make(
            self.env_id, num_envs=self.num_envs, obs_mode="rgb+segmentation", sim_backend=self.sim_backend,
            render_backend=self.render_backend, render_mode="rgb_array", control_mode=self.control_mode,
            sim_config={"sim_freq": 500, "control_freq": 5}, sensor_configs={"shader_pack": "default"},
        )
        self.base = self.env.unwrapped
        self._backend = env_metadata(self.base, self.sim_backend, self.render_backend, self.env_id)
        return self

    @staticmethod
    def _pick(arr, i):
        """Row i of a per-env array; a length-1 array is shared by all envs."""
        return arr[i] if len(arr) > 1 else arr[0]

    def episode_grid(self, split, n_pos):
        return L.random_cell_eids(split, n_pos, seed=0)

    def cell_dirname(self, cell_key):
        return f"c{cell_key[0]:02d}_s{cell_key[1]:02d}"

    def _cache_episode(self, obs):
        """Per-env caches of the episode: segmentation ids, gripper link ids, camera K/E, calibration state."""
        b, N = self.base, self.num_envs
        sd = obs["sensor_data"]
        self._image_hw = tuple(int(x) for x in IU.to_np(sd[self._cam]["rgb"]).shape[-3:-1])
        cids = IU.to_np(b.select_carrot_ids).reshape(-1).astype(int)
        pids = IU.to_np(b.select_plate_ids).reshape(-1).astype(int)
        self._src_names = [b.carrot_names[self._pick(cids, i)] for i in range(N)]
        self._tgt_names = [b.plate_names[self._pick(pids, i)] for i in range(N)]
        self._obj_id_v = np.array([int(self._pick(IU.to_np(b.objs_carrot[n].per_scene_id).reshape(-1), i))
                                   for i, n in enumerate(self._src_names)], int)
        self._tgt_id_v = np.array([int(self._pick(IU.to_np(b.objs_plate[n].per_scene_id).reshape(-1), i))
                                   for i, n in enumerate(self._tgt_names)], int)
        links = [IU.to_np(lk.per_scene_id).reshape(-1) for lk in b.agent.robot.links
                 if any(k in str(lk.name) for k in ("gripper", "finger"))]   # WidowX gripper links, each [N] or [1]
        self._grip_ids_v = np.stack([np.array([int(self._pick(lv, i)) for i in range(N)], int)
                                     for lv in links], axis=1) if links else np.zeros((N, 0), int)
        sensors = getattr(b, "_sensors", None) or getattr(getattr(b, "scene", None), "sensors", None)
        p = sensors[self._cam].get_params()
        K = IU.to_np(p["intrinsic_cv"]).reshape(-1, 3, 3).astype(np.float64)
        E = IU.to_np(p["extrinsic_cv"]).reshape(-1, 3, 4).astype(np.float64)
        self._K_v = K if len(K) == N else np.repeat(K[:1], N, 0)
        self._E_v = E if len(E) == N else np.repeat(E[:1], N, 0)
        if os.environ.get("RAAG_CALIB_NOISE"):   # RAAG's geometry sees a wrong camera pose; images are untouched
            self._E_v = _perturb_extrinsics(self._E_v, os.environ["RAAG_CALIB_NOISE"])
        self._calib_pairs_v = [[] for _ in range(N)]   # RAAG_SELF_CALIB=pnp, per env, fresh each episode
        self._E_fit_v = [None] * N
        if _sam3track_on():   # every env starts a new tracking episode
            self._trk_new_v = [True] * N
            self._trk_cache_v = [None] * N

    @staticmethod
    def _seed_sampling(seed):
        """Seed the global numpy / torch RNGs (the policy's sampling stream)."""
        import torch
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def _after_reset(self, obs):
        self._term = False
        self._term_v = np.zeros(self.num_envs, bool)
        self._succ_cache = None
        self._cache_episode(obs)
        return obs

    def reset(self, episode_id, seed, split):
        import torch
        self._seed_sampling(seed)
        options = {"obj_set": split}
        if episode_id is not None:   # None: the env draws from its own grid
            options["episode_id"] = torch.tensor([episode_id], device=self.base.device)
        obs, _ = self.env.reset(seed=seed, options=options)
        return self._after_reset(obs)

    def reset_batch(self, episode_ids, ep_seeds, split):
        """Per-env episode ids (None: the env draws) and seeds; the global sampling RNG is seeded from
        ep_seeds[0]."""
        import torch
        self._seed_sampling(int(ep_seeds[0]))
        options = {"obj_set": split}
        if episode_ids is not None:
            options["episode_id"] = torch.as_tensor(np.asarray(episode_ids, np.int64), device=self.base.device)
        obs, _ = self.env.reset(seed=[int(s) for s in ep_seeds], options=options)
        return self._after_reset(obs)

    def step(self, action):
        import torch
        a = np.asarray(action, np.float32).reshape(1, -1)
        obs, _, term, trunc, _ = self.env.step(torch.from_numpy(a).to(self.base.device))
        self._term = bool(torch.as_tensor(term).reshape(-1)[0]) or bool(torch.as_tensor(trunc).reshape(-1)[0])
        self._succ_cache = None
        return obs

    def step_batch(self, actions):
        """actions [num_envs, 7] -> obs; per-env terminated|truncated in terminated_vec()."""
        import torch
        a = np.asarray(actions, np.float32).reshape(self.num_envs, -1)
        obs, _, term, trunc, _ = self.env.step(torch.from_numpy(a).to(self.base.device))
        t = IU.to_np(torch.as_tensor(term)).reshape(-1).astype(bool)
        tr = IU.to_np(torch.as_tensor(trunc)).reshape(-1).astype(bool)
        self._term_v = t | tr
        self._term = bool(self._term_v[0])
        self._succ_cache = None
        return obs

    def terminated(self):
        return self._term

    def terminated_vec(self):
        return self._term_v if self._term_v is not None else np.zeros(self.num_envs, bool)

    def _success_array(self):
        """Per-env success (contact required), cached until the next step/reset/restore."""
        if self._succ_cache is None:
            ev = self.base.evaluate(success_require_src_completely_on_target=SUCCESS_REQUIRE_CONTACT)
            s = ev.get("success") if isinstance(ev, dict) else None
            self._succ_cache = (IU.to_np(s).reshape(-1).astype(bool) if s is not None
                                else np.zeros(self.num_envs, bool))
        return self._succ_cache

    def success(self, i=0):
        return bool(self._success_array()[i])

    def success_vec(self):
        return self._success_array()

    def rgb_frame(self, obs, i=0):
        r = IU.to_np(obs["sensor_data"][self._cam]["rgb"])
        return r.reshape((-1,) + r.shape[-3:])[i].astype(np.uint8)

    def frame_obs(self, obs, box=None, i=0):
        """(mask, crop) for the crop encoder (``raag.envs.widowx.mask_and_crop``); under sam3track an unseen role
        is an empty mask."""
        seg2d, rgb = self._seg_rgb(obs, i)
        if _sam3track_on():
            om, tm = self._trk_masks(obs, i)
            obj_m = om if om is not None else np.zeros(seg2d.shape, bool)
            tgt_m = tm if tm is not None else np.zeros(seg2d.shape, bool)
            grip_m = self._trk_grip(obs, i)
        else:
            obj_m, tgt_m = seg2d == self._obj_id_v[i], seg2d == self._tgt_id_v[i]
            grip_m = np.isin(seg2d, self._grip_ids_v[i])
        tcp = IU.to_np(self.base.agent.tcp.pose.p).reshape(-1, 3)[i].astype(np.float64)
        return WX.mask_and_crop(rgb, obj_m, tgt_m, grip_m, self._K_v[i], self._E_v[i], tcp,
                                self.crop_box if box is None else int(box))

    def _seg_rgb(self, obs, i=0):
        sd = obs["sensor_data"][self._cam]
        seg = IU.to_np(sd["segmentation"])
        seg2d = seg.reshape((-1,) + seg.shape[-3:])[i, :, :, 0] if seg.ndim >= 3 else seg
        rgb = IU.to_np(sd["rgb"])
        rgb = rgb.reshape((-1,) + rgb.shape[-3:])[i].astype(np.uint8)
        return seg2d, rgb

    def _trk_masks(self, obs, i=0):
        """sam3track: (object mask, receptacle mask) of env i on this frame (None = not seen). Each frame goes to
        the tracker once (annotate and frame_obs share it); a tracker error raises."""
        import base64
        import hashlib
        import json
        import urllib.error
        import urllib.request
        r = IU.to_np(obs["sensor_data"][self._cam]["rgb"])
        rgb = np.ascontiguousarray(r.reshape((-1,) + r.shape[-3:])[i].astype(np.uint8))
        key = hashlib.blake2b(rgb.tobytes(), digest_size=16).digest()
        cache = self._trk_cache_v[i]
        if cache is not None and cache[0] == key:
            return cache[1], cache[2]
        H, W = rgb.shape[:2]
        url = os.environ.get("RAAG_SAM3_TRACK_URL", "http://127.0.0.1:18711").rstrip("/")
        req = {"slot": f"{os.getpid()}_{i}", "reset": bool(self._trk_new_v[i]), "hw": [H, W],
               "rgb": base64.b64encode(rgb.tobytes()).decode("ascii"),
               "roles": {"obj": _sam3_phrase(self._src_names[i]), "tgt": _sam3_phrase(self._tgt_names[i])}}
        http = urllib.request.Request(url + "/track", data=json.dumps(req).encode(),
                                      headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(http, timeout=300.0) as f:
                out = json.loads(f.read())
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"SAM 3 tracking failed: {e.read().decode(errors='replace')[:500]}") from e
        masks = []
        for role in ("obj", "tgt"):
            m = out[role]["mask"]
            masks.append(None if m is None else np.unpackbits(np.frombuffer(base64.b64decode(m), np.uint8))
                         [:H * W].reshape(H, W).astype(bool))
        self._trk_new_v[i] = False
        self._trk_cache_v[i] = (key, masks[0], masks[1], self._grip_render(i, H, W))
        return masks[0], masks[1]

    def _trk_grip(self, obs, i=0):
        """sam3track: the gripper mask of this frame (``_grip_render``), cached with the tracked masks."""
        self._trk_masks(obs, i)
        return self._trk_cache_v[i][3]

    def _grip_mesh_cache(self):
        """The gripper links' visual meshes in their link frames: [(link, vertices [n, 3], triangles [m, 3])]."""
        if self._grip_meshes is None:
            import sapien
            out = []
            for lk in self.base.agent.robot.links:
                if not any(k in str(lk.name) for k in ("gripper", "finger")):
                    continue
                rb = lk._objs[0].entity.find_component_by_type(sapien.render.RenderBodyComponent)
                for sh in (rb.render_shapes if rb is not None else []):
                    parts = getattr(sh, "parts", None)
                    if not parts:
                        continue
                    V, F, n = [], [], 0
                    for p in parts:
                        v = np.asarray(p.get_vertices(), np.float64)
                        V.append(v)
                        F.append(np.asarray(p.get_triangles(), np.int64).reshape(-1, 3) + n)
                        n += len(v)
                    V = np.concatenate(V) * np.asarray(sh.scale, np.float64).reshape(1, 3)
                    T = np.asarray(sh.local_pose.to_transformation_matrix(), np.float64)
                    out.append((lk, V @ T[:3, :3].T + T[:3, 3], np.concatenate(F)))
            self._grip_meshes = out
        return self._grip_meshes

    def _grip_render(self, i, H, W):
        """The gripper's silhouette: its link meshes at their forward-kinematics poses, projected through RAAG's
        camera (no segmentation read)."""
        import cv2
        from scipy.spatial.transform import Rotation
        K, E = self._K_v[i], self._E_v[i]
        canvas = np.zeros((H, W), np.uint8)
        for lk, V, F in self._grip_mesh_cache():
            p = self._pick(IU.to_np(lk.pose.p).reshape(-1, 3), i).astype(np.float64)
            q = self._pick(IU.to_np(lk.pose.q).reshape(-1, 4), i).astype(np.float64)
            R = Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
            Xc = (V @ R.T + p) @ E[:, :3].T + E[:, 3]
            front = Xc[:, 2] > 1e-4
            z = np.where(front, Xc[:, 2], 1.0)
            uv = np.stack([K[0, 0] * Xc[:, 0] / z + K[0, 1] * Xc[:, 1] / z + K[0, 2],
                           K[1, 1] * Xc[:, 1] / z + K[1, 2]], 1)
            for t in np.round(uv[F[np.all(front[F], axis=1)]] * 16).astype(np.int32):
                cv2.fillConvexPoly(canvas, t, 1, lineType=cv2.LINE_8, shift=4)
        return canvas.astype(bool)

    def _self_calib_pose(self, grip_mask, tcp, quat, i):
        """RAAG_SELF_CALIB=pnp: every frame with the gripper clearly visible adds a correspondence (its anchor
        point from forward kinematics, its mask centroid); from 4 on, the pose fitted to them replaces the
        believed camera pose for all of RAAG's back-projections."""
        pairs = self._calib_pairs_v
        added = False
        if grip_mask is not None and int(grip_mask.sum()) >= 40:
            H, W = grip_mask.shape
            gp = IU.mask_centroid_pixel(grip_mask)
            if gp is not None and min(gp[0], gp[1], W - gp[0], H - gp[1]) >= _ANCHOR_EDGE_MIN_PX:
                P = np.asarray(tcp, np.float64)[:3] + quat2mat(np.asarray(quat, np.float64)) @ _gripper_anchor()
                pairs[i] = (pairs[i] + [(P, (float(gp[0]), float(gp[1])))])[-60:]
                added = True
        if added and len(pairs[i]) >= 4:
            X = np.stack([p for p, _ in pairs[i]])
            uv = np.asarray([q for _, q in pairs[i]], np.float64)
            self._E_fit_v[i] = _fit_camera_pose(self._K_v[i], self._E_v[i], X, uv)
        return self._E_fit_v[i] if self._E_fit_v[i] is not None else self._E_v[i]

    def annotate(self, obs, i=0):
        """RelationalObs of env i (``raag.envs.widowx.relational_obs``) from the simulator's segmentation or the
        SAM 3 tracker, through the given camera pose or (RAAG_SELF_CALIB=pnp) the pose fitted to the gripper."""
        seg2d, rgb = self._seg_rgb(obs, i)
        if _sam3track_on():
            om, tm = self._trk_masks(obs, i)
        else:
            om, tm = seg2d == self._obj_id_v[i], seg2d == self._tgt_id_v[i]
        tcp = IU.to_np(self.base.agent.tcp.pose.p).reshape(-1, 3)[i].astype(np.float64)
        quat = IU.to_np(self.base.agent.tcp.pose.q).reshape(-1, 4)[i].astype(np.float32)
        if _sam3track_on():
            if _self_calib_pose_on():
                raise ValueError("RAAG_SELF_CALIB needs an observed gripper; under RAAG_PERCEPTION=sam3track the "
                                 "gripper mask is rendered through the believed camera, so it cannot correct it")
            grip_mask = self._trk_grip(obs, i)
        else:
            grip_mask = np.isin(seg2d, self._grip_ids_v[i])
        E_i = self._self_calib_pose(grip_mask, tcp, quat, i) if _self_calib_pose_on() else self._E_v[i]
        grip_q = IU.to_np(self.base.agent.robot.get_qpos()).reshape(self.num_envs, -1)[i, -2:].astype(np.float64)
        return WX.relational_obs(rgb, om, tm, grip_mask, self._K_v[i], E_i, tcp, quat, float(grip_q.sum()),
                                 self.table_z, self.orient_n_px_span, self._actor_pq(self._src_names[i], i)[0],
                                 self._actor_pq(self._tgt_names[i], i)[0])

    def policy_input(self, obs):
        """The OFT input as rlinf's ManiskillEnv builds it: the camera's RGB, the joint positions, the
        instructions."""
        import torch
        dev = self.base.device
        instr = self.base.get_language_instruction()
        if isinstance(instr, str):
            instr = [instr]
        return {"main_images": obs["sensor_data"][self._cam]["rgb"].to(torch.uint8).to(dev),
                "states": self.base.agent.robot.get_qpos().to(torch.float32).to(dev),
                "task_descriptions": list(instr), "wrist_images": None, "extra_view_images": None}

    def policy_input_gather(self, obs, rows):
        """The batched policy input with its rows selected / repeated by ``rows`` (env indices), so one forward
        serves every env's requests."""
        import torch
        pin = self.policy_input(obs)
        idx = torch.as_tensor(np.asarray(rows, np.int64), device=pin["main_images"].device)
        instr = pin["task_descriptions"]
        return {"main_images": pin["main_images"][idx], "states": pin["states"][idx],
                "task_descriptions": [instr[r] for r in rows],
                "wrist_images": None, "extra_view_images": None}

    def instruction(self, i=0):
        return self.base.get_language_instruction()[i]

    def metadata(self, i=0):
        m = dict(self._backend or {})
        sc = getattr(getattr(self.base, "sim_config", None), "scene_config", None)
        m["solver_position_iterations"] = getattr(sc, "solver_position_iterations", None)
        m["camera_K"] = self._K_v[i].tolist() if self._K_v is not None else None
        m["camera_E"] = self._E_v[i].tolist() if self._E_v is not None else None
        m["image_hw"] = self._image_hw
        m["table_z"] = self.table_z
        m["source_obj"] = self._src_names[i]
        m["target_obj"] = self._tgt_names[i]
        m["obj_seg_id"] = int(self._obj_id_v[i]) if self._obj_id_v is not None else None
        m["tgt_seg_id"] = int(self._tgt_id_v[i]) if self._tgt_id_v is not None else None
        return m

    @staticmethod
    def eval_conditions():
        """The official conditions: In-Dist (Main-v3, the training objects at new poses) and the OOD variants on
        the held-out objects (Vision 5, Semantic 5, Execution 3)."""
        V = "PutOnPlateInScene25"
        rows = [
            (f"{V}Main-v3", "train", "In-Dist"),
            (f"{V}VisionImage-v1", "test", "Vision"), (f"{V}VisionTexture03-v1", "test", "Vision"),
            (f"{V}VisionTexture05-v1", "test", "Vision"), (f"{V}VisionWhole03-v1", "test", "Vision"),
            (f"{V}VisionWhole05-v1", "test", "Vision"),
            (f"{V}Carrot-v1", "test", "Semantic"), (f"{V}Plate-v1", "test", "Semantic"),
            (f"{V}Instruct-v1", "test", "Semantic"), (f"{V}MultiCarrot-v1", "test", "Semantic"),
            (f"{V}MultiPlate-v1", "test", "Semantic"),
            (f"{V}Position-v1", "test", "Execution"), (f"{V}EEPose-v1", "test", "Execution"),
            (f"{V}PositionChangeTo-v1", "test", "Execution"),
        ]
        return [{"label": e.replace(V, "").replace("-v", "v") + "_" + s, "column": c, "env_id": e, "split": s}
                for e, s, c in rows]

    @classmethod
    def make_for_condition(cls, cond, num_envs=1):
        s = cls(env_id=cond["env_id"], num_envs=num_envs)
        s.make()
        return s

    def current_object_id(self, i=0):
        return int(self._pick(IU.to_np(self.base.select_carrot_ids).reshape(-1), i))

    def current_overlay_id(self, i=0):
        v = getattr(self.base, "select_overlay_ids", None)
        return int(self._pick(IU.to_np(v).reshape(-1), i)) if v is not None else -1

    def grid_dims(self, split):
        """(n_carrots, n_overlays, carrot_offset, overlay_offset) for targeted draws; None off Main-v3 (the
        variants' episode ids have other axes)."""
        if "Main" not in self.env_id:
            return None
        return L.grid_dims(split)

    def targeted_eid(self, carrot, overlay, split, rng):
        """An official-grid episode id for (carrot, overlay) with a random pose."""
        return L.targeted_eid(carrot, overlay, split, rng)

    def _actor(self, name):
        """Actor by name (objs_carrot / objs_plate hold every env's selections)."""
        b = self.base
        return b.objs_carrot[name] if name in b.objs_carrot else b.objs_plate[name]

    def _actor_pq(self, name, i=0):
        a = self._actor(name)
        p = IU.to_np(a.pose.p).reshape(-1, 3)
        q = IU.to_np(a.pose.q).reshape(-1, 4)
        return self._pick(p, i).astype(np.float32), self._pick(q, i).astype(np.float32)

    def failure_features(self, i=0):
        """Simulator geometry of the object and plate for failure classification."""
        cp, cq = self._actor_pq(self._src_names[i], i)
        pp, _ = self._actor_pq(self._tgt_names[i], i)
        f = {"carrot_p": cp, "carrot_q": cq, "plate_p": pp}
        for k, attr in (("carrot_bbox", "carrot_bbox_world"), ("plate_bbox", "plate_bbox_world")):
            v = getattr(self.base, attr, None)
            if v is not None:
                f[k] = self._pick(IU.to_np(v).reshape(-1, 3), i).astype(np.float32)
        return f

    def classify_failure(self, init_feats, obs=None, app_tau=None, tau=None, i=0):
        """Appearance (the object turned by more than app_tau from its initial orientation) > Adjacent (its
        horizontal AABB gap to another object below tau, or contact) > Position, from simulator geometry."""
        import torch
        app_tau = self.failure_appearance_quat_tau if app_tau is None else float(app_tau)
        tau = self.failure_adjacent_gap_tau if tau is None else float(tau)
        b = self.base
        src = self._actor(self._src_names[i])
        cur = self.failure_features(i)
        cq = np.asarray(cur["carrot_q"], float)
        iq = np.asarray(init_feats.get("carrot_q", cq), float)
        qang = quat_angle(iq, cq)   # the object's turn (no gripper symmetry here)

        c_xy = np.asarray(cur["carrot_p"], float)[:2]
        c_half = (np.asarray(cur["carrot_bbox"], float)[:2] / 2.0) if "carrot_bbox" in cur else np.array([0.02, 0.02])
        p_half = (np.asarray(cur["plate_bbox"], float)[:2] / 2.0) if "plate_bbox" in cur else np.array([0.05, 0.05])
        # the other objects: plates (plate size) and the other carrots (the object's size)
        others = [(o, c_half) for o in getattr(b, "objs_carrot", {}).values() if o is not src]
        others += [(o, p_half) for o in getattr(b, "objs_plate", {}).values()]

        def _gap(o, oh):                                    # horizontal boundary gap of two rotated AABBs
            o_xy = self._pick(IU.to_np(o.pose.p).reshape(-1, 3), i)[:2].astype(np.float64)
            return float(np.linalg.norm(np.maximum(np.abs(c_xy - o_xy) - c_half - oh, 0.0)))
        min_gap = min((_gap(o, oh) for o, oh in others), default=float("inf"))

        try:
            b.scene._gpu_fetch_all()   # refresh the GPU contact buffers before reading pairwise forces
        except Exception:
            pass

        def _contact(o):
            try:
                return float(torch.linalg.norm(self._pick(torch.as_tensor(
                    b.scene.get_pairwise_contact_forces(src, o)).reshape(-1, 3), i)))
            except Exception:
                return 0.0
        maxf = max((_contact(o) for o, _ in others), default=0.0)

        dbg = {"qang": round(qang, 3), "min_gap": round(min_gap, 4), "max_contact": round(maxf, 4)}
        if qang > app_tau:
            return "Appearance", dbg
        if min_gap < tau or maxf > 1e-3:
            return "Adjacent", dbg
        return "Position", dbg

    def off_table(self, i=0, margin=None):
        """Whether the object or the plate fell below the table by more than margin (unrecoverable, kept out of
        the bench); a lifted object is above the table."""
        margin = self.off_table_margin if margin is None else float(margin)
        cp, _ = self._actor_pq(self._src_names[i], i)
        pp, _ = self._actor_pq(self._tgt_names[i], i)
        return bool(cp[2] < self.table_z - margin or pp[2] < self.table_z - margin)

    def dump_state(self, i=None):
        """The full sim state; i slices every leaf to [i:i+1] so a single env can restore it."""
        sd = self.base.get_state_dict()
        if i is None:
            return {"state": sd}
        import torch

        def _slice(x):
            if torch.is_tensor(x):
                return x[i:i + 1].clone()
            if isinstance(x, np.ndarray):
                return x[i:i + 1].copy()
            if isinstance(x, dict):
                return {k: _slice(v) for k, v in x.items()}
            return x
        return {"state": _slice(sd)}

    def restore_state(self, ep_seed, split, state, episode_id=None):
        """Re-draw the episode (its caches too), then set the saved state; returns the observation there. Targeted
        and batched draws need their episode_id."""
        self.reset(episode_id, int(ep_seed), split)
        self.base.set_state_dict(state)
        return self._restored()

    def restore_state_batch(self, ep_seeds, split, states, episode_ids):
        """restore_state for N envs: per-env episode ids and seeds, the saved [1, dim] states concatenated."""
        import torch
        if self.num_envs == 1:   # the single-env reset path, byte-identical to restore_state
            return self.restore_state(int(ep_seeds[0]), split, states[0], episode_ids[0])
        self.reset_batch(episode_ids, ep_seeds, split)

        def _cat(leaves):
            x0 = leaves[0]
            if torch.is_tensor(x0):
                return torch.cat([t.to(self.base.device) for t in leaves], dim=0)
            if isinstance(x0, np.ndarray):
                return np.concatenate(leaves, axis=0)
            if isinstance(x0, dict):
                return {k: _cat([s[k] for s in leaves]) for k in x0}
            return x0
        self.base.set_state_dict(_cat(list(states)))
        return self._restored()

    def _restored(self):
        """After set_state_dict: new tracking episodes, a refreshed render, the observation."""
        if _sam3track_on():
            self._trk_new_v = [True] * self.num_envs
            self._trk_cache_v = [None] * self.num_envs
        try:
            self.base.scene.update_render()
        except Exception:
            pass
        self._term = False
        self._term_v = np.zeros(self.num_envs, bool)
        return self.base.get_obs()

    def predict_chunk_pose(self, chunk, i=0):
        """World eef (pos[3], quat[4] wxyz) after the chunk, assuming each step reaches its target: position
        eef + R_base·Σ dpos; orientation R <- R_base·R(drot)·R_base^T·R per step (Euler xyz deltas)."""
        from scipy.spatial.transform import Rotation
        rq = self._pick(IU.to_np(self.base.agent.robot.pose.q).reshape(-1, 4), i).astype(np.float64)
        eef_w = self._pick(IU.to_np(self.base.agent.tcp.pose.p).reshape(-1, 3), i).astype(np.float64)
        qc = self._pick(IU.to_np(self.base.agent.tcp.pose.q).reshape(-1, 4), i).astype(np.float64)   # wxyz
        ch = np.asarray(chunk, np.float64).reshape(-1, 7)
        Rb = quat2mat(rq)
        pos = eef_w + Rb @ ch[:, :3].sum(0)
        if not (np.all(np.isfinite(qc)) and np.all(np.isfinite(ch[:, 3:6]))):   # diverged env: no orientation
            return pos.astype(np.float32), np.asarray(qc, np.float32)
        Rc = quat2mat(qc)
        for drot in ch[:, 3:6]:
            Rd = Rotation.from_euler("xyz", drot).as_matrix()
            Rc = Rb @ Rd @ Rb.T @ Rc
        try:
            qx = Rotation.from_matrix(Rc).as_quat()                                    # xyzw
        except (ValueError, np.linalg.LinAlgError):   # near-singular Rc -> current quat
            return pos.astype(np.float32), np.asarray(qc, np.float32)
        return pos.astype(np.float32), np.array([qx[3], qx[0], qx[1], qx[2]], np.float32)

    def _base_R(self, i):
        """The robot base's rotation in env i."""
        return quat2mat(self._pick(IU.to_np(self.base.agent.robot.pose.q).reshape(-1, 4), i).astype(np.float64))

    def retarget_chunk(self, chunk, q_mem, q_cur, i=0):
        return WX.retarget_chunk(chunk, self._base_R(i), q_mem, q_cur)

    def servo_action(self, eef_star_world, q_star=None, max_step=None, max_rot=None, i=0):
        """``raag.envs.widowx.servo_action`` with Euler xyz rotation deltas."""
        eef_w = self._pick(IU.to_np(self.base.agent.tcp.pose.p).reshape(-1, 3), i).astype(np.float64)
        qc = self._pick(IU.to_np(self.base.agent.tcp.pose.q).reshape(-1, 4), i)   # wxyz
        return WX.servo_action(self._base_R(i), eef_w, qc, eef_star_world, q_star,
                               self.servo_max_step if max_step is None else float(max_step),
                               self.servo_max_rot if max_rot is None else float(max_rot),
                               self.robot.flip_quat_np(), rotvec=False)
