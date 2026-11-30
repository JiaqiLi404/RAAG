"""Simulated (ManiSkill WidowX) memories converted for the SO101, and the controller's opt-in.

A synthetic bank is written in the simulator's own conventions -- world frame with the WidowX
base at the bridge twin's pose, WidowX tool axes, centroid-projected ground XY -- so every
expected number can be written down in the robot base frame by hand. No hardware, network or
real bank is needed; the real sim bank is judged by the converter's own report.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from raag.core import image as IU
from raag.core.embodiment import SO101, WIDOWX, set_profile
from raag.core.geometry import dxyz_of, eef_xyz_from_dxyz, quat_mul, quat_rotate, rel_orient
from raag.memory.bank import PLANE_BACKPROJECT, MemoryBank
from real_robot.openvla_oft import raag_controller as rc
from real_robot.openvla_oft.deploy.rollout import _video_frames, first_view
from real_robot.perception.convert_sim_bank import (
    GROUND_ESTIMATOR,
    TOOL_REMAPS,
    ConversionError,
    WorldToBase,
    convert_bank,
    quat_about_y,
)

FRAME = WorldToBase(0.127, 0.060, 0.85, 180.0)
TABLE_Z_WORLD = 0.86
TABLE_Z_BASE = TABLE_Z_WORLD - 0.85
K = np.array([[400.0, 0.0, 320.0], [0.0, 400.0, 240.0], [0.0, 0.0, 1.0]])
IMAGE_HW = (480, 640)
N, CLOSE_F, RELEASE_F = 30, 22, 28
FINGER_YAW = 0.4
OBJECT_THETA_BASE = 0.3
TRUTH_OFFSET_M = 0.005   # simulator truth sits 5 mm from the centroid estimate


def _qz(angle: float) -> np.ndarray:
    return np.array([np.cos(angle / 2.0), 0.0, 0.0, np.sin(angle / 2.0)])


def _qx(angle: float) -> np.ndarray:
    return np.array([np.cos(angle / 2.0), np.sin(angle / 2.0), 0.0, 0.0])


def _to_world_points(p_base: np.ndarray) -> np.ndarray:
    """Inverse of FRAME.points for the 180-degree yaw: (x, y) -> (-x, -y), then translate."""
    out = np.asarray(p_base, float).copy()
    out[..., :2] *= -1.0
    return out + np.array([FRAME.x, FRAME.y, FRAME.z])


def _to_world_xy(xy_base: np.ndarray) -> np.ndarray:
    return -np.asarray(xy_base, float) + np.array([FRAME.x, FRAME.y])


def _look_at(camera: np.ndarray, target: np.ndarray) -> np.ndarray:
    z = target - camera
    z /= np.linalg.norm(z)
    x = np.cross(z, [0.0, 0.0, 1.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    rotation = np.stack([x, y, z])
    return np.hstack([rotation, (-rotation @ camera)[:, None]])


EXTRINSIC = _look_at(_to_world_points(np.array([0.30, 0.45, 0.45])),
                     _to_world_points(np.array([0.30, 0.05, TABLE_Z_BASE])))


def _normalized_center(xy_world: np.ndarray) -> np.ndarray:
    u, v, _ = IU.project(K, EXTRINSIC, [xy_world[0], xy_world[1], TABLE_Z_WORLD])
    return np.array([u / IMAGE_HW[1], v / IMAGE_HW[0]], np.float32)


def _widowx_base_quat(down: str) -> np.ndarray:
    """A top-down WidowX tool in the base frame whose `down` local axis points at the table."""
    tilt = {"+x": quat_about_y(90.0), "-x": quat_about_y(-90.0), "+z": _qx(np.pi)}[down]
    return quat_mul(_qz(FINGER_YAW), tilt)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_sim_bank(directory: Path, *, down: str = "+x", instruction: str = "put carrot on plate",
                   objects=((0.30, 0.05), (0.27, -0.02))) -> dict:
    """A fetched slice in the simulator's conventions; returns the base-frame truth per sample."""
    truth = {}
    for number, object_xy in enumerate(objects):
        cell, episode = f"c00_s{number + 1:02d}", 7 + 5 * number
        name = f"{cell}/mem0_eid{episode}"
        (directory / cell).mkdir(parents=True, exist_ok=True)
        ground_base = np.asarray(object_xy, float)
        plate_base = np.array([0.25, -0.10])
        start = np.array([0.18, -0.06, 0.20])
        grasp = np.array([ground_base[0], ground_base[1], TABLE_Z_BASE + 0.025])
        steps = np.linspace(0.0, 1.0, CLOSE_F + 1)[:, None]
        approach = start + (grasp - start) * steps
        lift = grasp + np.linspace(0.0, 0.10, N - CLOSE_F)[1:, None] * np.array([0.0, 0.0, 1.0])
        position_base = np.concatenate([approach, lift])
        quat_base = np.tile(_widowx_base_quat(down), (N, 1))
        position_world = _to_world_points(position_base)
        quat_world = quat_mul(_qz(np.pi), quat_base)
        ground_world = _to_world_xy(ground_base)
        plate_world = _to_world_xy(plate_base)
        theta_world = (OBJECT_THETA_BASE + np.pi + np.pi / 2) % np.pi - np.pi / 2
        grip = np.where(np.arange(N) < CLOSE_F, WIDOWX.grip_open_full, WIDOWX.grip_closed_empty)
        metadata = {
            "camera_K": K.tolist(), "camera_E": EXTRINSIC.tolist(), "image_hw": list(IMAGE_HW),
            "table_z": TABLE_Z_WORLD, "source_obj": "carrot_sim", "target_obj": "plate",
            "env_id": "PutOnPlateInScene25Main-v3", "obj_seg_id": 17, "tgt_seg_id": 18,
        }
        ones = np.ones((N, 16, 16), np.uint8)
        np.savez(
            directory / f"{name}.npz",
            obj_center=np.tile(_normalized_center(ground_world), (N, 1)),
            obj_area=np.full(N, 0.01, np.float32), obj_bbox=np.tile([0.05, 0.12], (N, 1)).astype(np.float32),
            obj_theta=np.full(N, 0.2, np.float32), obj_phi=ones, obj_vis=np.ones(N, np.uint8),
            tgt_center=np.tile(_normalized_center(plate_world), (N, 1)),
            tgt_area=np.full(N, 0.05, np.float32), tgt_bbox=np.tile([0.2, 0.2], (N, 1)).astype(np.float32),
            tgt_theta=np.zeros(N, np.float32), tgt_phi=ones, tgt_vis=np.ones(N, np.uint8),
            grip_uv=np.full((N, 2), 0.5, np.float32),
            eef_pose=np.concatenate([position_world, quat_world], axis=1).astype(np.float32),
            grip_open=grip.astype(np.float32),
            # deliberately wrong: MemoryBank.load must rebuild them from the centroids
            obj_ground_xy=np.zeros((N, 2), np.float32), tgt_ground_xy=np.zeros((N, 2), np.float32),
            obj_table_theta=np.full(N, theta_world, np.float32), obj_elong=np.full(N, 0.8, np.float32),
            obj_ground_xy_raw=np.tile(ground_world, (N, 1)).astype(np.float32),
            tgt_ground_xy_raw=np.tile(plate_world, (N, 1)).astype(np.float32),
            obj_phi_raw=ones, obj_bbox_raw=np.tile([0.05, 0.12], (N, 1)).astype(np.float32),
            actions=np.random.default_rng(number).normal(size=(N, 7)).astype(np.float32),
            chunk_boundary=(np.arange(N) % 5 == 0),
            chunks=np.zeros((6, 5, 7), np.float32),
            alpha=np.linspace(0, 1, N).astype(np.float32), w_topk=np.ones(N, np.float32),
            dxy=np.linspace(0.2, 0.0, N).astype(np.float32),
            close_f=CLOSE_F, release_f=RELEASE_F, episode_id=episode,
            cell_key=json.dumps([0, number + 1]), instruction=instruction,
            scene="maniskill_put_on_plate_25", policy="oft", source="policy-success",
            metadata=json.dumps(metadata, sort_keys=True),
        )
        labels = np.zeros((N, 48, 64), np.uint8)
        labels[:, 10:20, 10:20] = 1
        labels[:, 30:40, 30:50] = 2
        labels[:, 0:5, 0:5] = 3
        np.savez_compressed(directory / f"{name}_mask.npz", mask=labels)
        obj_xyz = np.tile([ground_world[0] + TRUTH_OFFSET_M, ground_world[1], TABLE_Z_WORLD + 0.015], (N, 1))
        np.savez(directory / f"{name}_debug.npz", obj_xyz=obj_xyz.astype(np.float32),
                 tgt_xyz=np.tile([*plate_world, TABLE_Z_WORLD], (N, 1)).astype(np.float32),
                 priv_dxy=np.zeros(N, np.float32), episode_id=episode)
        (directory / f"{name}.json").write_text(json.dumps(
            {"episode_id": episode, "cell": cell, "instruction": instruction}), encoding="utf-8")
        truth[name] = {"position_base": position_base, "quat_base": quat_base,
                       "ground_base": ground_base, "plate_base": plate_base,
                       "position_world": position_world, "quat_world": quat_world,
                       "ground_world": ground_world}
    files = sorted(p for p in directory.rglob("*") if p.is_file())
    (directory / "MANIFEST.sha256").write_text(
        "".join(f"{_sha256(p)}  {p.relative_to(directory).as_posix()}\n" for p in files),
        encoding="utf-8")
    (directory / "SOURCE").write_text(
        "bank=outputs/memory/maniskill_25main/v1/train\n"
        "host=test-host\nfetched_utc=2026-01-01T00:00:00Z\nsamples=2\n", encoding="utf-8")
    return truth


class _Workspace(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.source = self.tmp / "source"
        self.root = self.tmp / "memory"
        self.truth = write_sim_bank(self.source)

    def tearDown(self) -> None:
        set_profile(WIDOWX)
        self._tmp.cleanup()

    def convert(self, **kwargs):
        kwargs.setdefault("compare_tag", None)
        return convert_bank(self.source, "carrot", self.root, tag="sim_test", **kwargs)

    def converted(self, index: int = 0) -> dict:
        path = sorted((self.root / "sim_test/train/carrot").glob("mem*_eid*.npz"))
        path = [p for p in path if not p.name.endswith(("_mask.npz", "_debug.npz"))][index]
        with np.load(path, allow_pickle=False) as data:
            out = {key: data[key] for key in data.files}
        out["metadata"] = json.loads(str(out["metadata"].item()))
        out["path"] = path
        return out


class ConvertSimBankTests(_Workspace):
    def test_world_becomes_the_base_frame_and_tool_axes_become_the_so101s(self) -> None:
        report = self.convert()
        self.assertEqual(report["tool_remap"]["widowx_down_axis"], "+x")
        self.assertEqual(report["tool_remap"]["agreement"], 1.0)
        data = self.converted(0)
        truth = self.truth["c00_s01/mem0_eid7"]
        np.testing.assert_allclose(data["eef_pose"][:, :3], truth["position_base"], atol=1e-6)
        for q, q_widowx in zip(data["eef_pose"][:, 3:7], truth["quat_base"]):
            # SO101 approach axis (local +Z) is the WidowX approach axis (local +X): straight down
            np.testing.assert_allclose(quat_rotate(q, [0, 0, 1]), [0, 0, -1], atol=1e-6)
            # and the finger line (local Y on both robots) is untouched
            np.testing.assert_allclose(quat_rotate(q, [0, 1, 0]),
                                       quat_rotate(q_widowx, [0, 1, 0]), atol=1e-6)
        # the centroid rewrite ran in the WORLD frame first: the stored zeros were replaced
        np.testing.assert_allclose(data["obj_ground_xy"], np.tile(truth["ground_base"], (N, 1)), atol=1e-5)
        np.testing.assert_allclose(data["tgt_ground_xy"], np.tile(truth["plate_base"], (N, 1)), atol=1e-5)
        np.testing.assert_allclose(data["obj_ground_xy_raw"], np.tile(truth["ground_base"], (N, 1)), atol=1e-6)
        np.testing.assert_allclose(data["obj_table_theta"], OBJECT_THETA_BASE, atol=1e-6)
        self.assertAlmostEqual(data["metadata"]["table_z"], TABLE_Z_BASE, places=5)
        self.assertTrue(all(row["ground_rewritten_by_load"] for row in report["samples"]))
        self.assertEqual(report["summary"]["down_axis"], {"+z": 2})
        self.assertEqual(report["summary"]["objects_in_front"], [2, 2])
        self.assertEqual(report["warnings"], [])

    def test_the_recalled_relation_keeps_its_world_offset(self) -> None:
        self.convert()
        data = self.converted(0)
        truth = self.truth["c00_s01/mem0_eid7"]
        k = CLOSE_F - 2
        set_profile(SO101)
        d_so101 = dxyz_of(data["eef_pose"][k], data["obj_ground_xy"][k], TABLE_Z_BASE)
        np.testing.assert_allclose(
            eef_xyz_from_dxyz(data["obj_ground_xy"][k], TABLE_Z_BASE, d_so101, data["eef_pose"][k, 3:7]),
            truth["position_base"][k], atol=1e-6)
        set_profile(WIDOWX)
        world_eef = np.concatenate([truth["position_world"][k], truth["quat_world"][k]])
        d_widowx = dxyz_of(world_eef, truth["ground_world"], TABLE_Z_WORLD)
        # the same physical relation, expressed in the remapped tool axes: d_so101 = R_fix^T d_widowx
        inverse_remap = TOOL_REMAPS["+x"] * np.array([1.0, -1.0, -1.0, -1.0])
        np.testing.assert_allclose(d_so101, quat_rotate(inverse_remap, d_widowx), atol=1e-6)
        # the grasp line against the object's long axis survives the frame change too
        set_profile(SO101)
        self.assertAlmostEqual(
            rel_orient(data["eef_pose"][k, 3:7], data["obj_table_theta"][k]),
            rel_orient(truth["quat_base"][k], OBJECT_THETA_BASE), places=5)

    def test_the_tool_point_moves_along_the_approach_axis(self) -> None:
        plain = self.convert(dry_run=True)
        report = self.convert(tool_offset_m=0.024)
        data = self.converted(0)
        truth = self.truth["c00_s01/mem0_eid7"]
        # the fixture's tool points straight down, so the point moves 24 mm down and nowhere else
        np.testing.assert_allclose(data["eef_pose"][:, :3],
                                   truth["position_base"] + np.array([0.0, 0.0, -0.024]), atol=1e-6)
        for q in data["eef_pose"][:, 3:7]:
            np.testing.assert_allclose(quat_rotate(q, [0, 0, 1]), [0, 0, -1], atol=1e-6)
        self.assertEqual(data["metadata"]["cross_domain"]["tool_point_offset"]["m"], 0.024)
        self.assertEqual(report["tool_point_offset"]["m"], 0.024)
        self.assertEqual(plain["tool_point_offset"]["m"], 0.0)
        self.assertAlmostEqual(
            plain["samples"][0]["tcp_height_above_table_mm"]
            - report["samples"][0]["tcp_height_above_table_mm"], 24.0, places=1)

    def test_memory_bank_keeps_the_converted_ground(self) -> None:
        self.convert()
        bank = MemoryBank(tag="sim_test", split="train", root=str(self.root))
        self.assertEqual(len(bank), 2)
        loaded = bank.load(0)
        np.testing.assert_allclose(loaded["obj_ground_xy"],
                                   np.tile(self.truth["c00_s01/mem0_eid7"]["ground_base"], (N, 1)),
                                   atol=1e-5)
        self.assertAlmostEqual(float(loaded["table_z"]), TABLE_Z_BASE, places=5)

    def test_metadata_is_honest_and_actions_are_dropped(self) -> None:
        self.convert()
        data = self.converted(0)
        metadata = data["metadata"]
        self.assertEqual(data["actions"].shape, (0, SO101.action_dim))
        self.assertEqual(data["chunks"].shape, (0, 1, SO101.action_dim))
        self.assertEqual(metadata["robot"], WIDOWX.name)
        self.assertEqual(metadata["ground_estimator"], GROUND_ESTIMATOR)
        self.assertNotEqual(metadata["ground_estimator"], PLANE_BACKPROJECT)
        self.assertNotIn("camera_K", metadata)
        self.assertNotIn("camera_E", metadata)
        self.assertIsNone(metadata["tracking"])
        cross = metadata["cross_domain"]
        self.assertEqual(cross["target_robot"], SO101.name)
        self.assertEqual(cross["source_robot"], WIDOWX.name)
        self.assertEqual(cross["source_bank"], "maniskill_25main/v1/train")
        self.assertEqual(cross["source_sample"], "c00_s01/mem0_eid7")
        self.assertIn("c00_s01/mem0_eid7.npz", cross["source_sha256"])
        self.assertIn("camera_K", cross["source_metadata"])
        self.assertEqual(str(data["source"].item()), "simulation:policy-success")
        np.testing.assert_allclose(data["grip_open"][0], SO101.grip_open_full, atol=1e-4)
        np.testing.assert_allclose(data["grip_open"][-1], SO101.grip_closed_empty, atol=1e-4)
        np.testing.assert_allclose(data["grip_open_source"][0], WIDOWX.grip_open_full, atol=1e-6)

    def test_sidecars_follow_the_so101_format(self) -> None:
        report = self.convert()
        stem = self.converted(0)["path"].with_suffix("")
        with np.load(f"{stem}_mask.npz", allow_pickle=False) as masks:
            self.assertEqual(masks["obj"].dtype, np.bool_)
            self.assertEqual(int(masks["obj"][0].sum()), 100)
            self.assertEqual(int(masks["tgt"][0].sum()), 200)
        with np.load(f"{stem}_debug.npz", allow_pickle=False) as debug:
            truth = self.truth["c00_s01/mem0_eid7"]["ground_base"]
            # the 5 mm world +x offset is a 5 mm base -x offset under the half turn
            np.testing.assert_allclose(debug["obj_xyz"][0, :2], truth - [TRUTH_OFFSET_M, 0.0], atol=1e-6)
        self.assertAlmostEqual(report["samples"][0]["estimator_bias_first_mm"], 5.0, places=1)
        self.assertTrue((self.root / "sim_test/train/carrot/conversion_report.json").is_file())

    def test_a_tampered_file_aborts_before_anything_is_written(self) -> None:
        path = self.source / "c00_s01/mem0_eid7.npz"
        payload = bytearray(path.read_bytes())
        payload[-1] ^= 0xFF
        path.write_bytes(bytes(payload))
        with self.assertRaisesRegex(ConversionError, "sha256 mismatch: c00_s01/mem0_eid7.npz"):
            self.convert()
        self.assertFalse((self.root / "sim_test").exists())

    def test_an_existing_bank_is_never_overwritten(self) -> None:
        self.convert()
        with self.assertRaisesRegex(ConversionError, "not empty"):
            self.convert()

    def test_dry_run_writes_nothing(self) -> None:
        report = self.convert(dry_run=True)
        self.assertTrue(report["dry_run"])
        self.assertFalse((self.root / "sim_test").exists())

    def test_a_whole_memory_gives_the_samples_that_name_the_object(self) -> None:
        with_manifest = self.convert()
        (self.source / "MANIFEST.sha256").unlink()
        (self.source / "SOURCE").unlink()
        other = sorted(self.source.glob("*/mem*_eid*.json"))[0]
        stem = other.with_suffix("")
        facts = json.loads(other.read_text(encoding="utf-8"))
        other.write_text(json.dumps({**facts, "instruction": "put sponge on plate"}), encoding="utf-8")
        report = convert_bank(self.source, "carrot", self.root, tag="whole", compare_tag=None)
        names = [row["sample"] for row in report["samples"]]
        self.assertEqual(len(names), len(with_manifest["samples"]) - 1)
        self.assertNotIn(stem.relative_to(self.source).as_posix(), names)
        with self.assertRaisesRegex(ConversionError, "names 'banana'"):
            convert_bank(self.source, "banana", self.root, tag="none", compare_tag=None)

    def test_another_object_is_refused(self) -> None:
        with self.assertRaisesRegex(ConversionError, "does not name 'banana'"):
            convert_bank(self.source, "banana", self.root, tag="sim_test", compare_tag=None)


class ToolRemapDetectionTests(unittest.TestCase):
    def test_an_unreadable_approach_axis_needs_an_explicit_remap(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "source"
            write_sim_bank(source, down="+z")
            with self.assertRaisesRegex(ConversionError, "--tool-remap"):
                convert_bank(source, "carrot", Path(tmp) / "memory", compare_tag=None, dry_run=True)
            report = convert_bank(source, "carrot", Path(tmp) / "memory", compare_tag=None,
                                  dry_run=True, tool_remap="+x")
            self.assertEqual(report["tool_remap"]["selected_by"], "+x")
            self.assertTrue(any("not +z everywhere" in w for w in report["warnings"]))
        set_profile(WIDOWX)

    def test_minus_x_is_read_off_the_data(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "source"
            write_sim_bank(source, down="-x")
            report = convert_bank(source, "carrot", Path(tmp) / "memory", compare_tag=None,
                                  dry_run=True)
            self.assertEqual(report["tool_remap"]["widowx_down_axis"], "-x")
            self.assertEqual(report["summary"]["down_axis"], {"+z": 2})
        set_profile(WIDOWX)

    def test_theta_is_shifted_by_the_yaw_and_wrapped_as_an_axis(self) -> None:
        frame = WorldToBase(0.0, 0.0, 0.0, 90.0)
        np.testing.assert_allclose(frame.theta(np.array([0.0, 1.2])),
                                   [-np.pi / 2, 1.2 - np.pi / 2], atol=1e-12)
        np.testing.assert_allclose(frame.ground_xy(np.array([[0.0, 1.0]])), [[1.0, 0.0]], atol=1e-12)


class _StubAnnotator:
    def __init__(self, profile_dir):
        self.profile_dir = profile_dir
        self.camera = SimpleNamespace(height=720, width=1280)

    @staticmethod
    def fingerprint():
        return {"profile": "stub"}

    @staticmethod
    def annotate(state, mask, tgt_mask, image_hw, rgb=None):
        down = quat_mul(_qz(FINGER_YAW), quat_about_y(180.0))   # SO101 tool +Z pointing down
        return SimpleNamespace(
            obj_ground_xy=np.array([0.31, 0.04]), tgt_ground_xy=None, table_z=0.0,
            eef_pose=np.concatenate([[0.20, -0.05, 0.20], down]),
            obj_phi=np.ones((16, 16), np.uint8), obj_bbox=np.array([0.05, 0.12]),
            obj_table_theta=OBJECT_THETA_BASE, obj_elong=0.8)


class CrossDomainControllerTests(_Workspace):
    def setUp(self) -> None:
        super().setUp()
        self.convert()
        self.patches = [
            patch.object(rc, "SO101Annotator", _StubAnnotator),
            patch.object(rc, "active_calibration_dir", return_value=self.tmp / "profile/motor"),
            patch.dict(os.environ, {"RAAG_SO101_MEMORY": str(self.root)}),
        ]
        for active in self.patches:
            active.start()

    def tearDown(self) -> None:
        for active in reversed(self.patches):
            active.stop()
        super().tearDown()

    def controller(self, **kwargs):
        return rc.SO101RaagLocalizeController(
            "carrot", "offline", memory_tag="sim_test", **kwargs)

    def test_a_converted_bank_is_refused_unless_the_run_opts_in(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "--allow-cross-domain-bank"):
            self.controller()
        controller = self.controller(allow_cross_domain_bank=True)
        self.assertEqual(controller.cross_domain["memories"], 2)
        self.assertEqual(len(controller.bank), 2)   # no tracking QC, endpoint QC passes

    def test_a_bank_converted_for_another_robot_is_refused_even_when_allowed(self) -> None:
        data = self.converted(0)
        data["metadata"]["cross_domain"]["target_robot"] = "koch"
        arrays = {k: v for k, v in data.items() if k not in ("metadata", "path")}
        np.savez(data["path"], metadata=json.dumps(data["metadata"]), **arrays)
        with self.assertRaisesRegex(RuntimeError, "converted for robot 'koch'"):
            self.controller(allow_cross_domain_bank=True)

    def test_mismatches_are_recorded_instead_of_raised(self) -> None:
        controller = self.controller(allow_cross_domain_bank=True)
        mask = np.zeros((720, 1280), bool)
        mask[300:340, 600:700] = True
        response = {"image_hw": [720, 1280], "candidates": [{"mask": mask, "score": 0.9}],
                    "fingerprint": {"backend": "sam3_video", "dtype": "bfloat16"}}
        with patch.object(rc, "request_first_frame_candidates", return_value=response):
            details = controller.initialize({"raw_top_image": np.zeros((720, 1280, 3), np.uint8),
                                             "state": np.zeros(6)})
        np.testing.assert_array_equal(controller.mask, mask)
        written = json.loads(json.dumps(details))   # what the robot computer logs
        overrides = " | ".join(written["compatibility_overrides"])
        for expected in ("ground_estimator", "camera", "image_hw", "robot",
                         "calibration fingerprint differs", "SAM3 fingerprint differs"):
            self.assertIn(expected, overrides)
        self.assertEqual(written["memory_cross_domain"]["source_bank"], "maniskill_25main/v1/train")
        self.assertEqual(written["cross_domain_bank"]["memories"], 2)

    def test_native_memories_keep_every_check(self) -> None:
        controller = self.controller(allow_cross_domain_bank=True)
        data = self.converted(0)
        metadata = dict(data["metadata"])
        del metadata["cross_domain"]
        arrays = {k: v for k, v in data.items() if k not in ("metadata", "path")}
        native = self.tmp / "native.npz"
        for tracking, usable in (({"d_close_mm": 100.0}, False),
                                 ({"d_close_mm": 10.0, "follow_err_mm": 5.0,
                                   "hand_travel_mm": 50.0, "pre_wobble_mm": 20.0}, True)):
            metadata["tracking"] = tracking
            np.savez(native, metadata=json.dumps(metadata), **arrays)
            self.assertEqual(controller._memory_is_usable(str(native)), usable)
        controller.bank.paths = [str(native)]
        with self.assertRaisesRegex(RuntimeError, "incompatible"):
            controller._check_compatibility(0, {"backend": "sam3_video"})

    def native(self, phrase: str, name: str) -> None:
        """One of the converted memories as a native one, built with a phrase of its own."""
        data = self.converted(0)
        metadata = {key: value for key, value in data["metadata"].items() if key != "cross_domain"}
        metadata["track_phrases"] = {"obj": phrase}
        metadata["tracking"] = {"d_close_mm": 10.0, "follow_err_mm": 5.0, "hand_travel_mm": 50.0, "pre_wobble_mm": 20.0}
        arrays = {k: v for k, v in data.items() if k not in ("metadata", "path")}
        folder = self.root / "native/train/carrot"
        folder.mkdir(parents=True, exist_ok=True)
        np.savez(folder / name, metadata=json.dumps(metadata), **arrays)

    def test_a_native_memory_is_asked_with_the_phrase_it_was_built_with(self) -> None:
        def controller():
            return rc.SO101RaagLocalizeController(
                "carrot", "offline", memory_tag="native",
                sam3_phrase="tapered carrot toy on the table")   # the session config's, of another scene

        self.native("cream carrot toy", "mem0_eid7.npz")
        self.assertEqual(controller()._live_phrase(), "cream carrot toy")
        self.native("carrot", "mem1_eid8.npz")
        with self.assertRaisesRegex(RuntimeError, "different SAM 3 phrases"):
            controller()

    def test_the_first_frame_is_asked_with_the_scene_phrase(self) -> None:
        phrase = "tapered carrot toy on the table"
        controller = self.controller(allow_cross_domain_bank=True, sam3_phrase=phrase)
        mask = np.zeros((720, 1280), bool)
        mask[300:340, 600:700] = True
        response = {"image_hw": [720, 1280], "candidates": [{"mask": mask, "score": 0.9}],
                    "fingerprint": {"backend": "sam3_video", "dtype": "bfloat16"}}
        with patch.object(rc, "request_first_frame_candidates", return_value=response) as ask:
            details = controller.initialize({"raw_top_image": np.zeros((720, 1280, 3), np.uint8),
                                             "state": np.zeros(6)})
        self.assertEqual(ask.call_args.args[2], phrase)
        self.assertEqual(details["phrase"], phrase)
        # a converted bank records no phrase: an admitted difference, listed with the others
        self.assertIn("SAM3 phrase", " | ".join(details["compatibility_overrides"]))

    def test_a_native_bank_cut_with_another_phrase_is_refused(self) -> None:
        controller = self.controller(allow_cross_domain_bank=True,
                                     sam3_phrase="tapered carrot toy on the table")
        data = self.converted(0)
        metadata = dict(data["metadata"])
        del metadata["cross_domain"]
        live = {"backend": "sam3_video", "dtype": "bfloat16"}
        metadata.update(ground_estimator="undistorted_general_plane", two_view=False,
                        camera="observation.images.top", image_hw=[720, 1280], robot="so101",
                        calibration=_StubAnnotator.fingerprint(), segmenter=live)
        arrays = {k: v for k, v in data.items() if k not in ("metadata", "path")}
        for name, bank_phrase in (("same", "tapered carrot toy on the table"),
                                  ("other", "cream carrot toy")):
            native = self.tmp / f"native_{name}.npz"
            metadata["track_phrases"] = {"obj": bank_phrase}
            np.savez(native, metadata=json.dumps(metadata), **arrays)
            controller.bank.paths = [str(native)]
            if name == "same":
                self.assertEqual(controller._check_compatibility(0, live), [])
            else:
                with self.assertRaisesRegex(RuntimeError, "SAM3 phrase: bank 'cream carrot toy'"):
                    controller._check_compatibility(0, live)


class _ViewAnnotator:
    @staticmethod
    def base_to_tool(joints):
        transform = np.eye(4)
        transform[:3, 3] = [0.2, 0.0, 0.2]
        return transform

    @staticmethod
    def project_to_image(xyz):
        return np.array([0.5, 0.5])


class ShownMemoryTests(_Workspace):
    """The inference computer's answer to a rollout that recalled the first converted memory, on the dashboard."""

    def show(self, metadata=None):
        from real_robot.openvla_oft import raag_debug_view as dv

        self.convert()
        data = self.converted(0)
        if metadata is not None:
            kept = {key: value for key, value in data["metadata"].items() if key != "cross_domain"}
            np.savez(data["path"], metadata=json.dumps({**kept, **metadata}),
                     **{k: v for k, v in data.items() if k not in ("metadata", "path")})
        else:
            import cv2

            video = data["path"].with_name(data["path"].stem + "_raw.mp4")
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 12, (64, 48))
            if not writer.isOpened():
                self.skipTest("this OpenCV build cannot write mp4")
            for _ in range(N):
                writer.write(np.full((48, 64, 3), 90, np.uint8))
            writer.release()
        controller = SimpleNamespace(
            bank=SimpleNamespace(paths=[str(data["path"])]), annotator=_ViewAnnotator(), mask=np.zeros((48, 64), bool),
            target={"sample": 0, "matched_frame": 3, "endpoint_frame": CLOSE_F - 2}, target_xyz=np.array([0.3, 0.05, 0.04]))
        answer = json.loads(json.dumps({"details": {"object": "carrot", "target_eef_xyz": [0.3, 0.05, 0.04]},
                                        "view": first_view(controller, np.zeros(6))}))
        dashboard = dv.RaagDebugView("127.0.0.1", 0, auto_open_browser=False)
        if not dashboard.enabled:
            self.skipTest("cannot bind a local port")
        self.addCleanup(dashboard._server.server_close)
        self.addCleanup(dashboard._server.shutdown)
        dashboard._show_recall(np.zeros((48, 64, 3), np.uint8), answer["details"], answer["view"], self.tmp / "view")
        self.assertTrue((self.tmp / "view/raag_debug_latest.png").is_file())
        return dashboard

    def test_a_converted_memory_is_shown_from_its_own_video(self) -> None:
        from real_robot.openvla_oft import raag_debug_view as dv

        with patch.object(dv, "_extract_episode_frames", side_effect=AssertionError("looked up a LeRobot demo")):
            dashboard = self.show()
        self.assertEqual(dashboard._state["memory_source"], "maniskill_25main/v1/train episode 7")

    def test_a_memory_whose_recording_is_elsewhere_is_shown_without_its_pictures(self) -> None:
        from real_robot.openvla_oft import raag_debug_view as dv

        with patch.dict(os.environ, {"RAAG_SO101_OUTPUTS": str(self.tmp), "RAAG_SO101_LEROBOT": str(self.tmp / "none")}):
            dashboard = self.show(metadata={"recording": "so101_raag_pick_place"})
            self.assertIn("not on this computer", dashboard._state["memory_source"])
            (self.tmp / "datasets/so101_raag_pick_place").mkdir(parents=True)
            self.assertEqual(dv.recording_root("so101_raag_pick_place").name, "so101_raag_pick_place")
            self.assertEqual(dv.recording_root(None).name, "none")


class ConvertedVideoTests(unittest.TestCase):
    def test_converted_memories_show_their_own_video(self) -> None:
        import cv2

        with tempfile.TemporaryDirectory() as tmp:
            video = Path(tmp) / "mem0_eid7_raw.mp4"
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 12, (64, 48))
            if not writer.isOpened():
                self.skipTest("this OpenCV build cannot write mp4")
            for index in range(6):
                writer.write(np.full((48, 64, 3), (0, 0, 40 * index), np.uint8))   # BGR: red ramps
            writer.release()
            first, second = _video_frames(video, (1, 4))
            self.assertEqual(second.shape, (48, 64, 3))
            self.assertGreater(second[..., 0].mean(), first[..., 0].mean() + 60)   # RGB red
            with self.assertRaises(IndexError):
                _video_frames(video, (2, 99))
            with self.assertRaises(FileNotFoundError):
                _video_frames(Path(tmp) / "none.mp4", (0,))


if __name__ == "__main__":
    unittest.main()
