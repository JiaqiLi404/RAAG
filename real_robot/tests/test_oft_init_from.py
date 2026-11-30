"""Continued fine-tuning (train.py --init-from) and the carrot30_from_delta80 training config."""

from __future__ import annotations

import argparse
import copy
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from real_robot.openvla_oft.delta_guidance import DELTA_REFERENCE
from real_robot.openvla_oft.train import (
    DEFAULT_CONFIG,
    INIT_STEP_ALIAS,
    base_view,
    build_command,
    build_init_dir,
    compute_schedule,
    required_init_components,
    resolve_init_request,
    validate_export_manifest,
    validate_init_source,
    validate_training_contract,
)
from real_robot.openvla_oft.write_training_sidecar import sidecar_payload
from real_robot.so101 import load_yaml

CONFIGS = DEFAULT_CONFIG.parent
DELTA80 = CONFIGS / "so101_oft_disc_delta80.yaml"
FROM_DELTA80 = CONFIGS / "so101_oft_disc_carrot30_from_delta80.yaml"


def _from_base(config: dict) -> dict:
    """The same config started from the base model: no model.init_from."""
    result = copy.deepcopy(config)
    result["model"].pop("init_from")
    return result


def _copy_link(target: Path, path: Path) -> None:
    """Stand-in for os.symlink: Windows test hosts may not grant symlink rights."""
    shutil.copyfile(target, path)


def _manifest(train_frames: list[int], val_frames: list[int]) -> dict:
    episodes = [
        {"split": split, "frames": frames, "episode_index": index,
         "target": "white_plate", "instruction": "Put the carrot on the white plate."}
        for index, (split, frames) in enumerate(
            [("train", f) for f in train_frames] + [("val", f) for f in val_frames]
        )
    ]
    return {"image_size": 256, "fps": 10, "action_dim": 6, "proprio_dim": 6,
            "action_space": "delta", "action_chunk_size": 10,
            "delta_reference": DELTA_REFERENCE, "episodes": episodes}


def _merged_checkpoint(root: Path, name: str = "so101_oft_disc_delta80_v1--3640_chkpt",
                       step: int = 3640, merged: bool = True) -> Path:
    source = root / name
    source.mkdir(parents=True)
    if merged:
        (source / "config.json").write_text('{"model_type": "openvla"}', encoding="utf-8")
        (source / "model-00001-of-00002.safetensors").write_bytes(b"w1")
        (source / "model-00002-of-00002.safetensors").write_bytes(b"w2")
        (source / "modeling_prismatic.py").write_text("# modeling", encoding="utf-8")
    (source / f"vision_backbone--{step}_checkpoint.pt").write_bytes(b"vision")
    (source / f"proprio_projector--{step}_checkpoint.pt").write_bytes(b"proprio")
    (source / "dataset_statistics.json").write_text("{}", encoding="utf-8")
    (source / "config.json.back.20260101_000000").write_text("{}", encoding="utf-8")
    (source / "lora_adapter").mkdir()
    (source / "lora_adapter" / "adapter_model.safetensors").write_bytes(b"lora")
    return source


def _args(**values) -> argparse.Namespace:
    base = {"init_from": None, "init_step": None, "init_workdir": None,
            "resume": None, "resume_step": None}
    base.update(values)
    return argparse.Namespace(**base)


class Carrot30ConfigTest(unittest.TestCase):
    def test_recipe_is_delta80s_with_the_white_plate_contract(self):
        delta80 = load_yaml(DELTA80)
        warm = load_yaml(FROM_DELTA80)
        validate_training_contract(warm)
        self.assertEqual(warm["model"]["init_from"], {"run": "so101_oft_disc_delta80_v1", "step": 3640})
        self.assertEqual(_from_base(warm)["model"], delta80["model"])
        for key in ("batch_size_per_gpu", "gradient_accumulation_steps", "target_epochs",
                    "learning_rate", "lr_decay_fraction", "checkpoint_every_epochs",
                    "image_augmentation", "merge_lora_during_training"):
            self.assertEqual(warm["training"][key], delta80["training"][key], key)
        self.assertEqual(warm["data"]["required_target"], "white_plate")
        validate_export_manifest_ok = _manifest([110] * 27, [110] * 3)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "manifest.json"
            path.write_text(json.dumps(validate_export_manifest_ok), encoding="utf-8")
            validate_export_manifest(path, warm)
            black = json.loads(path.read_text(encoding="utf-8"))
            black["episodes"][0]["target"] = "black_plate"
            path.write_text(json.dumps(black), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "non-training targets"):
                validate_export_manifest(path, warm)

    def test_thirty_episode_schedule_saves_its_final_step(self):
        config = load_yaml(FROM_DELTA80)
        for train_frames in (2934, 3153):   # the two extremes of which 3 episodes go to val
            per_episode = [train_frames // 27] * 26 + [train_frames - 26 * (train_frames // 27)]
            schedule = compute_schedule(_manifest(per_episode, [110] * 3), config, 1)
            self.assertEqual(schedule["max_steps"] % schedule["save_freq"], 0)
            self.assertEqual(schedule["max_steps"], schedule["steps_per_epoch"] * 20)
            self.assertLessEqual(schedule["max_steps"], 1000)


class InitFromTest(unittest.TestCase):
    def test_components_follow_the_head(self):
        config = load_yaml(FROM_DELTA80)
        self.assertEqual(required_init_components(config), ["vision_backbone", "proprio_projector"])
        l1 = copy.deepcopy(config)
        l1["model"].update(action_representation="l1", use_l1_regression=True)
        self.assertIn("action_head", required_init_components(l1))

    def test_unmerged_checkpoint_is_refused_with_the_merge_command(self):
        config = load_yaml(FROM_DELTA80)
        with tempfile.TemporaryDirectory() as tmp:
            source = _merged_checkpoint(Path(tmp), merged=False)
            with self.assertRaisesRegex(FileNotFoundError, "materialize_checkpoint"):
                validate_init_source(source, 3640, config)

    def test_wrong_checkpoint_or_step_is_refused(self):
        config = load_yaml(FROM_DELTA80)
        with tempfile.TemporaryDirectory() as tmp:
            other = _merged_checkpoint(Path(tmp), name="so101_oft_disc_delta80_v1--2730_chkpt", step=2730)
            with self.assertRaisesRegex(ValueError, "model.init_from"):
                validate_init_source(other, 2730, config)
            right = _merged_checkpoint(Path(tmp) / "b")
            (right / "proprio_projector--3640_checkpoint.pt").unlink()
            with self.assertRaisesRegex(FileNotFoundError, "proprio_projector--3640"):
                validate_init_source(right, 3640, config)

    def test_init_dir_presents_step_zero_and_never_links_writable_files(self):
        config = load_yaml(FROM_DELTA80)
        with tempfile.TemporaryDirectory() as tmp:
            source = _merged_checkpoint(Path(tmp))
            components = validate_init_source(source, 3640, config)
            linked: list[str] = []

            def link(target: Path, path: Path) -> None:
                linked.append(path.name)
                _copy_link(target, path)

            workdir = build_init_dir(source, components, Path(tmp) / "run.init", link=link)
            names = sorted(p.name for p in workdir.iterdir())
            self.assertIn(f"vision_backbone--{INIT_STEP_ALIAS}_checkpoint.pt", names)
            self.assertIn(f"proprio_projector--{INIT_STEP_ALIAS}_checkpoint.pt", names)
            self.assertNotIn("vision_backbone--3640_checkpoint.pt", names)
            self.assertNotIn("lora_adapter", names)
            self.assertFalse(any(n.startswith("config.json.back.") for n in names))
            # finetune.py rewrites these in --vla_path: they must be copies, not links.
            for writable in ("config.json", "modeling_prismatic.py", "dataset_statistics.json"):
                self.assertIn(writable, names)
                self.assertNotIn(writable, linked)
            self.assertEqual(
                (workdir / f"vision_backbone--{INIT_STEP_ALIAS}_checkpoint.pt").read_bytes(), b"vision"
            )
            # Rebuilding from the same source reuses it; a different source is refused.
            self.assertEqual(build_init_dir(source, components, workdir, link=_copy_link), workdir)
            other = _merged_checkpoint(Path(tmp) / "other")
            with self.assertRaises(FileExistsError):
                build_init_dir(other, validate_init_source(other, 3640, config), workdir, link=_copy_link)

    def test_config_decides_whether_init_from_is_required(self):
        warm = load_yaml(FROM_DELTA80)
        scratch = _from_base(warm)
        with tempfile.TemporaryDirectory() as tmp:
            source = _merged_checkpoint(Path(tmp))
            runs = Path(tmp) / "runs"
            with self.assertRaisesRegex(ValueError, "pass --init-from"):
                resolve_init_request(_args(), warm, runs, "r")
            with self.assertRaisesRegex(ValueError, "declares no model.init_from"):
                resolve_init_request(_args(init_from=source), scratch, runs, "r")
            with self.assertRaisesRegex(ValueError, "exclusive"):
                resolve_init_request(_args(init_from=source, resume=source, resume_step=1), warm, runs, "r")
            self.assertIsNone(resolve_init_request(_args(), scratch, runs, "r"))
            init = resolve_init_request(_args(init_from=source), warm, runs, "carrot30")
            self.assertEqual(init["step"], 3640)
            self.assertEqual(init["workdir"], runs / "carrot30.init")
            self.assertFalse(init["workdir"].exists(), "preflight must not create the init dir")

    def test_the_base_model_is_trained_from_a_folder_of_links(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "openvla-7b"
            (base / ".cache").mkdir(parents=True)
            for name in ("config.json", "modeling_prismatic.py", "model-00001-of-00001.safetensors", "config.json.back.1"):
                (base / name).write_text(f"the hub's {name}", encoding="utf-8")
            linked = []

            def link(path, target):
                linked.append(path.name)
                _copy_link(target, path)

            with patch.object(Path, "symlink_to", link):
                view = Path(base_view(str(base), Path(tmp) / "run.base"))
            self.assertEqual(view, Path(tmp) / "run.base/openvla-7b")   # materialize compares the folder's name
            self.assertEqual(linked, ["model-00001-of-00001.safetensors"])
            self.assertEqual(sorted(path.name for path in view.iterdir()),
                             ["config.json", "model-00001-of-00001.safetensors", "modeling_prismatic.py"])
            (view / "modeling_prismatic.py").write_text("OpenVLA-OFT's", encoding="utf-8")   # as finetune.py does
            self.assertEqual((base / "modeling_prismatic.py").read_text(encoding="utf-8"), "the hub's modeling_prismatic.py")
        self.assertEqual(base_view("openvla/openvla-7b", Path("unused")), "openvla/openvla-7b")

    def test_command_resumes_from_step_zero_with_the_fresh_schedule(self):
        config = load_yaml(FROM_DELTA80)
        schedule = compute_schedule(_manifest([110] * 27, [110] * 3), config, 1)
        command = build_command(config, Path("/oft"), Path("/rlds"), Path("/runs"),
                                "so101_oft_disc_carrot30_from_delta80_v1", 1, schedule,
                                Path("/runs/so101_oft_disc_carrot30_from_delta80_v1.init"),
                                INIT_STEP_ALIAS)
        joined = " ".join(command)
        self.assertIn("--resume True --resume_step 0", joined)
        self.assertIn("--vla_path /runs/so101_oft_disc_carrot30_from_delta80_v1.init", joined.replace("\\", "/"))
        self.assertIn(f"--max_steps {schedule['max_steps']}", joined)
        self.assertIn(f"--save_freq {schedule['save_freq']}", joined)
        self.assertIn("--run_id_override so101_oft_disc_carrot30_from_delta80_v1", joined)


class TrainingSidecarTest(unittest.TestCase):
    """raag_training.json names the checkpoint a continued run's adapter was trained on."""

    @staticmethod
    def _payload(config: Path) -> dict:
        with tempfile.TemporaryDirectory() as raw:
            manifest = Path(raw) / "manifest.json"
            manifest.write_text(json.dumps(_manifest([110] * 27, [110] * 3)), encoding="utf-8")
            return sidecar_payload(config, manifest)

    def test_a_continued_run_records_its_init_checkpoint(self):
        self.assertEqual(self._payload(FROM_DELTA80)["initialized_from"],
                         {"run": "so101_oft_disc_delta80_v1", "step": 3640})

    def test_a_run_from_openvla_records_none(self):
        self.assertNotIn("initialized_from", self._payload(DELTA80))


if __name__ == "__main__":
    unittest.main()
