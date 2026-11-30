"""The calibration of an SO-ARM101 setup in one command, part by part.

It first lists every part: whether it is calibrated, from how much data, with which error, and the error in our own
experiments. Then you choose: the next part, one part again, or more data for one. After each part it computes the part,
then everything that depends on it, and shows the list again.

    python -m real_robot.scripts.calibrate --name lab_YYYYMMDD --follower-port COM5 --leader-port COM3 \\
        --top-camera 1 --wrist-camera 0 --square-mm 19.88 --marker-mm 15.00       # the first time
    python -m real_robot.scripts.calibrate --name lab_YYYYMMDD                    # from then on

The servos: an official SO-ARM101 has STS3215 at every joint and needs no option; for a joint with an STS3250 (ours:
shoulder_lift and elbow_flex), add --sts3250 JOINT .... The options are kept in the profile.

LeRobot's own calibration of both arms comes first (lerobot-calibrate; with STS3250 servos, arm_motors calibrate), and this
command copies it. At the end it writes what
the recorder and the sessions read: the profile, the hardware config of this computer and ACTIVE_PROFILE. Nothing is lost:
what a repeated part replaces is moved to the profile's replaced/. A profile that a recording was made with stays as it is;
--start-from makes a new one out of it. --dry-run prints the instructions of all parts, and runs nothing.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

from ..calibration.profile import DEFAULT_THRESHOLDS, create_profile, validate_profile
from ..so101 import JOINT_NAMES, REPO_ROOT

ROOT = "real_robot/outputs/calibration_data/profiles"
DATASETS = REPO_ROOT / "real_robot/outputs/datasets"
RECORDINGS = "recordings.txt"   # in a profile: the recordings made with it (collection.session writes it)
HARDWARE_CONFIGS = REPO_ROOT / "real_robot/configs/collection/_base"
URDF = "real_robot/assets/so101/so101_new_calib.urdf"
# The zeros' errors do not show a lack of wrist roll: 41 poses over 43 degrees of it were within the limits with zeros
# 1.5 degrees off those of 45 poses over 161 degrees. Our two calibrations have 97 and 161.
MIN_ROLL_DEG = 90.0
# Fewer pictures are not computed; the board's regions of the image are those of calibration.charuco.image_regions.
MIN_PICTURES = 12

# Our two calibrations: of the pick-and-place and of the sim-to-real experiment. Per result: the errors and the data.
OURS = {
    "wrist_intrinsics": ("0.39 px | 0.40 px", "31 of 35 | 22 of 50 pictures"),
    "top_intrinsics": ("0.40 px | 0.29 px", "31 of 35 | 40 of 41 pictures"),
    "urdf_zero": ("2.9 mm, 0.68 | 4.6 mm, 0.85", "23 | 45 poses, roll 97 | 161 deg"),
    "wrist_handeye": ("2.9 mm, 0.68 | 3.8 mm, 0.83", ""),
    "top_extrinsics": ("7.1 mm, 1.23 | 4.2 mm, 0.68", "25 | 31 poses"),
    "table_plane": ("1.8 mm, 3.7 | 0.7 mm, 2.0", "23 poses of the wrist | 12 places"),
}

BEFORE = """Before the first part:
  - Calibrate both arms with LeRobot, ids follower_arm and leader_arm: lerobot-calibrate; for a follower with STS3250 servos,
    python -m real_robot.scripts.arm_motors calibrate --port PORT --sts3250 JOINT ...
  - Fix both cameras for good, then set their focus: neither moves again.
  - Glue the board flat onto something rigid, then measure one square and one marker of it.
  - Power both arms, and close every program that uses their ports or the cameras.
In every part a window shows the camera: first click into it, then press the keys (English keyboard layout)."""

LENS = """Lens of the {camera} camera. Hold the board in front of it.
  1. Move the board until the text in the window is green.
  2. Then press SPACE, which keeps the picture.
  3. Repeat with another place and another tilt: 25 to 35 pictures, so that the board has been in the middle, along all
     four edges and in all four corners, near and far, tilted to every side.
  4. Then press q."""

ARM = """  1. The follower holds its pose: bring the leader into the same pose, until the window says ALIGNED.
  2. Then press T: from now on the follower follows the leader, slowly.
  3. Move it until the camera sees the board, hold still, then press SPACE, which keeps the pose.
  4. Repeat with other poses: {what}
  5. Take hold of the follower, then press q: its motors go off. (ESC twice gives the part up.)"""

WRIST = """Zeros of the joints, and the wrist camera on the gripper. First tape the board flat onto the table in front of the
arm; it must not move during this part. Then:
""" + ARM.format(what="""23 to 30 in all, with the board in every region of the image, from several heights,
     tilted to every side, and above all with the wrist rolled from -60 to +60 degrees: without the roll the zeros cannot
     be told apart.""")

TOP = """Overhead camera over the table. First fix the board rigidly to the gripper, its printed side toward the camera; it must not
slip during this part. Then:
""" + ARM.format(what="""23 to 30 in all, which carry the board through the whole image, at several heights, tilted
     and turned.""")

TABLE = """Table. Nothing but the board is in the image: no arm, no hands.
  1. Lay the board flat onto the table.
  2. Then press SPACE, which keeps the place.
  3. Repeat with other places: 8 to 12, all over the area in which the objects will lie.
  4. Then press q."""


class Runner:
    """Runs the scripts of this folder and talks to the operator; ``dry`` only prints, and waits for nobody."""

    def __init__(self, dry: bool):
        self.dry = dry

    def __call__(self, script: str, *args) -> int:
        command = [sys.executable, "-m", f"real_robot.scripts.{script}", *map(str, args)]
        print("  python " + " ".join(command[1:]), flush=True)
        return 0 if self.dry else subprocess.run(command, check=False).returncode

    def ready(self, text: str) -> None:
        print("\n" + text, flush=True)
        if not self.dry:
            input("Press ENTER to start.")

    def choose(self, question: str) -> str:
        return input(question + " ").strip().lower()


def require_windows() -> None:
    """Refuse an OpenCV that cannot show the camera, such as the one LeRobot brings."""
    import cv2

    try:
        cv2.namedWindow("calibration")
        cv2.destroyWindow("calibration")
    except cv2.error:
        raise SystemExit('This OpenCV shows no windows, which the calibration needs: pip uninstall -y '
                         'opencv-python-headless; pip install "opencv-python>=4.9,<4.14"') from None


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def read_yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def write_yaml(path: Path, value: dict) -> None:
    path.write_text(yaml.safe_dump(value, sort_keys=False), encoding="utf-8")


def arrays(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


# ---- the parts ---------------------------------------------------------------------------------------------------------


class Part:
    """One part of the calibration: its data, taken with the operator, and the results computed from it.

    ``after``: the parts computed from this one's results. ``later``: those of them whose data was taken through the same
    camera, which is no longer true data if that camera has moved since. ``checks``: the names of its results in the
    profile's checks.
    """

    number: int
    title: str
    lines: tuple[str, ...] = ()      # the titles of its lines in the list, if it has several
    after: tuple[int, ...] = ()
    later: tuple[int, ...] = ()
    needs: tuple[int, ...] = ()
    camera: str
    checks: tuple[str, ...]
    results: tuple[str, ...]
    instructions: str
    more = "poses"

    def __init__(self, profile: Path, run: Runner, args: argparse.Namespace):
        self.profile, self.run, self.args = profile, run, args

    def taken(self) -> bool:
        raise NotImplementedError

    def done(self) -> bool:
        return all((self.profile / result).is_file() for result in self.results)

    def pending(self) -> bool:
        """There is something to compute from the data that is there."""
        return self.taken() and not self.done()

    def data(self) -> str:
        """The data there is, in a few words."""
        raise NotImplementedError

    def lack(self) -> str | None:
        """What the data lacks, whatever the error is."""
        return None

    def capture(self, add: bool) -> bool:
        """Take the data with the operator: more of it, or all of it again. True if there is new data."""
        raise NotImplementedError

    def replaced(self) -> list[Path]:
        """What ``capture`` without ``add`` sets aside: the data."""
        raise NotImplementedError

    def follows_the_lens(self) -> bool:
        """Its data can be read again under a new lens."""
        return True

    def compute(self) -> None:
        raise NotImplementedError


class Lens(Part):
    more = "pictures"

    def __init__(self, camera: str, number: int, after: tuple[int, ...], later: tuple[int, ...], *args):
        super().__init__(*args)
        self.camera, self.number, self.after, self.later = camera, number, after, later
        name = {"top": "overhead"}.get(camera, camera)
        self.title = f"lens of the {name} camera"
        self.instructions = LENS.format(camera=name)
        self.checks, self.results = (f"{camera}_intrinsics",), (f"final/{camera}_intrinsics.json",)
        self.images = self.profile / f"raw/{camera}_intrinsics_images"

    def pictures(self, folder: Path | None = None) -> int:
        return sum(1 for _ in (folder or self.images).glob("charuco_*.png"))

    def taken(self) -> bool:
        return self.pictures() >= MIN_PICTURES

    def result(self) -> dict:
        path = self.profile / self.results[0]
        return read_json(path) if path.is_file() else {}

    def data(self) -> str:
        result, count = self.result(), self.pictures()
        if not result:
            return f"{count} pictures" if count else "-"
        regions = "".join(result.get("regions", []))
        reached = f", {regions.count('#')} of {len(regions)} regions" if regions else ""
        return f"{result.get('accepted_views', '?')} of {result.get('detected_views', count)} pictures{reached}"

    def lack(self) -> str | None:
        regions = self.result().get("regions", [])
        if "." in "".join(regions):
            return f"the board has not reached the regions of the image marked with a dot: {'  '.join(regions)}"
        return None

    def capture(self, add: bool) -> bool:
        """The first pictures go where they stay, and an interruption keeps them; all others count once they are all there."""
        new = self.images.with_name(self.images.name + "_new")
        set_aside(self.profile, [new])   # left by an interruption
        folder, there = (new, 0) if self.taken() else (self.images, self.pictures())
        limit = 20 if self.taken() and add else 35
        code = self.run("capture_charuco", "--config", self.profile / f"configs/{self.camera}.yaml", "--output", folder,
                        "--max-images", limit, *(["--resume"] if there else []))
        taken = self.pictures(folder)
        if code != 0:
            return False
        if not (self.taken() and add) and taken < MIN_PICTURES:
            print(f"  {taken} pictures are too few: at least {MIN_PICTURES}, better 25 to 35.")
            return False
        if self.taken() and add:
            if not taken:
                return False
            following = 1 + max(int(path.stem.rsplit("_", 1)[1]) for path in self.images.glob("charuco_*.png"))
            for number, path in enumerate(sorted(new.glob("charuco_*.png")), start=following):
                path.rename(self.images / f"charuco_{number:03d}.png")
            new.rmdir()
        return True

    def replaced(self) -> list[Path]:
        return [self.images]

    def swap(self) -> None:
        self.images.with_name(self.images.name + "_new").rename(self.images)

    def compute(self) -> None:
        self.run("calibrate_intrinsics", "--config", self.profile / f"configs/{self.camera}.yaml", "--images", self.images,
                 "--output", self.profile / self.results[0])


class Poses(Part):
    """A part whose data is an archive of poses of the board: raw/<name>.npz, with every capture beside it."""

    keys = ("T_base_tool", "T_camera_board", "joint_positions_deg", "capture_time_unix_s", "corners")
    name: str
    least = 23

    @property
    def samples(self) -> Path:
        return self.profile / f"raw/{self.name}.npz"

    def numbered(self, number: int | str) -> Path:
        return self.samples.with_name(f"{self.name}_{number}.npz")

    def count(self) -> int:
        return len(arrays(self.samples)["T_camera_board"])

    def taken(self) -> bool:
        return self.samples.is_file()

    def data(self) -> str:
        return f"{self.count()} poses" if self.taken() else "-"

    def take(self, output: Path, least: int) -> int:
        raise NotImplementedError

    def capture(self, add: bool) -> bool:
        new = self.numbered("new")
        set_aside(self.profile, [new])   # left by an interruption
        more = self.taken() and add
        if self.take(new, 1 if more else self.least) != 0 or not new.is_file():
            return False
        if more:
            if not self.numbered("part1").is_file():
                shutil.copyfile(self.samples, self.numbered("part1"))
            part = self.numbered(f"part{next(n for n in range(2, 1000) if not self.numbered(f'part{n}').is_file())}")
            new.rename(part)
            self.join(arrays(self.samples), arrays(part))
        elif not self.taken():
            new.rename(self.samples)
        return True

    def join(self, old: dict[str, np.ndarray], new: dict[str, np.ndarray]) -> None:
        joined = {key: np.concatenate([old[key], new[key]]) for key in self.keys if key in old and key in new}
        powered = {"powered_teleoperation": np.asarray(bool(old["powered_teleoperation"]) and bool(new["powered_teleoperation"]))
                   } if "powered_teleoperation" in old else {}
        np.savez_compressed(self.samples, **joined, **powered)
        print(f"  {len(old['T_camera_board'])} + {len(new['T_camera_board'])} in {self.samples}")

    def replaced(self) -> list[Path]:
        return [self.samples, *sorted(self.samples.parent.glob(f"{self.name}_part*.npz"))]

    def swap(self) -> None:
        self.numbered("new").rename(self.samples)

    def follow_lens(self) -> None:
        """The board's poses under the lens there is now, from their corners in the image."""
        from ..calibration.charuco import (
            CharucoSpec,
            load_config,
            load_intrinsics,
            make_board,
            pose_of_corners,
            require_section,
        )

        data = arrays(self.samples)
        if "corners" not in data:
            return
        board = make_board(CharucoSpec.from_config(
            require_section(load_config(self.profile / f"configs/{self.camera}.yaml"), "charuco")))
        lens = load_intrinsics(self.profile / f"final/{self.camera}_intrinsics.json")
        poses = np.asarray([pose_of_corners(corners, board, *lens) for corners in data["corners"]])
        if not np.allclose(poses, data["T_camera_board"], rtol=0.0, atol=1e-12):
            np.savez_compressed(self.samples, **{**data, "T_camera_board": poses})

    def follows_the_lens(self) -> bool:
        """Only if the corners in the image were kept (an older version of this command did not)."""
        return not self.taken() or "corners" in arrays(self.samples)

    def arm(self, output: Path, least: int) -> int:
        return self.run("capture_handeye_samples", "--config", self.profile / f"configs/{self.camera}.yaml",
                        "--intrinsics", self.profile / f"final/{self.camera}_intrinsics.json", "--output", output,
                        "--min-samples", least, "--teleoperate", "--max-align-error-deg", 20,
                        *(["--min-voltage", self.args.min_voltage] if self.args.min_voltage else []))


class WristCamera(Poses):
    number, title, needs, after = 3, "zeros of the joints, and wrist camera on the gripper", (1,), (4, 5)
    lines = ("zeros of the joints", "wrist camera on the gripper")
    camera, name = "wrist", "wrist_handeye_samples"
    checks = ("urdf_zero", "wrist_handeye")
    results = ("final/urdf_zero_calibration.json", "final/wrist_handeye.json")
    instructions = WRIST
    take = Poses.arm

    def roll(self) -> float:
        """The range of the wrist roll over the poses, in degrees."""
        return float(np.ptp(arrays(self.samples)["joint_positions_deg"][:, JOINT_NAMES.index("wrist_roll")]))

    def data(self) -> str:
        if not self.taken():
            return "-"
        path, count = self.profile / self.results[0], self.count()
        used = read_json(path).get("samples", count) if path.is_file() else count
        return (f"{count}" if used == count else f"{used} of {count}") + f" poses, roll {self.roll():.0f} deg"

    def lack(self) -> str | None:
        if self.taken() and self.roll() < self.args.min_roll_deg:
            return (f"the wrist rolled over {self.roll():.0f} degrees only, and the zeros need {self.args.min_roll_deg:.0f}: "
                    "poses with more roll")
        return None

    def pending(self) -> bool:
        zeros = self.profile / self.results[0]
        return super().pending() and not self.lack() and (not zeros.is_file() or zeros_within_limits(zeros))

    def compute(self) -> None:
        zeros, handeye = (self.profile / result for result in self.results)
        self.follow_lens()
        if not zeros.is_file():
            print("  the zeros are computed, which takes a minute or two")
            self.run("calibrate_urdf_zero", "--samples", self.samples, "--config", self.profile / "configs/wrist.yaml",
                     "--output", zeros)
        if zeros.is_file() and zeros_within_limits(zeros):
            set_joint_zeros(self.profile, [float(x) for x in read_json(zeros)["joint_zero_offsets_deg"]])
            if not handeye.is_file():
                self.run("solve_handeye", "--samples", self.samples, "--config", self.profile / "configs/wrist.yaml",
                         "--mode", "eye_in_hand", "--method", "PARK", "--output", handeye)


class OverheadCamera(Poses):
    number, title, needs, after, later = 4, "overhead camera over the table", (2, 3), (5,), (5,)
    camera, name = "top", "top_handeye_samples"
    checks, results = ("top_extrinsics",), ("final/top_extrinsics.json",)
    instructions = TOP
    take = Poses.arm

    def compute(self) -> None:
        self.follow_lens()
        self.run("solve_handeye", "--samples", self.samples, "--config", self.profile / "configs/top.yaml",
                 "--mode", "eye_to_hand", "--method", "PARK", "--output", self.profile / self.results[0])


class Table(Poses):
    number, title, needs = 5, "table", (2, 4)
    camera, name, least = "top", "table_samples", 8
    checks, results = ("table_plane",), ("final/table_plane.json",)
    instructions = TABLE
    more = "places"

    def data(self) -> str:
        if self.taken():
            return f"{self.count()} places"
        path = self.profile / self.results[0]
        return f"{read_json(path).get('samples')} (not kept)" if path.is_file() else "-"

    def take(self, output: Path, least: int) -> int:
        return self.run("capture_table_samples", "--config", self.profile / "configs/top.yaml",
                        "--intrinsics", self.profile / "final/top_intrinsics.json", "--output", output,
                        "--min-samples", least, "--max-samples", 12)

    def compute(self) -> None:
        self.follow_lens()
        self.run("calibrate_table_plane", "--samples", self.samples, "--config", self.profile / "configs/top.yaml",
                 "--extrinsics", self.profile / "final/top_extrinsics.json", "--output", self.profile / self.results[0])


def zeros_within_limits(result: Path) -> bool:
    """The zeros' errors, on poses left out of their fit."""
    found = read_json(result)
    return (found["held_out_translation_rmse_mm"] / 1000.0 <= DEFAULT_THRESHOLDS["urdf_zero_held_out_translation_rmse_m"]
            and found["held_out_rotation_rmse_deg"] <= DEFAULT_THRESHOLDS["urdf_zero_held_out_rotation_rmse_deg"])


def set_joint_zeros(profile: Path, offsets: list[float]) -> None:
    """The joint zeros, in both camera configs, which are solved with them."""
    for camera in ("top", "wrist"):
        path = profile / f"configs/{camera}.yaml"
        config = read_yaml(path)
        there = [float(x) for x in config["robot"]["joint_zero_offsets_deg"]]
        if all(math.isclose(a, b, abs_tol=0.01) for a, b in zip(there, offsets, strict=True)):
            continue   # the file stays as it is: the demonstrations carry its fingerprint
        config["robot"]["joint_zero_offsets_deg"] = offsets
        write_yaml(path, config)


def set_aside(profile: Path, paths: list[Path]) -> None:
    """Move what a repeated part replaces into the profile's replaced/<number>/."""
    number = 1 + max((int(path.name) for path in (profile / "replaced").glob("*") if path.name.isdecimal()), default=0)
    for path in paths:
        if path.exists():
            target = profile / f"replaced/{number}" / path.relative_to(profile)
            target.parent.mkdir(parents=True, exist_ok=True)
            path.rename(target)


# ---- the arms and the profile --------------------------------------------------------------------------------------------


def lerobot_calibrations() -> Path:
    """The folder LeRobot keeps the calibration of its arms in."""
    try:
        from lerobot.utils.constants import HF_LEROBOT_CALIBRATION
    except ImportError:
        hub = os.environ.get("HF_HOME") or Path.home() / ".cache/huggingface"
        home = os.environ.get("HF_LEROBOT_HOME") or Path(hub) / "lerobot"
        return Path(os.environ.get("HF_LEROBOT_CALIBRATION") or Path(home) / "calibration").expanduser()
    return Path(HF_LEROBOT_CALIBRATION)


def motor_calibration(kind: str, name: str) -> list[Path]:
    """LeRobot's calibrations of one arm on this computer."""
    return sorted(lerobot_calibrations().glob(f"{kind}/*/{name}.json"))


def copy_motor_calibration(profile: Path, kind: str, name: str) -> None:
    """LeRobot's calibration of one arm, into the profile; refused if it is no longer the one the profile was made with."""
    copy, found = profile / f"motor/{name}.json", motor_calibration(kind, name)
    if copy.is_file():
        if found and all(read_json(path) != read_json(copy) for path in found):
            raise SystemExit(
                f"LeRobot's calibration of {name} is no longer the one of this profile ({copy}): the arm was calibrated again. "
                f"If only that, put the old one back (python -m real_robot.scripts.arm_motors restore --name {profile.name}"
                f"{' --arm leader' if kind == 'teleoperators' else ''}). If a servo was changed, it needs a new profile: "
                f"--name NEW --start-from {profile.name} keeps the lenses.")
        return
    if len(found) != 1:
        raise SystemExit(f"LeRobot has {len(found)} calibrations of {name} under {lerobot_calibrations()}: first calibrate "
                         f"the arm with the id {name} (lerobot-calibrate; with STS3250 servos, python -m "
                         f"real_robot.scripts.arm_motors calibrate), or copy its file to {copy}.")
    copy.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(found[0], copy)


def recordings_with(profile: Path, datasets: Path) -> list[str]:
    """The recordings made with this profile: a changed one would no longer fit them."""
    found = {contract.parent.name for contract in datasets.rglob("collection_contract.json")
             if Path(str(read_json(contract).get("calibration_profile"))).name == profile.name}
    if (profile / RECORDINGS).is_file():   # wherever they are
        found |= {Path(line).name for line in (profile / RECORDINGS).read_text(encoding="utf-8").splitlines() if line.strip()}
    return sorted(found)


def motor_models(args: argparse.Namespace) -> dict[str, str]:
    return {name: "sts3250" if name in args.sts3250 else "sts3215" for name in JOINT_NAMES}


def new_profile(profile: Path, args: argparse.Namespace) -> None:
    needed = {"--follower-port": args.follower_port, "--leader-port": args.leader_port, "--top-camera": args.top_camera,
              "--wrist-camera": args.wrist_camera, "--square-mm": args.square_mm, "--marker-mm": args.marker_mm}
    missing = [name for name, value in needed.items() if value is None]
    if missing:
        raise SystemExit(f"{profile} is new: it needs {' '.join(missing)}")
    if args.top_camera == args.wrist_camera:
        raise SystemExit("--top-camera and --wrist-camera are two cameras")
    if not 0 < args.marker_mm < args.square_mm:
        raise SystemExit("--marker-mm is smaller than --square-mm")
    create_profile(profile, profile_id=profile.name, follower_port=args.follower_port, leader_port=args.leader_port,
                   follower_id=args.follower_id, leader_id=args.leader_id, top_camera=args.top_camera,
                   wrist_camera=args.wrist_camera, width=args.width, height=args.height, squares_x=args.squares,
                   squares_y=args.squares, square_length_m=args.square_mm / 1000.0,
                   marker_length_m=args.marker_mm / 1000.0, dictionary=args.dictionary, min_corners=18, urdf_path=URDF)


def copy_profile(source: Path, profile: Path, args: argparse.Namespace) -> None:
    """A new profile with the data and results of another; without those of the arm if it was calibrated again since."""
    if not (source / "profile.yaml").is_file():
        raise SystemExit(f"--start-from: there is no profile {source}")
    final, profile = profile, profile.with_name(profile.name + ".part")   # it has its name once it is complete
    if profile.exists():
        shutil.rmtree(profile)
    shutil.copytree(source, profile, ignore=shutil.ignore_patterns("replaced", "diagnostics", "motor", "README.md", RECORDINGS,
                                                                   "quality_report.json", "*_new", "*_new.npz"))
    manifest = read_yaml(profile / "profile.yaml")
    manifest.update(profile_id=final.name, created_utc=datetime.now(timezone.utc).isoformat(), started_from=source.name)
    write_yaml(profile / "profile.yaml", manifest)
    changed = False
    for kind, name in (("robots", args.follower_id), ("teleoperators", args.leader_id)):
        there, found = source / f"motor/{name}.json", motor_calibration(kind, name)
        if found and (not there.is_file() or all(read_json(path) != read_json(there) for path in found)):
            changed = changed or name == args.follower_id
        elif there.is_file():
            (profile / "motor").mkdir(exist_ok=True)
            shutil.copyfile(there, profile / f"motor/{name}.json")
    if changed:
        print("The follower was calibrated again with LeRobot since: parts 3, 4 and 5 have to be taken again.")
        for pattern in ("raw/wrist_handeye_samples*.npz", "raw/top_handeye_samples*.npz", "raw/table_samples*.npz",
                        "final/urdf_zero_calibration.json", "final/wrist_handeye.json", "final/top_extrinsics.json",
                        "final/table_plane.json"):
            for path in profile.glob(pattern):
                path.unlink()
        set_joint_zeros(profile, [0.0] * (len(JOINT_NAMES) - 1))
    profile.rename(final)


def apply_options(profile: Path, args: argparse.Namespace) -> None:
    """The options given for a profile that is there: ports, cameras and servos may have changed, the board may not."""
    manifest = read_yaml(profile / "profile.yaml")
    for option, key in (("square_mm", "square_length_m"), ("marker_mm", "marker_length_m")):
        value = getattr(args, option)
        if value is not None and not math.isclose(value / 1000.0, manifest["charuco"][key], abs_tol=1e-9):
            raise SystemExit(f"--{option.replace('_', '-')}: the profile was made with {manifest['charuco'][key] * 1000:.2f} mm; "
                             "another board needs a new profile")
    hardware = manifest["hardware"]
    configs = {camera: read_yaml(profile / f"configs/{camera}.yaml") for camera in ("top", "wrist")}
    before = json.dumps([manifest, configs], sort_keys=True, default=str)
    for arm, value in (("follower", args.follower_port), ("leader", args.leader_port)):
        if value is not None:
            hardware[arm]["port"] = value
            for config in configs.values():
                config["robot"]["port" if arm == "follower" else "leader_port"] = value
    for camera, value in (("top", args.top_camera), ("wrist", args.wrist_camera)):
        if value is not None:
            hardware[f"{camera}_camera"]["device"] = value
            configs[camera]["camera"]["device"] = value
    if hardware["top_camera"]["device"] == hardware["wrist_camera"]["device"]:
        raise SystemExit("--top-camera and --wrist-camera would be the same camera: give both.")
    if args.sts3250:   # LeRobot connects to other models than STS3215 only if they are declared
        for config in configs.values():
            config["robot"]["motor_models"] = motor_models(args)
    for option in ("min_voltage", "min_roll_deg"):
        if getattr(args, option) is not None:
            manifest.setdefault("options", {})[option] = getattr(args, option)
    if json.dumps([manifest, configs], sort_keys=True, default=str) != before:
        write_yaml(profile / "profile.yaml", manifest)
        for camera, config in configs.items():
            write_yaml(profile / f"configs/{camera}.yaml", config)


def servos(profile: Path) -> str:
    """The follower's servos, beside the official arm's."""
    models = read_yaml(profile / "configs/wrist.yaml")["robot"].get("motor_models") or {}
    other = [name for name in JOINT_NAMES if models.get(name, "sts3215") != "sts3215"]
    if not other:
        return (f"Servos{'' if models else ', none declared'}: STS3215 at every joint, as in the official SO-ARM101.\n"
                "        (For a joint with an STS3250, as ours at shoulder_lift and elbow_flex: --sts3250 JOINT ...)")
    return (f"Servos: {models[other[0]].upper()} at {' and '.join(other)}, STS3215 at the other joints (the official "
            "SO-ARM101: STS3215 at every joint).")


# ---- what the recorder and the sessions read -------------------------------------------------------------------------------


def config_values(old: dict, new: dict) -> list[tuple[str, object, object]]:
    """What a session and the recorder take from a hardware config, in two of them."""
    def values(config: dict) -> dict[str, object]:
        robot, teleop = config["lerobot"]["robot"], config["lerobot"].get("teleop") or {}
        cameras = robot.get("cameras") or {}
        return {"follower's port": robot.get("port"), "leader's port": teleop.get("port"),
                "follower's calibration_dir": robot.get("calibration_dir"),
                "leader's calibration_dir": teleop.get("calibration_dir"),
                "follower's id": robot.get("id"), "leader's id": teleop.get("id"),
                "overhead camera": (cameras.get("top") or {}).get("index_or_path"),
                "wrist camera": (cameras.get("wrist") or {}).get("index_or_path"),
                "servos": {name: model for name, model in (robot.get("motor_models") or {}).items() if model != "sts3215"}}

    before, after = values(old), values(new)
    return [(name, before[name], after[name]) for name in after]


def write_hardware_config(profile: Path, args: argparse.Namespace, run: Runner) -> None:
    """The ports, motors and cameras of this computer: so101_dual_camera_<COMPUTERNAME>.yaml."""
    computer = os.environ.get("COMPUTERNAME") or platform.node()
    path = Path(args.hardware_configs) / f"so101_dual_camera_{computer.lower()}.yaml"
    motor = (profile / "motor").resolve()
    if motor.is_relative_to(REPO_ROOT):
        motor = motor.relative_to(REPO_ROOT)
    robot = read_yaml(profile / "configs/wrist.yaml")["robot"]
    hardware = read_yaml(profile / "profile.yaml")["hardware"]
    ports = {"port": args.follower_port or robot["port"], "leader_port": args.leader_port or robot["leader_port"]}
    devices = {name: hardware[f"{name}_camera"]["device"] if given is None else given
               for name, given in (("top", args.top_camera), ("wrist", args.wrist_camera))}

    def camera(name: str) -> dict:
        found = hardware[f"{name}_camera"]
        return {"type": "opencv", "width": found["width"], "height": found["height"], "fps": 10, "fourcc": "MJPG",
                "warmup_s": 5, "index_or_path": devices[name]}

    config = {
        "schema_version": 1,
        "extends": "so101_dual_camera.yaml",
        "lerobot": {
            "robot": {
                "type": "so101_follower", "port": ports["port"], "id": robot["id"],
                "calibration_dir": motor.as_posix(), "use_degrees": True, "max_relative_target": None,
                "motor_models": robot.get("motor_models") or motor_models(argparse.Namespace(sts3250=[])),
                "cameras": {"top": camera("top"), "wrist": camera("wrist")},
            },
            "teleop": {"type": "so101_leader", "port": ports["leader_port"], "id": robot["leader_id"],
                       "calibration_dir": motor.as_posix()},
        },
    }
    if path.is_file():
        differences = [f"{name}: {old} there, {new} here"
                       for name, old, new in config_values(read_yaml(path), config) if old != new]
        print(f"  hardware config of this computer: {path}, which was there"
              + (", and differs from this calibration:\n    " + "\n    ".join(differences) if differences else ""))
        if not differences or run.choose("    y writes it anew (the old one is kept beside it, as .old), ENTER leaves it:") != "y":
            return
        path.replace(path.with_name(path.name + ".old"))
    text = yaml.safe_dump(config, sort_keys=False)
    path.write_text(f"# The ports, motors and cameras of this computer, written by real_robot.scripts.calibrate.\n{text}",
                    encoding="utf-8")
    print(f"  hardware config of this computer: {path}")


def write_active_profile(profile: Path) -> None:
    """ACTIVE_PROFILE names the profile the policy was trained under; the first profile becomes it."""
    pointer, value = profile.parent.parent / "ACTIVE_PROFILE", f"{profile.parent.name}/{profile.name}"
    active = pointer.read_text(encoding="utf-8").strip() if pointer.is_file() else None
    if active is None:
        pointer.write_text(value + "\n", encoding="utf-8")
    elif active != value:
        print(f"  ACTIVE_PROFILE stays {active}: write {value} into it, here and on the inference computer, once the policy is "
              "trained under this profile")
        return
    print(f"  ACTIVE_PROFILE: {value}")


# ---- the list, the choice, the work ----------------------------------------------------------------------------------------


class Calibration:
    def __init__(self, args: argparse.Namespace, run: Runner):
        self.args, self.run = args, run
        self.profile = Path(args.root) / args.name
        self.parts: dict[int, Part] = {}
        for part in (Lens("wrist", 1, (3, 4, 5), (3,), self.profile, run, args),
                     Lens("top", 2, (4, 5), (4, 5), self.profile, run, args),
                     WristCamera(self.profile, run, args), OverheadCamera(self.profile, run, args),
                     Table(self.profile, run, args)):
            self.parts[part.number] = part
        self.recordings: list[str] = []

    def open(self) -> None:
        """The profile: made, copied from another, or the one there is."""
        there = (self.profile / "profile.yaml").is_file()
        if there and self.args.start_from:
            print(f"{self.profile.name} is there already: --start-from is left out.")
        self.remember_ids(self.profile if there else Path(self.args.root) / self.args.start_from if self.args.start_from else None)
        if not there and self.args.start_from:
            copy_profile(Path(self.args.root) / self.args.start_from, self.profile, self.args)
        elif not there:
            new_profile(self.profile, self.args)
            print(BEFORE)
        self.recordings = recordings_with(self.profile, Path(self.args.datasets))
        if not self.recordings:
            apply_options(self.profile, self.args)
        kept = read_yaml(self.profile / "profile.yaml").get("options") or {}
        self.args.min_voltage = self.args.min_voltage or kept.get("min_voltage")
        self.args.min_roll_deg = self.args.min_roll_deg or kept.get("min_roll_deg") or MIN_ROLL_DEG
        copy_motor_calibration(self.profile, "robots", self.args.follower_id)
        copy_motor_calibration(self.profile, "teleoperators", self.args.leader_id)

    def remember_ids(self, profile: Path | None) -> None:
        """The arms' ids: as given, else the profile's, else LeRobot's usual ones."""
        hardware = read_yaml(profile / "profile.yaml")["hardware"] if profile and (profile / "profile.yaml").is_file() else {}
        for arm in ("follower", "leader"):
            kept = (hardware.get(arm) or {}).get("id")
            given = getattr(self.args, f"{arm}_id")
            if given and kept and given != kept:
                raise SystemExit(f"--{arm}-id: the profile's {arm} is {kept}")
            setattr(self.args, f"{arm}_id", given or kept or f"{arm}_arm")

    def checks(self) -> dict[str, dict]:
        return {check["name"]: check for check in validate_profile(self.profile)["checks"]}

    def state(self, part: Part, name: str, checks: dict[str, dict]) -> str:
        if name not in checks:
            return "taken" if part.taken() else "not yet"
        if checks[name]["status"] != "pass":
            return "ABOVE"
        return "MORE" if part.lack() else "ok"

    def lacking(self, part: Part, checks: dict[str, dict]) -> str | None:
        """Why a part is not yet as it should be."""
        failed = [checks[name] for name in part.checks if name in checks and checks[name]["status"] != "pass"]
        if any(value > limit for check in failed
               for value, limit in zip(check["measured"].values(), check["limits"].values(), strict=True)):
            return "it is above its limit" + (f", and {part.lack()}" if part.lack() else "")
        return part.lack() or "; ".join(message for check in failed for message in check["messages"]) or None

    def show(self) -> None:
        """The list: every part's state, error and data, with the limit, and ours in the line below."""
        checks = self.checks()
        arms = " and ".join(path.stem for path in sorted((self.profile / "motor").glob("*.json")))
        print(f"\nCalibration {self.profile.name}\nArms: {arms}, calibrated with LeRobot.\n{servos(self.profile)}\n")
        print(f"    {'part':31}{'state':9}{'error (limit)':40}data")
        print(f"    {'':31}{'ours':9}{'pick-and-place | sim-to-real':40}pick-and-place | sim-to-real")
        for part in self.parts.values():
            for line, name in enumerate(part.checks):
                number = f"{part.number:2}  " if line == 0 else "    "
                title = part.lines[line] if part.lines else part.title
                error, limit = figures(checks.get(name), name)
                data = part.data() if line == 0 else ""
                print(f"{number}{title:31}{self.state(part, name, checks):9}{f'{error} ({limit})':40}{data}".rstrip())
                print(f"    {'':31}{'ours':9}{OURS[name][0]:40}{OURS[name][1]}".rstrip())
        print()
        for part in self.parts.values():
            lacking = self.lacking(part, checks)
            if lacking:
                print(f"Part {part.number}: {lacking}.\n"
                      f"        +{part.number} adds {part.more}, {part.number} takes them all again.")
        if self.recordings:
            print(f"Recordings were made with this calibration ({', '.join(self.recordings)}), so it stays as it is.\n"
                  f"        To change a part, make a copy: --name NEW --start-from {self.profile.name}")

    def next_part(self) -> Part | None:
        return next((part for part in self.parts.values() if not part.done()), None)

    def blocked(self, part: Part) -> str | None:
        """The parts that come before this one."""
        missing = [str(number) for number in part.needs if not self.parts[number].done()]
        if not missing:
            return None
        return f"Part {part.number} is computed with part {' and '.join(missing)}: do {'that' if len(missing) == 1 else 'those'} first."

    def ask(self) -> str:
        following = self.next_part()
        if self.recordings or following is None:
            go = "finishes: it writes what the recorder and the sessions read"
        elif following.taken():   # computed, and not accepted: more data is what helps
            go = f"adds {following.more} to part {following.number}"
        else:
            go = f"goes on with part {following.number}, {following.title}"
        print(f"ENTER  {go}")
        if not self.recordings:
            print("1-5    takes that part again, from the beginning (its old data is moved to replaced/)\n"
                  "+1-+5  adds data to that part, then computes it from all of it\n"
                  "q      ends; the same command goes on from here")
        return self.run.choose("Your choice:")

    def change(self, part: Part, add: bool) -> None:
        """Take a part's data with the operator, then compute the part and all that depends on it."""
        reason = self.blocked(part)
        if reason:
            print(reason)
            return
        if add and not part.taken() and part.done():
            print(f"The data of part {part.number} was not kept (an older version of this command): {part.number} takes it again.")
            return
        again = part.taken() and not add
        later = [self.parts[n] for n in part.later if self.parts[n].taken()]
        numbers = " and ".join(str(p.number) for p in later)
        gone: list[Part] = []
        if again and later:
            camera = {"top": "overhead"}.get(part.camera, part.camera)
            answer = self.run.choose(f"Has the {camera} camera been moved or refocused since part {numbers}? Then its data is no "
                                     "longer true and has to be taken again too.\n[ENTER: yes / n: no, the camera is as it was]")
            gone = [] if answer == "n" else later
        if isinstance(part, Lens) and not gone:
            gone = [p for p in later if not p.follows_the_lens()]
            if gone and self.run.choose("The data of part " + " and ".join(str(p.number) for p in gone) + " was taken by an older "
                                        "version of this command and cannot follow a new lens: it has to be taken again.\n"
                                        "[y: go on / ENTER: leave it]") != "y":
                return
        self.run.ready(part.instructions)
        if not part.capture(add):
            print("Nothing was changed.")
            return
        old = [self.profile / result for number in (part.number, *part.after) for result in self.parts[number].results]
        for other in gone:
            old += other.replaced()
        set_aside(self.profile, old + (part.replaced() if again else []))
        if again:
            part.swap()
        self.compute()

    def compute(self) -> None:
        """Every result that is missing and whose data is there, in order."""
        for part in self.parts.values():
            if part.pending() and self.blocked(part) is None:
                print(f"\nComputing part {part.number}, {part.title}")
                part.compute()

    def finish(self) -> bool:
        """Write what the recorder and the sessions read; False if something is still missing."""
        report = validate_profile(self.profile)
        if report["status"] == "incomplete":
            print(f"The calibration is not complete: {', '.join(report['missing_artifacts'])} missing.")
            return False
        path = self.profile / "quality_report.json"
        if not self.recordings or not path.is_file():
            path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print("\nWhat the recorder and the sessions read:")
        write_hardware_config(self.profile, self.args, self.run)
        write_active_profile(self.profile)
        print(f"The calibration is complete: {self.profile} (status {report['status']})")
        return True


def calibrate(args: argparse.Namespace, run: Runner) -> Path:
    calibration = Calibration(args, run)
    if run.dry:
        print(BEFORE)
        for part in calibration.parts.values():
            run.ready(f"Part {part.number}. {part.instructions}")
        return calibration.profile
    calibration.open()
    if not calibration.recordings:
        calibration.compute()
    while True:
        calibration.show()
        answer = calibration.ask()
        following = calibration.next_part()
        if answer == "q":
            return calibration.profile
        parts = {str(number): part for number, part in calibration.parts.items()}
        number = answer.replace("+", "").strip()
        if answer == "" and (following is None or calibration.recordings):
            if calibration.finish():
                return calibration.profile
            if calibration.recordings or run.choose("ENTER goes back to the list:") == "q":
                return calibration.profile
        elif answer == "":
            calibration.change(following, add=following.taken())
        elif calibration.recordings:
            print("This calibration stays as it is (above).")
        elif number in parts:
            calibration.change(parts[number], "+" in answer)
        else:
            print(f"{answer!r} is none of the choices.")


def figures(check: dict | None, name: str) -> tuple[str, str]:
    """A result's errors, and their limits: what validate_profile measured and allows."""
    limits = DEFAULT_THRESHOLDS
    allowed = {
        "wrist_intrinsics": [limits["intrinsics_mean_reprojection_error_px"]],
        "urdf_zero": [limits["urdf_zero_held_out_translation_rmse_m"], limits["urdf_zero_held_out_rotation_rmse_deg"]],
        "wrist_handeye": [limits["handeye_translation_rmse_m"], limits["handeye_rotation_rmse_deg"]],
        "table_plane": [limits["table_plane_rmse_m"], limits["table_plane_max_abs_m"]],
    }
    allowed["top_intrinsics"], allowed["top_extrinsics"] = allowed["wrist_intrinsics"], allowed["wrist_handeye"]
    values = list(check["limits"].values()) if check else allowed[name]
    measured = list(check["measured"].values()) if check else None

    def text(numbers: list[float], digits: int) -> str:
        if name.endswith("intrinsics"):
            return f"{numbers[0]:.2f} px"
        if name == "table_plane":
            return f"{numbers[0] * 1000:.{digits}f} mm, at most {numbers[1] * 1000:.{digits}f}"
        return f"{numbers[0] * 1000:.{digits}f} mm, {numbers[1]:.{2 * digits}f} deg"

    return (text(measured, 1) if measured else "-"), text(values, 0)


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", required=True, help="the profile's name, such as lab_20261130")
    p.add_argument("--follower-port", help="lerobot-find-port finds it (the first time, and when it has changed)")
    p.add_argument("--leader-port")
    p.add_argument("--top-camera", type=int, help="the index that lerobot-find-cameras opencv shows")
    p.add_argument("--wrist-camera", type=int)
    p.add_argument("--square-mm", type=float, help="a square of the printed board, as measured")
    p.add_argument("--marker-mm", type=float, help="a marker of the printed board, as measured")
    p.add_argument("--sts3250", nargs="*", default=[], choices=JOINT_NAMES, metavar="JOINT",
                   help="the joints with an STS3250 servo; none in an official SO-ARM101, which has STS3215 everywhere")
    p.add_argument("--min-voltage", type=float,
                   help="the follower is released below this supply voltage (default: 5/6 of the one it starts with)")
    p.add_argument("--start-from", metavar="PROFILE", help="make the new profile out of this one")
    p.add_argument("--min-roll-deg", type=float, help=f"the wrist roll that the zeros need (default: {MIN_ROLL_DEG:.0f})")
    p.add_argument("--follower-id", help="the id given to lerobot-calibrate (default: follower_arm)")
    p.add_argument("--leader-id", help="the same of the leader (default: leader_arm)")
    p.add_argument("--squares", type=int, default=8, help="squares of the board in each direction")
    p.add_argument("--dictionary", default="DICT_4X4_50")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--root", default=ROOT, help="the folder of the profiles")
    p.add_argument("--datasets", default=str(DATASETS), help=argparse.SUPPRESS)
    p.add_argument("--hardware-configs", default=str(HARDWARE_CONFIGS), help=argparse.SUPPRESS)
    p.add_argument("--dry-run", action="store_true", help="print the instructions of all parts, run nothing")
    return p


def main() -> None:
    args = parser().parse_args()
    if not args.dry_run:
        require_windows()
    calibrate(args, Runner(args.dry_run))


if __name__ == "__main__":
    main()
