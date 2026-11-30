"""What the motors of an arm hold, and LeRobot's two commands for a follower with STS3250 servos.

Every motor keeps the zero and the range that LeRobot's calibration gave it, and every angle read from the arm depends on
them. The profile has a copy; the calibration, the recorder and the sessions refuse an arm whose motors hold something else.

    python -m real_robot.scripts.arm_motors check       # compares them with the active profile; writes nothing
    python -m real_robot.scripts.arm_motors restore     # writes the profile's back into the motors, if you agree

The port and the servos are those of the profile; --port and --sts3250 give others. --arm leader is the leader's.

LeRobot's own lerobot-setup-motors and lerobot-calibrate refuse a follower with other servos than STS3215. These two run the
same for one with STS3250 servos, which they name:

    python -m real_robot.scripts.arm_motors setup --port COM5 --sts3250 shoulder_lift elbow_flex
    python -m real_robot.scripts.arm_motors calibrate --port COM5 --sts3250 shoulder_lift elbow_flex
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path
from typing import Any

from ..openvla_oft.deploy.robot_io import (
    CALIBRATION_DATA,
    REGISTER_FIELDS,
    active_calibration_dir,
    calibration_in_motors,
    calibration_mismatches,
    frozen_calibration,
    install_declared_motor_bus,
    other_arm,
)
from ..so101 import JOINT_NAMES, load_yaml
from .calibrate import motor_calibration

STOCK = dict.fromkeys(JOINT_NAMES, "sts3215")
WRITE_ATTEMPTS = 5


def with_sts3250(names: list[str]) -> dict[str, str]:
    return {name: "sts3250" if name in names else model for name, model in STOCK.items()}


def make_arm(arm: str, port: str, robot_id: str, models: dict[str, str], calibration_dir: Path | None) -> Any:
    """LeRobot's follower or leader with the servos declared, not connected; None: LeRobot's own folder."""
    if arm == "leader":
        from lerobot.teleoperators.so_leader import SO101Leader, SO101LeaderConfig

        made = SO101Leader(SO101LeaderConfig(port=port, id=robot_id, calibration_dir=calibration_dir, use_degrees=True))
    else:
        from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

        made = SO101Follower(SO101FollowerConfig(port=port, id=robot_id, calibration_dir=calibration_dir, cameras={},
                                                 use_degrees=True))
    install_declared_motor_bus(made, models)
    return made


def close(arm: Any, release: bool) -> None:
    """Give the port back; ``release`` turns the motors off first, otherwise they stay as they are."""
    if arm.bus.is_connected:
        try:
            arm.bus.disconnect(release)
        except ConnectionError as error:
            print(f"The motors could not be turned off: {error}")


def connect(arm: Any) -> None:
    """Connect, or say why not; LeRobot compares the motors' models with the declared ones."""
    try:
        arm.bus.connect()
    except (ConnectionError, RuntimeError) as error:
        close(arm, release=False)
        raise SystemExit(str(error).strip()) from None


def put_back_in_lerobot(kind: str, robot_id: str, source: Path) -> None:
    """LeRobot's own file of the arm, which the menu of calibrate compares with the profile's."""
    for path in motor_calibration(kind, robot_id):
        if json.loads(path.read_text(encoding="utf-8")) != json.loads(source.read_text(encoding="utf-8")):
            path.replace(path.with_name(path.name + ".old"))
            shutil.copyfile(source, path)
            print(f"LeRobot's file of {robot_id} is the profile's again (the other is beside it, as .old): {path}")


def compare(args: argparse.Namespace) -> int:
    """``check`` and ``restore``: 0 if the motors hold the profile's calibration in the end."""
    motor_dir = active_calibration_dir() if args.name is None else (CALIBRATION_DATA / "profiles" / args.name / "motor").resolve()
    if not (motor_dir.parent / "configs/wrist.yaml").is_file():
        raise SystemExit(f"There is no profile {motor_dir.parent}")
    config = load_yaml(motor_dir.parent / "configs/wrist.yaml")["robot"]
    key = "" if args.arm == "follower" else "leader_"
    robot_id = str(config[f"{key}id"])
    models = with_sts3250(args.sts3250) if args.sts3250 else (config.get("motor_models") or STOCK) if not key else STOCK
    frozen, profile = frozen_calibration(motor_dir, robot_id), motor_dir.parent.name
    arm = make_arm(args.arm, args.port or str(config[f"{key}port"]), robot_id, models, motor_dir)
    written = False
    connect(arm)
    try:
        found = calibration_in_motors(arm.bus)
        problems = calibration_mismatches(found, frozen, REGISTER_FIELDS)
        if not problems:
            print(f"The motors on {arm.bus.port} hold the calibration that {profile} has of {robot_id}.")
            return 0
        other = other_arm(found, motor_dir, robot_id)
        if other is not None:
            print(f"The arm on {arm.bus.port} is {other}, not {robot_id}: the two ports are swapped. Nothing was written.")
            return 1
        print(f"The motors on {arm.bus.port} do not hold the calibration that {profile} has of {robot_id}:\n- "
              + "\n- ".join(problems))
        if args.command == "check":
            return 1
        print("Writing it back is right if the arm was only calibrated again. If a servo was changed, or its horn came off, "
              "calibrate anew instead (docs/REAL_ROBOT.md, 3.5).\nThe arm goes limp: hold it.")
        if input("y writes the profile's values into the motors, ENTER leaves them: ").strip().lower() != "y":
            print("Nothing was written.")
            return 1
        written = True
        arm.bus.disable_torque()   # the motors do not take them while they are on
        for attempt in range(1, WRITE_ATTEMPTS + 1):
            try:
                arm.bus.write_calibration(arm.calibration)
                break
            except ConnectionError as error:   # a packet was lost
                if attempt == WRITE_ATTEMPTS:
                    print(f"The motors did not take all of them ({error}). Run the command again.")
                    return 1
                time.sleep(0.05)
        left = calibration_mismatches(calibration_in_motors(arm.bus), frozen, REGISTER_FIELDS)
        if left:
            print("The motors still differ. Run the command again:\n- " + "\n- ".join(left))
            return 1
        print("The motors hold it now.")
        put_back_in_lerobot("teleoperators" if key else "robots", robot_id, motor_dir / f"{robot_id}.json")
        return 0
    finally:
        close(arm, release=written)   # a check leaves the motors as they are


def lerobot_command(args: argparse.Namespace) -> int:
    """``setup`` (the motors' ids) and ``calibrate``, LeRobot's own, with the STS3250 servos declared."""
    arm = make_arm("follower", args.port, args.id, with_sts3250(args.sts3250), None)
    done = False
    try:
        if args.command == "setup":
            arm.setup_motors()   # one motor is attached: no packet may go to the others
        else:
            connect(arm)
            arm.bus.disable_torque()
            arm.bus.configure_motors()   # as lerobot-calibrate does before
            arm.calibrate()
            done = True
        return 0
    finally:
        close(arm, release=done)


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = p.add_subparsers(dest="command", required=True)
    for name, text in (("check", "compare the motors with the profile"), ("restore", "write the profile's back into them")):
        sub = commands.add_parser(name, help=text)
        sub.add_argument("--arm", choices=("follower", "leader"), default="follower")
        sub.add_argument("--name", help="the profile (default: the active one)")
        sub.add_argument("--port", help="the arm's port (default: the profile's)")
        sub.add_argument("--sts3250", nargs="+", default=[], choices=JOINT_NAMES, metavar="JOINT",
                         help="the joints with an STS3250 servo (default: the profile's)")
    for name, text in (("setup", "give the motors their ids, as lerobot-setup-motors"),
                       ("calibrate", "calibrate the follower, as lerobot-calibrate")):
        sub = commands.add_parser(name, help=text)
        sub.add_argument("--port", required=True)
        sub.add_argument("--sts3250", nargs="+", required=True, choices=JOINT_NAMES, metavar="JOINT")
        sub.add_argument("--id", default="follower_arm")
    return p


def main() -> int:
    args = parser().parse_args()
    return compare(args) if args.command in ("check", "restore") else lerobot_command(args)


if __name__ == "__main__":
    raise SystemExit(main())
