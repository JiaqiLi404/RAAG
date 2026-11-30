from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from ..calibration.charuco import (
    CharucoSpec,
    all_corners,
    estimate_board_pose,
    load_config,
    load_intrinsics,
    make_board,
    require_section,
)
from ..calibration.robot import SO101PoseReader
from ..calibration.transforms import transform_from_rvec_tvec
from ..openvla_oft.deploy.robot_io import WrongMotorCalibration, goals_at_the_present_pose, require_profile_in_motors

MONITORED = ("elbow_flex", "wrist_flex")   # the joints whose temperature and supply are watched


def main() -> None:
    parser = argparse.ArgumentParser(description="Capture synchronized ChArUco PnP and SO-ARM101 FK samples.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--intrinsics", required=True)
    parser.add_argument("--output", required=True, help="Output .npz sample archive")
    parser.add_argument("--camera", type=int, help="Override camera.device")
    parser.add_argument("--min-samples", type=int, default=15)
    parser.add_argument(
        "--teleoperate",
        action="store_true",
        help="Use the arm on the configured leader port to drive and hold the follower while capturing.",
    )
    parser.add_argument(
        "--max-align-error-deg",
        type=float,
        default=20.0,
        help="Refuse to enable powered teleoperation unless each arm joint is aligned within this value.",
    )
    parser.add_argument(
        "--command-step-deg",
        type=float,
        default=2.0,
        help="Maximum change in each commanded joint target per control cycle.",
    )
    parser.add_argument(
        "--max-tracking-error-deg",
        type=float,
        default=12.0,
        help="Maximum commanded-versus-measured joint error allowed while teleoperating.",
    )
    parser.add_argument(
        "--min-voltage",
        type=float,
        help="Release the follower when its supply falls below this voltage (default: 5/6 of the one it starts with).",
    )
    args = parser.parse_args()
    destination = Path(args.output)
    if destination.exists():
        raise FileExistsError(
            f"Refusing to overwrite hand-eye samples: {destination}. "
            "Use a new versioned filename or profile."
        )

    config = load_config(args.config)
    spec = CharucoSpec.from_config(require_section(config, "charuco"))
    camera_config = require_section(config, "camera")
    robot_config = require_section(config, "robot")
    camera_matrix, distortion = load_intrinsics(args.intrinsics)
    device = int(camera_config["device"] if args.camera is None else args.camera)
    board = make_board(spec)
    # The arm is read with the profile's calibration of its motors, which calibrate.py copied from LeRobot.
    motor_dir = Path(args.config).resolve().parent.parent / "motor"
    # LeRobot's per-step clip is off (see from_config); the command is rate-limited below.
    reader = SO101PoseReader.from_config(robot_config, motor_dir)
    capture = cv2.VideoCapture(device, cv2.CAP_DSHOW)
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, int(camera_config.get("width", 1280)))
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, int(camera_config.get("height", 720)))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open camera {device}")
    base_tools: list[np.ndarray] = []
    camera_boards: list[np.ndarray] = []
    image_corners: list[np.ndarray] = []
    joint_samples: list[np.ndarray] = []
    capture_times: list[float] = []
    leader = None
    reader.connect()
    try:
        require_profile_in_motors(reader._robot.bus, motor_dir, reader.robot_id)
    except BaseException as error:
        reader.disconnect()
        capture.release()
        if isinstance(error, WrongMotorCalibration):
            raise SystemExit(str(error)) from None
        raise
    powered = False
    commanded_joints: np.ndarray | None = None
    locked_gripper_position: float | None = None
    align_status = "Waiting for T key"
    last_key_status = ""
    give_up_asked = given_up = False
    last_align_check = 0.0
    max_align_error = float("inf")
    max_align_joint = "unknown"
    telemetry_status = ""
    last_telemetry_check = 0.0
    min_voltage = args.min_voltage
    if args.teleoperate:
        try:
            bus = reader._robot.bus
            goals_at_the_present_pose(bus)
            reader._robot.configure()
            if min_voltage is None:   # an official arm runs on 5 V or on 12 V
                supply = min(bus.read("Present_Voltage", name, normalize=False, num_retry=4) for name in MONITORED) / 10.0
                if supply < 4.0:
                    raise RuntimeError(f"The follower's supply is at {supply:.1f} V: is the arm powered?")
                min_voltage = supply * 5.0 / 6.0
                print(f"The supply is at {supply:.1f} V: below {min_voltage:.1f} V the follower is released.")
            from lerobot.teleoperators.so_leader import SO101Leader, SO101LeaderConfig

            leader_port = str(robot_config["leader_port"])
            leader_id = str(robot_config.get("leader_id", "leader_arm"))
            leader = SO101Leader(SO101LeaderConfig(port=leader_port, id=leader_id, use_degrees=True))
            if not leader.calibration:
                raise FileNotFoundError(
                    f"LeRobot calibration for leader id {leader_id!r} was not loaded."
                )
            leader.connect(calibrate=False)
            print(
                "The follower holds its pose. Bring the leader into the same pose, then press 't' in the camera window: "
                "from then on the follower follows the leader. SPACE captures only after that."
            )
        except Exception:
            reader.disconnect()
            capture.release()
            raise
    else:
        reader.disable_torque()
        print(
            "Follower torque is OFF. Move the follower by hand, keep it completely still, then press SPACE. "
            "Do not run teleoperation concurrently because both processes would contend for the follower port."
        )
    try:
        while True:
            if powered and leader is not None:
                # This process owns both serial buses, so no external teleoperation can contend for them.
                assert commanded_joints is not None
                assert locked_gripper_position is not None
                leader_action = leader.get_action()
                follower_joints = reader.joint_positions_deg()
                leader_joints = np.asarray(
                    [float(leader_action[f"{name}.pos"]) for name in reader.joint_names], dtype=np.float64
                )

                # Step from the previous command (not the measured joint), then cap its distance from the measured joint.
                command_delta = np.clip(
                    leader_joints - commanded_joints,
                    -args.command_step_deg,
                    args.command_step_deg,
                )
                commanded_joints = commanded_joints + command_delta
                commanded_joints = follower_joints + np.clip(
                    commanded_joints - follower_joints,
                    -args.max_tracking_error_deg,
                    args.max_tracking_error_deg,
                )
                follower_action = {
                    f"{name}.pos": float(value)
                    for name, value in zip(reader.joint_names, commanded_joints, strict=True)
                }
                # Keep the calibration board rigid: never mirror the leader gripper.
                follower_action["gripper.pos"] = locked_gripper_position
                reader._robot.send_action(follower_action)
                tracking_error = float(np.max(np.abs(commanded_joints - follower_joints)))
                if time.monotonic() - last_telemetry_check >= 1.0:
                    temperatures = {
                        name: int(
                            reader._robot.bus.read(
                                "Present_Temperature", name, normalize=False, num_retry=4
                            )
                        )
                        for name in MONITORED
                    }
                    voltages = {
                        name: int(
                            reader._robot.bus.read(
                                "Present_Voltage", name, normalize=False, num_retry=4
                            )
                        )
                        / 10.0
                        for name in MONITORED
                    }
                    telemetry_status = (
                        f"J3 {voltages['elbow_flex']:.1f}V/{temperatures['elbow_flex']}C | "
                        f"J4 {voltages['wrist_flex']:.1f}V/{temperatures['wrist_flex']}C | "
                        f"track {tracking_error:.1f}deg"
                    )
                    if max(temperatures.values()) >= 60 or min(voltages.values()) < min_voltage:
                        reader._robot.bus.disable_torque(num_retry=4)
                        powered = False
                        commanded_joints = None
                        align_status = "SAFETY STOP - temperature/voltage"
                        print(f"SAFETY STOP: {telemetry_status}")
                    last_telemetry_check = time.monotonic()
            elif args.teleoperate and leader is not None and time.monotonic() - last_align_check >= 0.25:
                # Before torque is enabled, show the live leader-follower alignment in the window.
                leader_action = leader.get_action()
                follower_observation = reader._robot.get_observation()
                follower_joints = np.asarray(
                    [float(follower_observation[f"{name}.pos"]) for name in reader.joint_names],
                    dtype=np.float64,
                )
                leader_joints = np.asarray(
                    [float(leader_action[f"{name}.pos"]) for name in reader.joint_names], dtype=np.float64
                )
                differences = np.abs(leader_joints - follower_joints)
                worst_index = int(np.argmax(differences))
                max_align_error = float(differences[worst_index])
                max_align_joint = reader.joint_names[worst_index]
                if max_align_error <= args.max_align_error_deg:
                    align_status = f"ALIGNED ({max_align_error:.1f} deg) - press T"
                else:
                    align_status = f"ALIGN {max_align_joint}: {max_align_error:.1f} > {args.max_align_error_deg:.1f} deg"
                last_align_check = time.monotonic()
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError("Camera read failed")
            pose = estimate_board_pose(frame, board, camera_matrix, distortion, spec.min_corners)
            preview = frame.copy()
            if pose is not None:
                rvec, tvec, corners, ids = pose
                cv2.aruco.drawDetectedCornersCharuco(preview, corners.astype("float32"), ids)
                cv2.drawFrameAxes(preview, camera_matrix, distortion, rvec, tvec, 0.04)
            mode = "POWERED" if powered else ("ALIGN + press t" if args.teleoperate else "TORQUE OFF")
            cv2.putText(
                preview,
                f"samples={len(base_tools)} board={'OK' if pose else 'not found'} {mode}",
                (15, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.72,
                (0, 220, 0) if pose and (powered or not args.teleoperate) else (0, 0, 255),
                2,
            )
            if args.teleoperate and not powered:
                cv2.putText(
                    preview,
                    align_status,
                    (15, 68),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.68,
                    (0, 220, 0) if max_align_error <= args.max_align_error_deg else (0, 165, 255),
                    2,
                )
                cv2.putText(
                    preview,
                    "Click this window, then press T (English keyboard)",
                    (15, 101),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.62,
                    (255, 255, 255),
                    2,
                )
            if last_key_status:
                cv2.putText(
                    preview,
                    last_key_status,
                    (15, 134),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.58,
                    (255, 255, 0),
                    2,
                )
            if telemetry_status:
                cv2.putText(
                    preview,
                    telemetry_status,
                    (15, 167),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.56,
                    (0, 220, 0),
                    2,
                )
            cv2.imshow("Hand-eye sample capture", preview)
            key = cv2.waitKey(1) & 0xFF
            if key != 255:
                last_key_status = f"Key received: {key}"
            if key == 27 and give_up_asked:
                given_up = True
                break
            if key != 255:
                give_up_asked = key == 27
            if give_up_asked and key == 27:
                last_key_status = f"ESC again gives up the {len(base_tools)} poses of this time"
                continue
            if key == ord("q") and len(base_tools) < args.min_samples:
                last_key_status = f"{len(base_tools)} of at least {args.min_samples} poses (ESC twice gives up)"
                continue
            if key == ord("q"):
                break
            if key in (ord("t"), ord("T")) and args.teleoperate and not powered:
                assert leader is not None
                leader_action = leader.get_action()
                follower_observation = reader._robot.get_observation()
                follower_joints = np.asarray(
                    [float(follower_observation[f"{name}.pos"]) for name in reader.joint_names],
                    dtype=np.float64,
                )
                leader_joints = np.asarray(
                    [float(leader_action[f"{name}.pos"]) for name in reader.joint_names], dtype=np.float64
                )
                differences = np.abs(leader_joints - follower_joints)
                if float(np.max(differences)) > args.max_align_error_deg:
                    worst_index = int(np.argmax(differences))
                    align_status = (
                        f"REFUSED - {reader.joint_names[worst_index]}: "
                        f"{differences[worst_index]:.1f} > {args.max_align_error_deg:.1f} deg"
                    )
                    print(
                        "REFUSED enable: align the leader and follower more closely. Per-joint errors (deg): "
                        + str(dict(zip(reader.joint_names, np.round(differences, 2), strict=True)))
                    )
                    continue
                # Latch the measured pose as the goal, enable each joint with retries, roll back on failure.
                try:
                    for joint_name, limit in robot_config.get("torque_limits", {}).items():
                        if joint_name not in reader._robot.bus.motors:
                            raise ValueError(f"Unknown torque-limit joint: {joint_name}")
                        reader._robot.bus.write(
                            "Torque_Limit", joint_name, int(limit), normalize=False, num_retry=4
                        )
                    latched_goals = {
                        name: float(follower_observation[f"{name}.pos"])
                        for name in reader._robot.bus.motors
                    }
                    reader._robot.bus.sync_write("Goal_Position", latched_goals)
                    for joint_name in reader._robot.bus.motors:
                        reader._robot.bus.enable_torque(joint_name, num_retry=4)
                    commanded_joints = follower_joints.copy()
                    locked_gripper_position = latched_goals["gripper"]
                    powered = True
                    align_status = "POWERED"
                    print(
                        "Follower torque ENABLED. The leader now controls the follower with a 2-degree "
                        "command-rate limit and 12-degree maximum tracking error; gripper is locked."
                    )
                except Exception as exc:
                    powered = False
                    commanded_joints = None
                    locked_gripper_position = None
                    align_status = f"ENABLE FAILED - safe rollback: {type(exc).__name__}"
                    print(f"ENABLE FAILED: {exc}")
                    try:
                        reader._robot.bus.disable_torque(num_retry=4)
                    except Exception as rollback_exc:
                        print(f"WARNING: torque rollback also reported: {rollback_exc}")
                    continue
            if key == ord(" "):
                if pose is None:
                    print("Not saved: ChArUco pose unavailable.")
                    continue
                if args.teleoperate and not powered:
                    print("Not saved: press 't' after aligning the two arms to enable powered capture first.")
                    continue
                rvec, tvec, corners, ids = pose
                # Read joints/FK immediately after the displayed frame; keep the leader still while pressing SPACE.
                joints = reader.joint_positions_deg()
                base_tools.append(reader.forward_kinematics(joints))
                camera_boards.append(transform_from_rvec_tvec(rvec, tvec))
                image_corners.append(all_corners(board, corners, ids))
                joint_samples.append(joints)
                capture_times.append(time.time())
                print(f"Captured sample {len(base_tools)}")
    finally:
        # Release each device independently, so a leader failure cannot leave follower torque on.
        if leader is not None:
            try:
                leader.disconnect()
            except Exception as exc:
                print(f"WARNING: leader disconnect failed: {exc}")
        try:
            if reader._robot is not None and reader._robot.bus.is_connected:
                reader._robot.bus.disable_torque(num_retry=4)
        except Exception as exc:
            print(f"WARNING: follower torque-disable retry failed: {exc}")
        try:
            reader.disconnect()
        except Exception as exc:
            print(f"WARNING: follower disconnect failed: {exc}")
        capture.release()
        try:
            cv2.destroyAllWindows()
        except cv2.error:
            pass
    if given_up:
        raise SystemExit("Given up: nothing was saved.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        destination,
        T_base_tool=np.asarray(base_tools),
        T_camera_board=np.asarray(camera_boards),
        corners=np.asarray(image_corners),   # the poses can be computed again under another lens
        joint_positions_deg=np.asarray(joint_samples),
        capture_time_unix_s=np.asarray(capture_times),
        powered_teleoperation=np.asarray(bool(args.teleoperate)),
    )
    print(f"Saved {len(base_tools)} samples to {destination}")


if __name__ == "__main__":
    main()
