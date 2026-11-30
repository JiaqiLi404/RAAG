"""The aligned LIBERO evaluation harness: frozen policies behind servers, RAAG as a client on top of them.

It follows the protocol of the published frozen-policy LIBERO evaluations (official init states, env.reset -> init
state -> 10 settle steps, the suites' official step limits, MuJoCo 3.3.2, per-episode seeds that depend only on the
episode, one closed-loop rollout an episode) and runs RAAG through exactly the same episodes. Entry point:
``python -m scripts.eval_libero``; how to run it and the environment variables it reads: raag/envs/libero/README.md.
Of the rest of the repo it imports only ``raag.paths`` (the output tree's dataset "libero": its memory in
outputs/memory/libero, its runs in outputs/runs/libero; keys LIBERO_RECOVERY_ROOT, LIBERO_PLUS_ROOT, LIBERO_DATASETS,
MUJOCO332_OVERLAY, OPENPI_DATA_HOME and <CONFIG>_CKPT).

    sim            LiberoSim (one env per task, the hand's pose), the LIBERO package, the MuJoCo check
    tasks          suites, step limits, seeds, the official reset, first_frames, LIBERO-Plus's tasks
    things         what the cameras see: entities, per-pixel entity, seen points, the held thing, camera helpers
    episode        one episode (run_episode, the goal predicates' progress) and its JSONL record
    configs        the methods' configurations (config/libero/<name>.yaml)
    egl_probe      which EGL device robosuite can render on
    client/        base (the server connection, ChunkExecutor), target (the current target), raag (RAAGPolicy),
                   calib (the front camera re-fitted from the robot), sam3 (SAM 3 identification and looks)
    serving/       openpi_server (pi0 / pi0.5), sampling (its flow sampling for RAAG), oft_server (OpenVLA-OFT),
                   sam3_id_server (SAM 3 + DINOv2)
    bank/          build (the memory banks), cameras (nominal cameras, robot anchors), sam3 (the memory under SAM 3)
"""
from __future__ import annotations

from pathlib import Path

from raag import paths

MUJOCO = "3.3.2"   # the MuJoCo version the published LIBERO evaluations simulate and render with (sim.check_mujoco)
GAIN_POS = 0.0123   # m the grip site moves per unit of OSC_POSE action per step
GAIN_ROT = 0.102    # rad it turns per unit of action per step
# points of the gripper in its site's frame (x the closing axis, z the approach), m: a pose distance that sees the turn
HAND = ((0.0, 0.0, 0.0), (0.04, 0.0, 0.0), (-0.04, 0.0, 0.0), (0.0, 0.0, -0.05), (0.0, 0.03, -0.05))


def runs(*parts: str) -> Path:
    """A folder under the harness's runs (outputs/runs/libero), created on demand."""
    return Path(paths.runs_dir(*parts, dataset="libero"))


def memory(*parts: str) -> Path:
    """A path in the harness's memory (outputs/memory/libero): the banks, the recordings, the robot's anchors."""
    return Path(paths.memory_root("libero")).joinpath(*parts)
