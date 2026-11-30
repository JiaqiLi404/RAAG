"""OpenVLA-OFT (the official OpenVLA-OFT LIBERO checkpoints, continuous L1 head) over openpi's websocket protocol, for
the LIBERO harness (scripts.eval_libero --replan 8).

run_libero_eval's recipe exactly:
  - both pictures (third-person, wrist) as its get_libero_image gives them - turned half round, which is what openpi's
    LIBERO client sends - resized to 224 (a JPEG round trip and Lanczos) and centre-cropped inside get_vla_action;
  - the 8-d proprio (eef position, axis-angle, gripper qpos) - openpi's LIBERO state, the same numbers;
  - the action statistics of the episode's original suite, ``__suite__`` (spatial / object / goal / 10): the
    checkpoint keeps one set per suite, and the metadata's ``needs_suite`` has the client send it;
  - chunks of 8, the gripper made binary and turned to LIBERO's sign (+1 closes).

The head is deterministic: a RAAG request's ``__seeds__`` gets that many copies of the one chunk ("cands") and no z, so
c_risk is not computed; RAAG's pull for it is the client's blend toward the endpoint (fusew).

Runs in the OFT environment (its transformers fork is load-bearing for these checkpoints):
    PYTHONPATH=<openpi-client src>:<this repo> .venv-openvla-oft/bin/python \\
        -m raag.envs.libero.serving.oft_server --checkpoint <dir> --port P --platform libero
(--platform libero puts "libero" on the command line, which prismatic's constants read to pick LIBERO's chunk and
dimensions. --checkpoint defaults to the OFT_LIBERO_CKPT path key.)
"""
from __future__ import annotations

import argparse
import asyncio
import concurrent.futures
import threading
import traceback

import numpy as np

SUITES = {"spatial": "libero_spatial", "object": "libero_object", "goal": "libero_goal", "10": "libero_10"}


class OFTServed:
    def __init__(self, ckpt: str):
        from types import SimpleNamespace

        from experiments.robot.openvla_utils import (
            get_action_head,
            get_processor,
            get_proprio_projector,
            get_vla,
        )

        self.cfg = SimpleNamespace(pretrained_checkpoint=ckpt, load_in_8bit=False, load_in_4bit=False, use_film=False,
                                   num_images_in_input=2, use_proprio=True, use_l1_regression=True,
                                   use_diffusion=False, num_diffusion_steps_train=50,
                                   num_diffusion_steps_inference=50, center_crop=True, num_open_loop_steps=8,
                                   unnorm_key="", model_family="openvla", lora_rank=32)
        self.vla = get_vla(self.cfg)
        self.processor = get_processor(self.cfg)
        self.action_head = get_action_head(self.cfg, llm_dim=self.vla.llm_dim)
        self.proprio_projector = get_proprio_projector(self.cfg, llm_dim=self.vla.llm_dim, proprio_dim=8)
        self.keys = list(self.vla.norm_stats)
        self.lock = threading.Lock()

    def unnorm_key(self, suite) -> str:
        if suite is None:
            raise KeyError(f"the request names no suite (__suite__) and the checkpoint keeps several: {self.keys}")
        base = SUITES.get(str(suite), str(suite))
        for k in (f"{base}_no_noops", base):
            if k in self.vla.norm_stats:
                return k
        raise KeyError(f"no action statistics for suite {suite!r} ({self.keys})")

    def infer(self, obs: dict) -> dict:
        from experiments.robot.openvla_utils import get_vla_action
        from experiments.robot.robot_utils import (
            invert_gripper_action,
            normalize_gripper_action,
        )

        o = {"full_image": np.ascontiguousarray(obs["observation/image"], np.uint8),
             "wrist_image": np.ascontiguousarray(obs["observation/wrist_image"], np.uint8),
             "state": np.asarray(obs["observation/state"], np.float64)}
        suite = obs.get("__suite__")
        with self.lock:
            self.cfg.unnorm_key = self.unnorm_key(None if suite is None else str(suite))
            acts = get_vla_action(self.cfg, self.vla, self.processor, o, str(obs["prompt"]),
                                  action_head=self.action_head, proprio_projector=self.proprio_projector,
                                  use_film=False)
        a = np.stack([np.asarray(x, np.float64).reshape(-1)[:7] for x in acts])
        a = np.stack([invert_gripper_action(normalize_gripper_action(x.copy(), binarize=True)) for x in a])
        out = {"actions": a}
        if "__seeds__" in obs:
            out["cands"] = np.repeat(a[None], max(1, len(np.atleast_1d(obs["__seeds__"]))), 0)
        return out


def serve(served: OFTServed, host: str, port: int, metadata: dict) -> None:
    import websockets
    import websockets.asyncio.server as ws_server
    import websockets.frames
    from openpi_client import msgpack_numpy

    pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)   # (one model: requests one after another)
    packer = msgpack_numpy.Packer()

    async def handler(websocket) -> None:
        await websocket.send(packer.pack(metadata))
        loop = asyncio.get_running_loop()
        while True:
            try:
                obs = msgpack_numpy.unpackb(await websocket.recv())
                action = await loop.run_in_executor(pool, served.infer, obs)
                await websocket.send(packer.pack(action))
            except websockets.ConnectionClosed:
                break
            except Exception:
                await websocket.send(traceback.format_exc())
                await websocket.close(code=websockets.frames.CloseCode.INTERNAL_ERROR,
                                      reason="Internal server error. Traceback included in previous frame.")
                raise

    async def main() -> None:
        async with ws_server.serve(handler, host, port, compression=None, max_size=None) as server:
            await server.serve_forever()

    asyncio.run(main())


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default=None, help="an OpenVLA-OFT LIBERO checkpoint folder (default: the "
                   "OFT_LIBERO_CKPT path key, raag.paths)")
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--platform", default="libero", help="read by prismatic's constants from the command line")
    args = p.parse_args()
    if not args.checkpoint:
        from raag import paths

        args.checkpoint = paths.path("OFT_LIBERO_CKPT")
    served = OFTServed(args.checkpoint)
    print(f"[oft] {args.checkpoint}: action statistics {served.keys}; serving on {args.port}", flush=True)
    serve(served, args.host, args.port, {"policy": "openvla-oft", "chunk": 8, "needs_suite": len(served.keys) > 1})


if __name__ == "__main__":
    main()
