"""The inference computer's action server: observations of the robot in, the actions to execute out.

``POST /rollout`` starts a rollout: the frozen policy alone, or with RAAG, which looks at the first overhead image (SAM 3)
and recalls a success from the memory. ``POST /act`` answers every following observation with the next actions, RAAG's
included. ``GET /info`` names the checkpoint, the memories and the calibration on this computer.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import secrets
import threading
import time
import traceback
from pathlib import Path
from typing import Any

import json_numpy
from fastapi import FastAPI, Header
from fastapi.responses import JSONResponse

from ...remote_access import (
    COMPUTE_HEADER,
    SERVER_HEADER,
    TOKEN_FILE_ENV,
    authorized,
    check_bind,
    cuda_device_name,
    server_identity,
    server_token,
)
from .discrete_policy import SO101DiscretePolicy, SO101DiscretePolicyConfig
from .rollout import Rollout, memories
from .wire import calibration_identity

DEFAULT_SAM3 = "http://127.0.0.1:8788/segment"
SIDECAR = "raag_training.json"
# raag_training.json keys reported at /info.
_TRAINING_KEYS = (
    "experiment",
    "training_config",
    "dataset_episodes",
    "dataset_counts",
    "action_space",
    "action_head",
    "initialized_from",
)


def policy_info(checkpoint: Path, identity: str) -> dict:
    """The checkpoint name and training facts the server reports at ``/info``."""
    info: dict = {"checkpoint": checkpoint.name, "server": identity}
    sidecar = checkpoint / SIDECAR
    if sidecar.is_file():
        try:
            facts = json.loads(sidecar.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            facts = None
        if isinstance(facts, dict):
            info["training"] = {key: facts[key] for key in _TRAINING_KEYS if key in facts}
    return info


def _bool(value: str) -> bool:
    lowered = str(value).strip().lower()
    if lowered in {"1", "true", "yes", "on"}:
        return True
    if lowered in {"0", "false", "no", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"invalid boolean: {value!r}")


class ActionServer:
    """``/act`` goes on with the rollout it names, one of the last few that ``/rollout`` started."""

    KEPT = 4   # a health check beside a running session does not end its rollout

    def __init__(
        self,
        policy: SO101DiscretePolicy,
        token: str | None = None,
        identity: str | None = None,
        info: dict | None = None,
        sam3_url: str = DEFAULT_SAM3,
    ) -> None:
        self.policy = policy
        self.token = token
        self.identity = identity or server_identity()
        self.info = dict(info) if info else {"server": self.identity}
        self.sam3_url = sam3_url
        self.rollouts: dict[str, Rollout] = {}
        self.lock = threading.Lock()
        self.app = FastAPI()
        self.app.get("/info")(self.describe)
        self.app.post("/rollout")(self.start)
        self.app.post("/act")(self.act)

    def describe(self, x_raag_token: str | None = Header(default=None)):
        """What this computer has for a session; token-checked like the rest."""
        if not authorized(self.token, x_raag_token):
            return self._unauthorized()
        content = {**self.info, "memories": memories(), "calibration": calibration_identity()}
        return JSONResponse(content, headers={SERVER_HEADER: self.identity})

    def start(self, payload: dict, x_raag_token: str | None = Header(default=None)):
        return self._answer(self._start, payload, x_raag_token)

    def act(self, payload: dict, x_raag_token: str | None = Header(default=None)):
        return self._answer(self._act, payload, x_raag_token)

    def _start(self, request: dict[str, Any]) -> dict[str, Any]:
        rollout = Rollout(self.policy, request, self.sam3_url)
        name = secrets.token_hex(8)
        self.rollouts[name] = rollout
        for old in list(self.rollouts)[: -self.KEPT]:
            del self.rollouts[old]
        return {"rollout": name, "details": rollout.details, "view": rollout.view}

    def _act(self, request: dict[str, Any]) -> dict[str, Any]:
        rollout = self.rollouts.get(str(request.get("rollout")))
        if rollout is None:
            raise RuntimeError("this server runs no such rollout: it was started again meanwhile")
        return rollout.act(request)

    def _answer(self, handler, payload: dict, presented: str | None) -> JSONResponse:
        """Run a handler on a ``json_numpy`` request; its result, or its error as text."""
        if not authorized(self.token, presented):
            return self._unauthorized()
        try:
            started = time.perf_counter()
            with self.lock:
                result = handler(json_numpy.loads(payload["encoded"]))
            headers = {
                COMPUTE_HEADER: f"{(time.perf_counter() - started) * 1000.0:.1f}",
                SERVER_HEADER: self.identity,
            }
            return JSONResponse(json_numpy.dumps(result), headers=headers)
        except Exception as exc:  # noqa: BLE001 - the robot computer shows it to the operator
            logging.error(traceback.format_exc())
            return JSONResponse({"error": f"{type(exc).__name__}: {exc}"}, status_code=400)

    @staticmethod
    def _unauthorized() -> JSONResponse:
        return JSONResponse({"error": "missing or wrong X-RAAG-Token"}, status_code=401)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--unnorm-key", default="so101_raag_pick_place")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8777)
    parser.add_argument(
        "--token-file",
        type=Path,
        help="require this shared secret (X-RAAG-Token); needed off loopback",
    )
    parser.add_argument("--use-film", type=_bool, default=True)
    parser.add_argument("--use-proprio", type=_bool, default=True)
    parser.add_argument("--center-crop", type=_bool, default=True)
    parser.add_argument("--num-images-in-input", type=int, default=2)
    parser.add_argument("--lora-rank", type=int, default=32)
    parser.add_argument("--export-image-size", type=int, default=256)
    parser.add_argument("--openvla-oft-root", type=Path)
    parser.add_argument("--sam3-url", default=DEFAULT_SAM3, help="the /segment of SAM 3 on this computer")
    args = parser.parse_args()
    token = server_token(args.token_file)
    check_bind(args.host, token)
    if args.token_file:   # SAM 3 demands the same one, if any
        os.environ[TOKEN_FILE_ENV] = str(args.token_file)

    config = SO101DiscretePolicyConfig(
        pretrained_checkpoint=args.checkpoint.resolve(),
        unnorm_key=args.unnorm_key,
        use_film=args.use_film,
        use_proprio=args.use_proprio,
        center_crop=args.center_crop,
        num_images_in_input=args.num_images_in_input,
        lora_rank=args.lora_rank,
        export_image_size=args.export_image_size,
    )
    policy = SO101DiscretePolicy(config, args.openvla_oft_root)
    checkpoint = args.checkpoint.resolve()
    # Every response names the host, GPU and checkpoint that answered it.
    identity = f"{server_identity(cuda_device_name())}/{checkpoint.name}"
    server = ActionServer(
        policy,
        token=token,
        identity=identity,
        info=policy_info(checkpoint, identity),
        sam3_url=args.sam3_url,
    )
    import uvicorn

    uvicorn.run(server.app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
