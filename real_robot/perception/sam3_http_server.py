"""GPU SAM3 first-frame segmentation service for the Windows SO101 controller.

SAM3 needs a different Transformers version from OpenVLA-OFT, so it runs in its own environment
next to the OFT server. The controller queries it once at the start of each RAAG rollout.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

from ..remote_access import (
    COMPUTE_HEADER,
    SERVER_HEADER,
    TOKEN_HEADER,
    authorized,
    check_bind,
    cuda_device_name,
    server_identity,
    server_token,
)
from .sam3_tracker import Sam3Tracker, Sam3TrackerConfig


def _decode_rgb(value: str) -> np.ndarray:
    import cv2

    encoded = np.frombuffer(base64.b64decode(value), dtype=np.uint8)
    image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("image_jpeg_base64 is not a valid JPEG image")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def _encode_mask(mask: np.ndarray) -> str:
    import cv2

    ok, encoded = cv2.imencode(".png", np.asarray(mask, dtype=np.uint8) * 255)
    if not ok:
        raise RuntimeError("failed to encode SAM3 mask")
    return base64.b64encode(encoded.tobytes()).decode("ascii")


class Sam3FirstFrameService:
    """Serialize access to one loaded SAM3 model and return every detected instance."""

    def __init__(
        self,
        device: str = "cuda",
        dtype: str = "bfloat16",
        model_path: str | None = None,
    ):
        if device == "cuda":
            import torch

            if not torch.cuda.is_available():
                raise RuntimeError("SAM3 requested CUDA but torch.cuda.is_available() is false")
            if dtype == "bfloat16" and not torch.cuda.is_bf16_supported():
                raise RuntimeError("SAM3 requested bfloat16 but this GPU does not support it")
        self.tracker = Sam3Tracker(
            Sam3TrackerConfig(
                model_path=model_path,
                device=device,
                dtype=dtype,
                assume_present=True,
            )
        )
        self.device = device
        self.dtype = dtype
        self.lock = threading.Lock()

    def segment(self, image: np.ndarray, phrase: str, max_candidates: int = 5) -> dict:
        if not phrase.strip():
            raise ValueError("phrase must be non-empty")
        with self.lock:
            # One frame per request, through the streaming path deployment uses.
            stream = self.tracker.start_stream(phrase.strip(), image.shape[:2])
            result = stream.push(image)
        candidates = result.candidates[: max(1, int(max_candidates))]
        return {
            "phrase": phrase,
            "image_hw": list(image.shape[:2]),
            "candidates": [
                {
                    "score": float(candidate.score),
                    "object_id": int(candidate.object_id),
                    "mask_png_base64": _encode_mask(candidate.mask),
                }
                for candidate in candidates
            ],
            "fingerprint": self.tracker.config.fingerprint(),
        }


def _handler(
    service: Sam3FirstFrameService,
    token: str | None = None,
    identity: str | None = None,
):
    identity = identity or server_identity()

    class Handler(BaseHTTPRequestHandler):
        def _json(
            self, status: int, payload: dict, headers: dict | None = None
        ) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            for name, value in (headers or {}).items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(body)

        def _authorized(self) -> bool:
            if authorized(token, self.headers.get(TOKEN_HEADER)):
                return True
            # Drain the body so the client sees the 401 rather than a reset socket.
            length = int(self.headers.get("Content-Length", "0") or 0)
            if length:
                self.rfile.read(length)
            self._json(401, {"error": f"missing or wrong {TOKEN_HEADER}"})
            return False

        def do_GET(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
            if self.path != "/health":
                self._json(404, {"error": "not found"})
                return
            if not self._authorized():
                return
            self._json(
                200,
                {
                    "status": "ready",
                    "device": service.device,
                    "dtype": service.dtype,
                    "fingerprint": service.tracker.config.fingerprint(),
                    "server": identity,
                },
            )

        def do_POST(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
            if self.path != "/segment":
                self._json(404, {"error": "not found"})
                return
            if not self._authorized():
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                request = json.loads(self.rfile.read(length))
                image = _decode_rgb(request["image_jpeg_base64"])
                started = time.perf_counter()
                result = service.segment(
                    image,
                    str(request["phrase"]),
                    int(request.get("max_candidates", 5)),
                )
                self._json(
                    200,
                    result,
                    {
                        COMPUTE_HEADER: f"{(time.perf_counter() - started) * 1000.0:.1f}",
                        SERVER_HEADER: identity,
                    },
                )
            except Exception as exc:  # noqa: BLE001 - return a useful client error
                self._json(400, {"error": f"{type(exc).__name__}: {exc}"})

        def log_message(self, format: str, *args) -> None:
            print(f"[sam3-http] {self.address_string()} {format % args}", flush=True)

    return Handler


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8788)
    parser.add_argument(
        "--token-file",
        help="require this shared secret (X-RAAG-Token); needed off loopback",
    )
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    parser.add_argument(
        "--dtype",
        default="bfloat16",
        choices=("float32", "float16", "bfloat16"),
    )
    parser.add_argument("--model-path")
    args = parser.parse_args()
    token = server_token(args.token_file)
    check_bind(args.host, token)

    # Force offline Hugging Face Hub.
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    print(f"Loading local SAM3 on {args.device} ({args.dtype})...", flush=True)
    service = Sam3FirstFrameService(
        device=args.device, dtype=args.dtype, model_path=args.model_path
    )
    server = ThreadingHTTPServer(
        (args.host, args.port),
        _handler(service, token, server_identity(cuda_device_name())),
    )
    print(f"SAM3 first-frame service ready at http://{args.host}:{args.port}/segment", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
