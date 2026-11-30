"""Reach the inference computer's action server (``deploy/discrete_server``) without opening it up.

The robot computer sends its observations and receives the actions; the 7B policy, SAM 3 and RAAG can live on any GPU
host. Two transports are supported and both end in the same HTTP endpoint:

* an SSH tunnel forwarding the action server's loopback port to the robot computer;
* a private network connecting the two computers directly.

SAM 3 runs in its own environment and is queried by the action server. A server listening
beyond loopback requires a shared token. Set ``RAAG_SERVER_TOKEN_FILE`` to an owner-readable
file containing the token. Clients send it in the ``X-RAAG-Token`` header.

Servers also return how long they took themselves (``X-RAAG-Compute-Ms``) and which
machine and GPU answered (``X-RAAG-Server``). Over a network the round trip the
robot computer measures includes the link, so the two are logged side by side: a remote
GPU's query time is not comparable with a local GPU's decision latency, and the log
has to say which GPU produced a rollout.
"""

from __future__ import annotations

import hmac
import os
import secrets
import socket
from pathlib import Path
from typing import Any, Mapping

TOKEN_HEADER = "X-RAAG-Token"
COMPUTE_HEADER = "X-RAAG-Compute-Ms"
SERVER_HEADER = "X-RAAG-Server"
TOKEN_ENV = "RAAG_SERVER_TOKEN"
TOKEN_FILE_ENV = "RAAG_SERVER_TOKEN_FILE"
DEFAULT_TOKEN_FILE = Path.home() / ".raag" / "gpu_token"
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
MIN_TOKEN_LENGTH = 32


def read_token(path: str | Path) -> str:
    """Return the secret stored in ``path``.

    Args:
        path: File holding the token on its first line.

    Returns:
        The token without surrounding whitespace.

    Raises:
        ValueError: if the file holds fewer than ``MIN_TOKEN_LENGTH`` characters.
    """
    token = Path(path).expanduser().read_text(encoding="utf-8").strip()
    if len(token) < MIN_TOKEN_LENGTH:
        raise ValueError(
            f"{path} holds a {len(token)}-character token; use at least "
            f"{MIN_TOKEN_LENGTH} (python -m real_robot.remote_access --new-token FILE)"
        )
    return token


def server_token(token_file: str | Path | None) -> str | None:
    """The token a server must demand: ``--token-file``, else ``RAAG_SERVER_TOKEN_FILE``."""
    path = token_file or os.environ.get(TOKEN_FILE_ENV)
    return read_token(path) if path else None


def check_bind(host: str, token: str | None) -> None:
    """Refuse to listen beyond loopback without a token.

    Raises:
        SystemExit: if ``host`` is not a loopback address and ``token`` is ``None``.
    """
    if token is None and host not in LOOPBACK_HOSTS:
        raise SystemExit(
            f"refusing to listen on {host!r} without a token: anyone who can reach this "
            f"port could drive the GPU. Pass --token-file (or set {TOKEN_FILE_ENV}), or "
            "listen on 127.0.0.1 and reach it through an SSH tunnel."
        )


def authorized(expected: str | None, presented: str | None) -> bool:
    """Whether a request may proceed; always true for a server with no token."""
    if expected is None:
        return True
    if not presented:
        return False
    return hmac.compare_digest(expected.encode("utf-8"), presented.encode("utf-8"))


def client_token() -> str | None:
    """The token a client sends: env value, env file, then ``~/.raag/gpu_token``."""
    value = os.environ.get(TOKEN_ENV, "").strip()
    if value:
        return value
    path = os.environ.get(TOKEN_FILE_ENV)
    if path:
        return read_token(path)
    if DEFAULT_TOKEN_FILE.is_file():
        return read_token(DEFAULT_TOKEN_FILE)
    return None


def client_headers() -> dict[str, str]:
    """Headers for a request to the action server or to SAM 3; empty when no token is set.

    A server without a token ignores the header, so the same client works against a
    local backend and a remote one.
    """
    token = client_token()
    return {TOKEN_HEADER: token} if token else {}


def raise_for_server_status(response: Any, name: str) -> None:
    """``raise_for_status``, but a rejected token says so instead of a bare 401."""
    if response.status_code == 401:
        raise RuntimeError(
            f"{name} server refused the request (401): its token differs from this "
            "computer's. Copy the GPU host's token file to ~/.raag/gpu_token or set "
            "RAAG_SERVER_TOKEN_FILE."
        )
    response.raise_for_status()


def server_identity(device_name: str | None = None) -> str:
    """``host/GPU`` string a server reports in every response."""
    host = socket.gethostname()
    return f"{host}/{device_name}" if device_name else host


def cuda_device_name() -> str | None:
    """Name of the CUDA device this process computes on, if torch can see one."""
    try:
        import torch
    except ImportError:
        return None
    if not torch.cuda.is_available():
        return None
    return str(torch.cuda.get_device_name(torch.cuda.current_device()))


def response_timing(headers: Mapping[str, Any]) -> dict[str, Any]:
    """Server-side compute time and identity from a response, when the server sent them."""
    timing: dict[str, Any] = {}
    compute = headers.get(COMPUTE_HEADER)
    if compute is not None:
        try:
            timing["server_compute_ms"] = float(compute)
        except (TypeError, ValueError):
            pass
    server = headers.get(SERVER_HEADER)
    if server:
        timing["server"] = str(server)
    return timing


def new_token(path: str | Path) -> Path:
    """Write a fresh random token to ``path``, readable by its owner only.

    Returns:
        The path written.

    Raises:
        FileExistsError: if ``path`` already exists (rotate by deleting it first).
    """
    target = Path(path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        target.parent.chmod(0o700)
    except OSError:
        pass
    descriptor = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
        stream.write(secrets.token_hex(32) + "\n")
    return target


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--new-token", type=Path, metavar="FILE",
                        help="create FILE holding a new random token (mode 600)")
    args = parser.parse_args()
    if args.new_token is None:
        parser.print_help()
        return 2
    print(new_token(args.new_token))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
