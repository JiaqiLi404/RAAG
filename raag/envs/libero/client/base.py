"""A policy server's client side: openpi's websocket connection, and the executor that replans every replan_steps
actions as openpi's LIBERO client does."""

from __future__ import annotations

import time
from collections import deque

import numpy as np

from raag.envs.libero.sim import PolicyObs


class PolicyClient:
    """A connection to a policy server (openpi's websocket protocol, msgpack-numpy payloads): the server's metadata,
    and the episode's seed and request count that each request's sampling noise is made from."""

    def __init__(self, host: str, port: int, *, replan_steps: int = 5, connect_timeout_s: float = 1800.0):
        from openpi_client import websocket_client_policy

        self.replan_steps = replan_steps
        deadline = time.time() + connect_timeout_s
        while True:                                     # (the server may still be loading its weights)
            try:
                self._client = websocket_client_policy.WebsocketClientPolicy(host, port)
                break
            except Exception:  # noqa: BLE001
                if time.time() > deadline:
                    raise
                time.sleep(5)
        self.metadata = self._client.get_server_metadata()
        self._seed: int | None = None
        self._calls = 0

    def reset(self, instruction: str, seed: int | None = None) -> None:
        """An episode starts: its seed, no request yet."""
        self._seed, self._calls = seed, 0


class ChunkExecutor:
    """Replans every ``replan_steps`` actions, as openpi's LIBERO client does; the policy may carry out a shorter
    prefix of its chunk (``exec_len``)."""

    def __init__(self, policy, replan_steps: int | None = None):
        self.policy = policy
        self.replan_steps = replan_steps or policy.replan_steps
        self.plan: deque = deque()

    def reset(self, instruction: str, seed: int | None = None) -> None:
        self.plan.clear()
        self.policy.reset(instruction, seed)

    def next_action(self, obs: PolicyObs) -> np.ndarray:
        self.policy.observe(obs)
        if not self.plan:
            chunk = np.asarray(self.policy.infer_chunk(obs), dtype=np.float64)
            assert chunk.ndim == 2 and chunk.shape[0] >= self.replan_steps, chunk.shape
            n = min(getattr(self.policy, "exec_len", None) or self.replan_steps, self.replan_steps)
            self.plan.extend(chunk[:n, :7])            # (a chunk may carry more dims after the 7 acted on)
        return self.plan.popleft()
