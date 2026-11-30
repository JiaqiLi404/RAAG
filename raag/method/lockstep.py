"""Lock-step coroutine driver for the RAAG pipeline.

Each environment's RAAG episode (localize -> grasp -> transport, with retries) draws different numbers of policy
samples, takes different numbers of steps and finishes at a different time, while the simulator advances all of its
sub-environments with one batched step. So an episode is written as a generator that yields the GPU operations
instead of calling them:

  * ``Vla(k)``        -- k stochastic action chunks for this environment's current observation;
  * ``Encode(crop)``  -- the policy's embedding of one masked (object + gripper) crop;
  * ``Step(action)``  -- apply this action to this environment and send back the new (batched) observation.

``BatchDriver`` advances N such generators: it batches every waiting ``Vla`` / ``Encode`` into one forward,
then makes one batched simulator step (a hold action for finished or padding environments). Everything between
the GPU operations (annotation, mask geometry, retrieval, servo math) runs per environment on the CPU.

Step budget: a RAAG episode gets exactly the steps the frozen policy gets (``episode_budget``): ``max_steps``
on scenes without a hard horizon (ManiSkill: 80), the environment's own TimeLimit on scenes with one (SIMPLER).
At the budget the driver throws ``EnvHorizonEnd`` into the generator, which finalizes the episode.
"""
from __future__ import annotations

import numpy as np

from raag.core.embodiment import open_action


def episode_budget(scene, max_steps):
    """Env steps one episode may take, the SAME for the frozen policy and for RAAG: ``max_steps`` on
    scenes without a hard horizon (ManiSkill: the official 80), None on hard-horizon scenes (SIMPLER),
    whose own TimeLimit (60/120) ends the episode for both."""
    return None if getattr(scene, "hard_horizon", False) else int(max_steps)


class EnvHorizonEnd(Exception):
    """Thrown into an episode generator whose episode has ended: its step budget is spent, or its scene has a
    hard horizon (``hard_horizon = True``, SIMPLER: a terminated environment must not be stepped again).
    ``raag.method.episode.episode_gen`` catches it and finalizes the episode with the environment's verdict."""


class Vla:
    """Request k stochastic action chunks for the yielding environment's current observation; the result sent
    back is a list of k chunks, each [chunk_len, 7] float32. ``guide`` (optional) is a decode-time guidance
    payload ({"t_steps": [chunk_len, 7] action-space targets, nan where unguided, "beta": strength, "dims":
    per-dimension mask}) that the policy adapter turns into a head-specific bias (OFT: an additive energy on the
    action-bin logits); None = plain draws."""
    __slots__ = ("k", "guide")

    def __init__(self, k=1, guide=None):
        self.k = int(k)
        self.guide = guide


class Encode:
    """Request the policy's embedding of one masked (object + gripper) crop; the result is a 1-D vector."""
    __slots__ = ("crop",)

    def __init__(self, crop):
        self.crop = crop


class Step:
    """Request one simulator step with ``action`` ([7]) on the yielding environment; the result is the new
    (batched) observation, read at the environment's index."""
    __slots__ = ("action",)

    def __init__(self, action):
        self.action = action


class BatchDriver:
    """Advance N episode generators in lock-step: every round, one batched policy forward (and crop encode)
    for all waiting environments, then one batched simulator step. ``scene`` has num_envs >= N; generator i
    acts on sub-environment i."""

    def __init__(self, scene, policy, max_steps=80, vla_batch_cap=8):
        self.scene = scene
        self.policy = policy
        self.budget = episode_budget(scene, max_steps)
        self.vla_batch_cap = int(vla_batch_cap)   # policy rows (environments x samples) per forward, at most

    def run(self, gens, obs0):
        """gens: list of N episode generators (env i -> gens[i]). obs0: the batched restored obs they all
        start from. Returns a list of N return values (the gens that never stepped still return)."""
        N = len(gens)
        self.gens = gens
        self.req = [None] * N           # current pending request per gen (None once finished)
        self.results = [None] * N
        self.obs = obs0
        hold = open_action(getattr(self.scene, "robot", None))   # for finished or padding environments
        # steps each generator has taken; at the budget its episode ends (EnvHorizonEnd)
        self.steps = [0] * N
        budget = self.budget

        for i in range(N):              # prime every generator to its first request
            self._send(i, None, prime=True)

        while any(r is not None for r in self.req):
            # ---- MICRO: resolve all Vla/Encode (batched) until every alive gen is parked at a Step ----
            while True:
                vla = [i for i in range(N) if isinstance(self.req[i], Vla)]
                enc = [i for i in range(N) if isinstance(self.req[i], Encode)]
                if vla:
                    rows, spans, guides = [], [], []
                    for i in vla:
                        k = self.req[i].k
                        rows.extend([i] * k)
                        guides.extend([self.req[i].guide] * k)
                        spans.append((i, k))
                    out = self._batched_vla(rows, guides)
                    emb = getattr(self, "_last_vla_emb", None)   # per-row policy embeddings (RAAG_CG)
                    pos = 0
                    for i, k in spans:
                        if emb is not None and len(emb) == len(rows):
                            self.policy._emb_env[i] = emb[pos]
                        self._send(i, [out[pos + j] for j in range(k)])
                        pos += k
                elif enc:
                    embs = self.policy.encode_crops(np.stack([self.req[i].crop for i in enc], 0))
                    for n, i in enumerate(enc):
                        self._send(i, embs[n])
                else:
                    break               # nobody waiting on a GPU op -> all alive gens are at Step (or done)
            # ---- MACRO: one batched sim step (hold action for finished/padding envs) ----
            steps = [i for i in range(N) if isinstance(self.req[i], Step)]
            if not steps:
                break
            if budget is not None:
                over = [i for i in steps if self.steps[i] >= budget]
                for i in over:
                    self._throw(i)
                if over:
                    steps = [j for j in steps if j not in over]
                    if not steps:
                        continue
            if getattr(self.scene, "hard_horizon", False):
                # a terminated hard-horizon environment is never stepped again: unwind its generator
                tv = self.scene.terminated_vec()
                for i in [j for j in steps if tv[j]]:
                    self._throw(i)
                steps = [j for j in steps if not tv[j]]
                if not steps:
                    continue    # thrown gens may have finished or parked at a new (micro) request
            actions = np.tile(hold, (N, 1))
            for i in steps:
                actions[i] = np.asarray(self.req[i].action, np.float32).reshape(-1)[:actions.shape[1]]
            self.obs = self.scene.step_batch(actions)
            for i in steps:
                self.steps[i] += 1
                self._send(i, self.obs)
        return self.results

    def _batched_vla(self, rows, guides=None):
        """The policy's chunks for all gathered rows, in forwards of at most vla_batch_cap rows. ``guides``
        (aligned to rows) are optional decode-time guidance payloads; without any the policy is called
        without the argument."""
        pin = self.scene.policy_input_gather(self.obs, rows)
        use_g = guides if (guides is not None and any(g is not None for g in guides)) else None
        cap = self.vla_batch_cap
        hook = getattr(self.policy, "_emb_hook", None)   # installed only under RAAG_CG (raag.method.gate)
        self._last_vla_emb = None
        if len(rows) <= cap:
            out = (self.policy.predict_chunk_batch(pin, guides=use_g) if use_g is not None
                   else self.policy.predict_chunk_batch(pin))
            if hook is not None:
                self._last_vla_emb = hook.pooled()
            return out
        parts, embs = [], []
        for s in range(0, len(rows), cap):
            sub = {"main_images": pin["main_images"][s:s + cap], "states": pin["states"][s:s + cap],
                   "task_descriptions": pin["task_descriptions"][s:s + cap],
                   "wrist_images": None, "extra_view_images": None}
            gs = None if use_g is None else use_g[s:s + cap]
            gs = gs if (gs is not None and any(g is not None for g in gs)) else None
            parts.append(self.policy.predict_chunk_batch(sub, guides=gs) if gs is not None
                         else self.policy.predict_chunk_batch(sub))
            if hook is not None:
                embs.append(hook.pooled())
        if hook is not None and embs and all(e is not None for e in embs):
            self._last_vla_emb = np.concatenate(embs, 0)
        return np.concatenate(parts, 0)

    def _throw(self, i):
        """Unwind generator i with EnvHorizonEnd. The pipeline's handler returns a finalized result; a
        generator without one finishes with no result."""
        try:
            self.req[i] = self.gens[i].throw(EnvHorizonEnd())
        except StopIteration as e:
            self.results[i] = e.value
            self.req[i] = None
        except EnvHorizonEnd:
            self.results[i] = None
            self.req[i] = None
        except Exception as e:  # noqa: BLE001 -- per-environment isolation, as in _send
            print(f"[batchdriver] env {i} crashed during horizon unwind ({type(e).__name__}: {e})", flush=True)
            self.results[i] = None
            self.req[i] = None

    def _send(self, i, value, prime=False):
        """Advance generator i with ``value`` (``next()`` when priming) and record its return value when it
        finishes. Any other exception (e.g. an environment diverged to NaN) ends only environment i, recorded
        as a failed episode; the others keep running."""
        try:
            self.req[i] = next(self.gens[i]) if prime else self.gens[i].send(value)
        except StopIteration as e:
            self.results[i] = e.value
            self.req[i] = None
        except Exception as e:  # noqa: BLE001 -- per-environment isolation
            print(f"[batchdriver] env {i} crashed ({type(e).__name__}: {e}); recording as a failed episode",
                  flush=True)
            self.results[i] = None
            self.req[i] = None
