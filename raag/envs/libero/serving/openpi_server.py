"""Serve an openpi PyTorch checkpoint (pi0.5, pi0) over openpi's websocket protocol, in its own process (openpi's
config imports TensorFlow, which crashes beside MuJoCo). Requests:

    __seeds__, __embed__   RAAG's request: a chunk per seed (row 0 from the request's own seed) and the prefix
                           embedding z, batched across clients (serving.sampling.sample_n)
    __hand__, __goal__     RAAG's pull (--guide-n): chunks sampled pulled toward the goal hand pose, the nearest kept
    __init_chunk__, __t0__ the RtS-style baseline: a retrieved chunk noised to t0 and denoised from there

    python -m raag.envs.libero.serving.openpi_server --config pi05_libero --port 8000 --batch 8 [--guide-n 8]
"""

from __future__ import annotations

import argparse
import logging
import os

import numpy as np

from raag.envs.libero import GAIN_POS, GAIN_ROT


class SeededPolicy:
    """openpi's PyTorch policy run by request: RAAG's seeded batches, the pull, the injection."""

    def __init__(self, policy, action_horizon: int, action_dim: int, resize: int = 224, guide: dict | None = None):
        assert getattr(policy, "_is_pytorch_model", False), "RAAG's requests run a PyTorch checkpoint"
        self._policy = policy
        self._shape = (action_horizon, action_dim)
        self._resize = resize
        self._guide, self._chunk = guide, None
        if guide is not None:                       # the pull (raag.envs.libero.serving.sampling.guided_sample)
            from raag.envs.libero.serving import sampling

            stats, quantile = _action_stats(policy)
            self._chunk = sampling.ChunkToHand(stats.q01, stats.q99, GAIN_POS, GAIN_ROT, policy._pytorch_device,
                                               quantile=quantile, mean=stats.mean, std=stats.std)

    def infer(self, obs: dict) -> dict:
        """A request answered on its own: the RtS-style injection or the pull."""
        if "__init_chunk__" in obs:
            return self._infer_inject(obs)
        if self._guide is not None and "__goal__" in obs:
            return self._infer_guided(obs)
        raise ValueError("a request carries __seeds__, __init_chunk__, or __goal__ (with --guide-n)")

    def _infer_inject(self, obs: dict) -> dict:
        """The RtS-style baseline (arXiv 2605.10094): the retrieved memory's action chunk (the environment's
        units) normalised as the policy normalises its actions, padded to the model's width and horizon, set at
        x_t0 = (1 - t0) a_mem + t0 noise (the request's seed) and denoised by the policy from t0 to 0. One chunk."""
        import jax
        import torch
        from openpi.models import model as _model

        from raag.envs.libero.serving import sampling

        pol = self._policy
        dev = pol._pytorch_device
        a = np.asarray(obs.pop("__init_chunk__"), np.float32)
        t0 = float(np.asarray(obs.pop("__t0__")))
        inputs, noise = self._prepare(obs)
        stats, quantile = _action_stats(pol)
        d = min(a.shape[1], len(stats.q01))
        if quantile:
            q01, q99 = np.asarray(stats.q01, np.float32)[:d], np.asarray(stats.q99, np.float32)[:d]
            an = (a[:, :d] - q01) / (q99 - q01 + 1e-6) * 2.0 - 1.0
        else:
            m, sd = np.asarray(stats.mean, np.float32)[:d], np.asarray(stats.std, np.float32)[:d]
            an = (a[:, :d] - m) / (sd + 1e-6)
        H, D = self._shape
        an = np.concatenate([an, np.repeat(an[-1:], max(0, H - len(an)), 0)])[:H] if len(an) else np.zeros((H, d))
        full = np.zeros((H, D), np.float32)
        full[:, :d] = an
        x0 = (1.0 - t0) * full + t0 * noise
        batched = jax.tree.map(lambda x: torch.from_numpy(np.asarray(x)[None]).to(dev), inputs)
        x = sampling.inject_sample(pol._model, dev, _model.Observation.from_dict(batched),
                                   torch.from_numpy(x0[None]).to(dev).to(torch.float32), t0)
        return pol._output_transform({"state": batched["state"][0].float().cpu().numpy(),
                                      "actions": x[0].float().cpu().numpy()})

    def _infer_guided(self, obs: dict) -> dict:
        """A request with a goal hand pose: guide["n"] chunks drawn at once (the request's seed, then seeds made from
        it), each pulled toward the goal while sampled; the one ending nearest the goal is returned."""
        import jax
        import torch
        from openpi.models import model as _model

        from raag.envs.libero.serving import sampling

        pol, n = self._policy, int(self._guide["n"])
        dev = pol._pytorch_device
        hand = np.asarray(obs.pop("__hand__"), np.float32)
        goal = np.asarray(obs.pop("__goal__"), np.float32)
        seed = int(obs.get("__noise_seed__", 0))
        inputs, noise0 = self._prepare(obs)
        noise = np.stack([noise0] + [np.random.default_rng(seed * 7919 + j).standard_normal(self._shape)
                                     .astype(np.float32) for j in range(1, n)])
        batched = jax.tree.map(lambda x: torch.from_numpy(np.asarray(x)[None]).to(dev), inputs)   # (one row: shared)
        rep = lambda a: torch.from_numpy(np.repeat(a[None], n, 0)).to(dev)  # noqa: E731
        x, cost = sampling.guided_sample(pol._model, dev, _model.Observation.from_dict(batched),
                                         torch.from_numpy(noise).to(dev), self._chunk, rep(hand), rep(goal),
                                         float(self._guide["step"]))
        best = int(torch.argmin(cost))
        return pol._output_transform({"state": batched["state"][0].float().cpu().numpy(),
                                      "actions": x[best].float().cpu().numpy()})

    def infer_raag_batch(self, obs_list: list[dict], kpad: int, pool=None) -> list[dict]:
        """Several clients' RAAG requests in one pass: the observations' prefixes encoded together, each repeated over
        its own seeds; always ``kpad`` observations (padded with the first), so a request's chunks depend only on its
        own observation and seeds. Every request carries the same number of seeds (BatchingServer groups them).
        -> per request: actions (row 0), cands (n, H, 7) in the environment's units, embed (z) if asked."""
        import jax
        import torch
        from openpi.models import model as _model

        from raag.envs.libero.serving import sampling

        pol = self._policy
        seeds = [[int(s) for s in np.asarray(o.pop("__seeds__")).reshape(-1)] for o in obs_list]
        want = [bool(o.pop("__embed__", False)) for o in obs_list]
        n_seed = len(seeds[0])
        assert all(len(s) == n_seed for s in seeds), "one pass, one number of seeds"
        for o, s in zip(obs_list, seeds):
            o["__noise_seed__"] = s[0]
        prepared = list(pool.map(self._prepare, obs_list)) if pool is not None else [self._prepare(o) for o in obs_list]
        n = len(prepared)
        kpad = max(int(kpad), n)
        rows, noise = [], []
        for i in range(kpad):
            j = i if i < n else 0
            rows.append(prepared[j][0])
            noise.append(prepared[j][1])
            noise += [np.random.default_rng(s).standard_normal(self._shape).astype(np.float32) for s in seeds[j][1:]]
        dev = pol._pytorch_device
        batched = jax.tree.map(lambda *xs: torch.from_numpy(np.stack([np.asarray(x) for x in xs])).to(dev), *rows)
        if not hasattr(self, "_raag_sample"):   # (RAAG_COMPILE=<mode>: torch.compile'd, as openpi compiles its own)
            mode = os.environ.get("RAAG_COMPILE", "")
            self._raag_sample = torch.compile(sampling.sample_n, mode=mode) if mode else sampling.sample_n
        x, z = self._raag_sample(pol._model, dev, _model.Observation.from_dict(batched),
                                 torch.from_numpy(np.stack(noise)).to(dev),
                                 num_steps=int(pol._sample_kwargs.get("num_steps", 10)))
        x = x.float().cpu().numpy().reshape(kpad, n_seed, *x.shape[1:])
        state = batched["state"].float().cpu().numpy()
        outs = []
        for i in range(n):
            cands = np.stack([np.asarray(pol._output_transform({"state": state[i], "actions": x[i, k]})["actions"])
                              for k in range(n_seed)])
            out = {"actions": cands[0], "cands": cands}
            if want[i]:
                out["embed"] = z[i].float().cpu().numpy()
            outs.append(out)
        return outs

    def _prepare(self, obs: dict) -> tuple[dict, np.ndarray]:
        """The request's input transform (pictures resized with padding, as openpi's LIBERO client) and its noise,
        drawn from its __noise_seed__."""
        import jax
        from openpi_client import image_tools

        for key in ("observation/image", "observation/wrist_image"):
            obs[key] = image_tools.convert_to_uint8(image_tools.resize_with_pad(obs[key], self._resize, self._resize))
        seed = int(obs.pop("__noise_seed__"))
        inputs = self._policy._input_transform(jax.tree.map(lambda x: x, obs))
        return inputs, np.random.default_rng(seed).standard_normal(self._shape).astype(np.float32)


def _action_stats(policy):
    """The actions' normalisation statistics of the policy's Unnormalize transform, and whether it unnormalises by
    quantiles (q01 / q99: pi0.5) or by mean and std (pi0)."""
    for tr in getattr(policy._output_transform, "transforms", [policy._output_transform]):
        stats = getattr(tr, "norm_stats", None)
        if stats is not None and "actions" in stats:
            return stats["actions"], bool(getattr(tr, "use_quantiles", True))
    raise ValueError("no Unnormalize transform with the actions' statistics in the policy's output transforms")


class BatchingServer:
    """openpi's websocket protocol with request batching: every connection's request goes into one queue; a worker
    thread takes what arrives within ``wait_ms`` of the first (at most ``batch``), answers RAAG's requests in one pass
    per number of seeds and anything else one at a time."""

    def __init__(self, served: SeededPolicy, host: str, port: int, metadata: dict, batch: int, wait_ms: float = 5.0):
        import queue
        from concurrent.futures import ThreadPoolExecutor

        self._served, self._host, self._port, self._metadata = served, host, port, metadata
        self._batch, self._wait = batch, wait_ms / 1000.0
        self._queue: queue.Queue = queue.Queue()
        self._pool = ThreadPoolExecutor(max_workers=4)  # input transforms (resize, tokenise) in parallel

    def serve_forever(self) -> None:
        import asyncio

        asyncio.run(self._run())

    async def _run(self) -> None:
        import asyncio
        import threading

        import websockets.asyncio.server as _server
        from openpi.serving.websocket_policy_server import _health_check

        self._loop = asyncio.get_running_loop()
        threading.Thread(target=self._worker, daemon=True).start()
        async with _server.serve(self._handler, self._host, self._port, compression=None, max_size=None,
                                 process_request=_health_check) as server:
            await server.serve_forever()

    async def _handler(self, websocket) -> None:
        import traceback

        import websockets
        import websockets.frames
        from openpi_client import msgpack_numpy

        packer = msgpack_numpy.Packer()
        await websocket.send(packer.pack(self._metadata))
        while True:
            try:
                obs = msgpack_numpy.unpackb(await websocket.recv())
                fut = self._loop.create_future()
                self._queue.put((obs, fut))
                await websocket.send(packer.pack(await fut))
            except websockets.ConnectionClosed:
                break
            except Exception:
                await websocket.send(traceback.format_exc())
                await websocket.close(code=websockets.frames.CloseCode.INTERNAL_ERROR,
                                      reason="Internal server error. Traceback included in previous frame.")
                raise

    def _reply(self, fut, result=None, error: BaseException | None = None) -> None:
        def settle():
            if not fut.done():
                fut.set_exception(error) if error is not None else fut.set_result(result)
        self._loop.call_soon_threadsafe(settle)

    def _worker(self) -> None:
        import queue
        import time

        while True:
            items = [self._queue.get()]
            deadline = time.monotonic() + self._wait
            while len(items) < self._batch:
                left = deadline - time.monotonic()
                if left <= 0:
                    break
                try:
                    items.append(self._queue.get(timeout=left))
                except queue.Empty:
                    break
            raag, single = {}, []
            for o, f in items:
                if "__seeds__" in o:                    # (RAAG's: grouped by their number of seeds)
                    raag.setdefault(int(np.asarray(o["__seeds__"]).size), []).append((o, f))
                else:
                    single.append((o, f))
            for group in raag.values():
                try:
                    outs = self._served.infer_raag_batch([o for o, _ in group], self._batch, self._pool)
                    for (_, f), out in zip(group, outs):
                        self._reply(f, out)
                except Exception as e:  # noqa: BLE001 - the clients get the error
                    logging.exception("batched RAAG inference failed")
                    for _, f in group:
                        self._reply(f, error=e)
            for o, f in single:
                try:
                    self._reply(f, self._served.infer(o))
                except Exception as e:  # noqa: BLE001
                    logging.exception("inference failed")
                    self._reply(f, error=e)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="pi05_libero")
    p.add_argument("--checkpoint", default=None, help="defaults to the <CONFIG>_CKPT path key of raag.paths "
                   "(PI05_LIBERO_CKPT, PI0_LIBERO_CKPT)")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--mem-fraction", default="0.40", help="XLA_PYTHON_CLIENT_MEM_FRACTION, should openpi start JAX")
    p.add_argument("--batch", type=int, default=1, help="RAAG's requests answered together, at most")
    p.add_argument("--guide-n", type=int, default=0, help="> 0: the pull (raag.envs.libero.serving.sampling) on "
                   "requests with a goal hand pose, this many chunks drawn each")
    p.add_argument("--guide-step", type=float, default=0.5, help="the pull's longest step per sampling step "
                   "(normalised units)")
    args = p.parse_args()
    os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", args.mem_fraction)
    logging.basicConfig(level=logging.INFO, force=True)

    from raag import paths

    os.environ.setdefault("OPENPI_DATA_HOME", paths.path("OPENPI_DATA_HOME"))   # (tokenizer cache; a launcher's wins)

    import time

    from openpi.policies import policy_config
    from openpi.training import config as _config

    cfg = _config.get_config(args.config)
    ckpt = args.checkpoint or paths.path(f"{args.config.upper()}_CKPT")
    policy = policy_config.create_trained_policy(cfg, ckpt)
    guide = {"n": args.guide_n, "step": args.guide_step} if args.guide_n > 0 else None
    served = SeededPolicy(policy, cfg.model.action_horizon, cfg.model.action_dim, guide=guide)

    # Warm RAAG's batched pass (compiled, cuBLAS initialised) before listening: an open port = ready.
    def warm(seed: int) -> dict:
        return {"observation/image": np.zeros((256, 256, 3), np.uint8),
                "observation/wrist_image": np.zeros((256, 256, 3), np.uint8),
                "observation/state": np.zeros(8, np.float64), "prompt": "warm up",
                "__seeds__": np.arange(3, dtype=np.int64) + seed, "__embed__": True}

    k = max(args.batch, 1)
    for _ in range(2):
        t0 = time.monotonic()
        served.infer_raag_batch([warm(i) for i in range(k)], k)
    logging.info("RAAG: %d requests x 3 seeds: %.0f ms per pass", k, 1000 * (time.monotonic() - t0))
    logging.info("serving %s from %s on port %d", args.config, ckpt, args.port)
    BatchingServer(served, "127.0.0.1", args.port, {"policy": args.config}, k).serve_forever()


if __name__ == "__main__":
    main()
