"""The sampling of an openpi PyTorch flow model (pi0, pi0.5) on the policy server, for RAAG's requests.

openpi's flow: x_t = t·noise + (1 − t)·actions, sampled from t = 1 down to 0 in num_steps Euler steps of
dt = −1/num_steps; at time t the final chunk is estimated as x̂ = x_t − t·v_t. A request's rows share its prefix
(pictures, words, state): it is encoded once and its key-value cache repeated over them.

    sample_n       RAAG's request: a chunk per row of noise, nothing pulled, and the prefix embedding z (the gate's
                   policy-confidence input: the prefix's last hidden states mean-pooled over its valid tokens)
    guided_sample  RAAG's pull: every step's x̂ moved at most `step` down the distance of the hand's poses (ChunkToHand)
                   to the client's goal pose, v' = (x_t − x̂') / t; the row ending nearest the goal kept by the caller
    inject_sample  the RtS-style baseline: a retrieved chunk noised to t0 and denoised from there
"""
from __future__ import annotations

import numpy as np
import torch

from raag.envs.libero import HAND

HAND_POINTS = torch.tensor(HAND, dtype=torch.float32)   # the gripper's points (pose_cost)
EXECUTED = 5        # steps of a chunk the LIBERO client carries out before asking again (openpi's replan_steps)


def axis_angle_to_matrix(r: torch.Tensor) -> torch.Tensor:
    """(..., 3) axis-angle -> (..., 3, 3), differentiable (Rodrigues)."""
    th = torch.linalg.norm(r, dim=-1, keepdim=True).clamp_min(1e-9)
    k = r / th
    K = torch.zeros(*r.shape[:-1], 3, 3, dtype=r.dtype, device=r.device)
    K[..., 0, 1], K[..., 0, 2], K[..., 1, 0] = -k[..., 2], k[..., 1], k[..., 2]
    K[..., 1, 2], K[..., 2, 0], K[..., 2, 1] = -k[..., 0], -k[..., 1], k[..., 0]
    s, c = torch.sin(th)[..., None], torch.cos(th)[..., None]
    eye = torch.eye(3, dtype=r.dtype, device=r.device).expand(K.shape)
    return eye + s * K + (1 - c) * (K @ K)


class ChunkToHand:
    """A normalised action chunk -> the gripper site's place and rotation after its first EXECUTED steps: LIBERO's
    controller (robosuite OSC_POSE, delta) moves the site by gain_pos·a[:3] and turns it by exp(gain_rot·a[3:6]) in
    world axes each step."""

    def __init__(self, q01: np.ndarray, q99: np.ndarray, gain_pos: float, gain_rot: float, device, *,
                 quantile: bool = True, mean: np.ndarray | None = None, std: np.ndarray | None = None):
        self.quantile = quantile                  # (pi0.5: quantile normalisation; pi0: mean and std)
        if quantile:
            self.q01 = torch.as_tensor(np.asarray(q01, np.float32)[:6], device=device)
            self.span = torch.as_tensor((np.asarray(q99, np.float32) - np.asarray(q01, np.float32))[:6] + 1e-6,
                                        device=device)
        else:
            self.mean = torch.as_tensor(np.asarray(mean, np.float32)[:6], device=device)
            self.std = torch.as_tensor(np.asarray(std, np.float32)[:6] + 1e-6, device=device)
        self.gp, self.gr = gain_pos, gain_rot

    def __call__(self, x0: torch.Tensor, p0: torch.Tensor, R0: torch.Tensor):
        x = x0[:, :EXECUTED, :6].float()
        a = (x + 1.0) / 2.0 * self.span + self.q01 if self.quantile else x * self.std + self.mean   # (B, h, 6), env units
        p, R = p0, R0
        for k in range(EXECUTED):
            p = p + self.gp * a[:, k, :3]
            R = axis_angle_to_matrix(self.gr * a[:, k, 3:6]) @ R
        return p, R


def pose_cost(p: torch.Tensor, R: torch.Tensor, gp: torch.Tensor, gR: torch.Tensor) -> torch.Tensor:
    """Mean distance (m) between the gripper's points at (p, R) and at the goal (gp, gR), per row."""
    H = HAND_POINTS.to(p.device)
    a = H @ R.transpose(-1, -2) + p[:, None]
    b = H @ gR.transpose(-1, -2) + gp[:, None]
    return torch.linalg.norm(a - b, dim=-1).mean(-1)


def repeat_cache(cache, n: int):
    """A prefix key-value cache of one row -> n rows (the particles share their request's prefix)."""
    if hasattr(cache, "batch_repeat_interleave"):
        cache.batch_repeat_interleave(n)
        return cache
    return tuple(tuple(t.repeat_interleave(n, dim=0) for t in layer) for layer in cache)


def _prefix(model, observation, bsize: int):
    """The observations' prefix encoded once; its cache, pad masks and state repeated over bsize rows
    (observation-major) -> (state, pad masks, cache)."""
    from openpi.models_pytorch.pi0_pytorch import make_att_2d_masks

    images, img_masks, lang_tokens, lang_masks, state = model._preprocess_observation(observation, train=False)
    prefix_embs, prefix_pad_masks, prefix_att_masks = model.embed_prefix(images, img_masks, lang_tokens, lang_masks)
    prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
    prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
    prefix_att_2d_masks_4d = model._prepare_attention_masks_4d(prefix_att_2d_masks)
    model.paligemma_with_expert.paligemma.language_model.config._attn_implementation = "eager"  # noqa: SLF001
    _, past_key_values = model.paligemma_with_expert.forward(attention_mask=prefix_att_2d_masks_4d,
                                                             position_ids=prefix_position_ids, past_key_values=None,
                                                             inputs_embeds=[prefix_embs, None], use_cache=True)
    k = state.shape[0]
    if bsize > k:
        past_key_values = repeat_cache(past_key_values, bsize // k)
        prefix_pad_masks = prefix_pad_masks.repeat_interleave(bsize // k, 0)
        state = state.repeat_interleave(bsize // k, 0)
    return state, prefix_pad_masks, past_key_values


def _denoise(model, device, prefix, x_t: torch.Tensor, t0: float, num_steps: int, pull=None) -> torch.Tensor:
    """Euler steps from time t0 down to 0; pull(x_t, v_t, time) -> the step's velocity, if given."""
    state, pad, cache = prefix
    bsize = x_t.shape[0]
    dt = -1.0 / num_steps
    time = float(t0)
    while time >= -dt / 2:
        v_t = model.denoise_step(state, pad, cache, x_t, torch.full((bsize,), time, dtype=torch.float32, device=device))
        if pull is not None:
            v_t = pull(x_t, v_t, time)
        x_t = x_t + dt * v_t
        time += dt
    return x_t


def inject_sample(model, device, observation, x_t0: torch.Tensor, t0: float, num_steps: int = 10) -> torch.Tensor:
    """openpi PI0Pytorch.sample_actions started from x_t0 at time t0 instead of from noise at 1: the RtS-style
    baseline (arXiv 2605.10094). The observation may be one row for all the rows of x_t0."""
    prefix = _prefix(model, observation, x_t0.shape[0])
    with torch.no_grad():
        return _denoise(model, device, prefix, x_t0, t0, num_steps)


@torch.no_grad()
def guided_sample(model, device, observation, noise: torch.Tensor, chunk: ChunkToHand, hand: torch.Tensor,
                  goal: torch.Tensor, step: float, num_steps: int = 10) -> tuple[torch.Tensor, torch.Tensor]:
    """openpi PI0Pytorch.sample_actions with the pull (rows = particles; hand (B, 12): place and row-major rotation;
    goal (B, 13): place, rotation, opening) -> the chunks (B, H, D) and each one's final cost (B,). The observation may
    be one row for all the particles."""
    prefix = _prefix(model, observation, noise.shape[0])
    p0, R0 = hand[:, :3].float(), hand[:, 3:12].float().reshape(-1, 3, 3)
    gp, gR = goal[:, :3].float(), goal[:, 3:12].float().reshape(-1, 3, 3)

    def pull(x_t, v_t, time):
        x0 = (x_t - time * v_t).float()
        with torch.enable_grad():
            x0g = x0.detach().requires_grad_(True)
            p, R = chunk(x0g, p0, R0)
            cost = pose_cost(p, R, gp, gR)
            (g,) = torch.autograd.grad(cost.sum(), x0g)
        g[..., 6:] = 0.0                                   # only the hand's motion, not the gripper or padding
        norm = torch.linalg.norm(g.flatten(1), dim=1).clamp_min(1e-9)
        length = torch.clamp(cost.detach() / norm, max=step)    # (no overshoot past the goal)
        x0 = x0 - (length / norm)[:, None, None] * g        # a step down the cost, per row
        return ((x_t.float() - x0) / time).to(v_t.dtype)

    x_t = _denoise(model, device, prefix, noise, 1.0, num_steps, pull if step > 0 else None)
    p, R = chunk(x_t.float(), p0, R0)
    return x_t, pose_cost(p, R, gp, gR)


@torch.no_grad()
def sample_n(model, device, observation, noise: torch.Tensor, num_steps: int = 10) -> tuple[torch.Tensor, torch.Tensor]:
    """openpi PI0Pytorch.sample_actions for the rows of ``noise`` (B, H, D) on K observations (K rows, K dividing B;
    observation-major: rows k*B/K .. (k+1)*B/K - 1 are observation k's). -> the chunks (B, H, D), normalised as the
    model gives them, and z (K, D_model)."""
    from openpi.models_pytorch.pi0_pytorch import make_att_2d_masks

    bsize = noise.shape[0]
    images, img_masks, lang_tokens, lang_masks, state = model._preprocess_observation(observation, train=False)
    prefix_embs, prefix_pad_masks, prefix_att_masks = model.embed_prefix(images, img_masks, lang_tokens, lang_masks)
    prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
    prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
    prefix_att_2d_masks_4d = model._prepare_attention_masks_4d(prefix_att_2d_masks)
    model.paligemma_with_expert.paligemma.language_model.config._attn_implementation = "eager"  # noqa: SLF001
    (prefix_out, _), past_key_values = model.paligemma_with_expert.forward(
        attention_mask=prefix_att_2d_masks_4d, position_ids=prefix_position_ids, past_key_values=None,
        inputs_embeds=[prefix_embs, None], use_cache=True)
    valid = prefix_pad_masks.to(prefix_out.dtype)[..., None]                # (K, L, 1)
    z = (prefix_out.float() * valid.float()).sum(1) / valid.float().sum(1).clamp_min(1.0)
    k = state.shape[0]
    assert bsize % k == 0, f"{bsize} rows of noise for {k} observations"
    if bsize > k:                                                           # (each observation's prefix for its rows)
        past_key_values = repeat_cache(past_key_values, bsize // k)
        prefix_pad_masks = prefix_pad_masks.repeat_interleave(bsize // k, 0)
        state = state.repeat_interleave(bsize // k, 0)
    dt = -1.0 / num_steps
    x_t = noise
    time = 1.0
    while time >= -dt / 2:
        v_t = model.denoise_step(state, prefix_pad_masks, past_key_values, x_t,
                                 torch.full((bsize,), time, dtype=torch.float32, device=device))
        x_t = x_t + dt * v_t
        time += dt
    return x_t, z
