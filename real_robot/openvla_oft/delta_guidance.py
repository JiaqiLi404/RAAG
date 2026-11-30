"""Decoding of parallel discrete joint-delta OFT logits: the safe MAP chunk and RAAG guidance.

One VLA forward gives every ``(time, joint)`` distribution; guidance is a particle filter over
the horizon on top of those fixed logits.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

EnergyFunction = Callable[[np.ndarray], np.ndarray]
ACTION_SEMANTICS = "chunk_anchor_arm_delta_absolute_gripper_degrees"
DELTA_REFERENCE = "arm: action[t+h]-qpos[t]; gripper: absolute action[t+h]"


@dataclass(frozen=True)
class DeltaGuidanceConfig:
    """Settings of the particle posterior sampled after one OFT forward."""

    particles: int = 32
    branches_per_particle: int = 4
    beta: float = 2.0
    temperature: float = 1.0
    top_k: int = 32
    seed: int = 404

    def __post_init__(self) -> None:
        if self.particles < 1 or self.branches_per_particle < 1:
            raise ValueError("particles and branches_per_particle must be positive")
        if self.beta < 0.0 or self.temperature <= 0.0:
            raise ValueError(
                "beta must be non-negative and temperature must be positive"
            )
        if self.top_k < 0:
            raise ValueError("top_k must be non-negative")


@dataclass
class GuidedDeltaResult:
    """One decoded chunk and its diagnostics."""

    delta_actions: np.ndarray
    absolute_actions: np.ndarray
    token_indices: np.ndarray
    policy_log_probability: float
    energies: np.ndarray
    posterior_score: float
    retained_particles: list[int]
    raw_greedy_token_indices: np.ndarray | None = None
    constrained_token_count: int = 0


def _validate_inputs(
    logits: np.ndarray,
    bin_values: np.ndarray,
    current_q: np.ndarray,
    joint_min: np.ndarray,
    joint_max: np.ndarray,
    max_delta: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    logits = np.asarray(logits, dtype=np.float64)
    bin_values = np.asarray(bin_values, dtype=np.float64)
    current_q = np.asarray(current_q, dtype=np.float64).reshape(-1)
    joint_min = np.asarray(joint_min, dtype=np.float64).reshape(-1)
    joint_max = np.asarray(joint_max, dtype=np.float64).reshape(-1)
    max_delta = np.asarray(max_delta, dtype=np.float64).reshape(-1)
    if logits.ndim != 3:
        raise ValueError(f"action-bin logits must be (K,D,B), got {logits.shape}")
    horizon, action_dim, bins = logits.shape
    if bin_values.shape != (action_dim, bins):
        raise ValueError(
            f"bin_values must be ({action_dim},{bins}), got {bin_values.shape}"
        )
    for name, value in (
        ("current_q", current_q),
        ("joint_min", joint_min),
        ("joint_max", joint_max),
        ("max_delta", max_delta),
    ):
        if value.shape != (action_dim,):
            raise ValueError(
                f"{name} must have shape ({action_dim},), got {value.shape}"
            )
    if horizon < 1 or bins < 2 or not np.isfinite(logits).all():
        raise ValueError(
            "logits must contain at least one step, two bins, and finite values"
        )
    if not all(
        np.isfinite(value).all()
        for value in (bin_values, current_q, joint_min, joint_max, max_delta)
    ):
        raise ValueError("delta guidance inputs must be finite")
    if np.any(joint_min >= joint_max) or np.any(max_delta <= 0.0):
        raise ValueError("joint bounds and max_delta must define positive ranges")
    return logits, bin_values, current_q, joint_min, joint_max, max_delta


def action_log_probabilities(
    logits: np.ndarray, temperature: float = 1.0, top_k: int = 0
) -> np.ndarray:
    """Apply temperature/top-k and return normalized per-position log probabilities."""
    values = np.asarray(logits, dtype=np.float64) / float(temperature)
    bins = values.shape[-1]
    if top_k and top_k < bins:
        threshold = np.partition(values, bins - int(top_k), axis=-1)[
            ..., bins - int(top_k)
        ]
        values = np.where(values >= threshold[..., None], values, -np.inf)
    maximum = np.max(values, axis=-1, keepdims=True)
    shifted = values - maximum
    normalizer = np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
    return shifted - normalizer


def constrained_map_token_paths(
    logits: np.ndarray,
    bin_values: np.ndarray,
    current_q: np.ndarray,
    joint_min: np.ndarray,
    joint_max: np.ndarray,
    max_delta: np.ndarray,
) -> np.ndarray:
    """Maximum-probability token path of each joint within the envelope and jump limits (Viterbi)."""
    logits, bin_values, current_q, joint_min, joint_max, max_delta = _validate_inputs(
        logits, bin_values, current_q, joint_min, joint_max, max_delta
    )
    horizon, action_dim, bins = logits.shape
    paths = np.empty((horizon, action_dim), dtype=np.int64)

    for joint in range(action_dim):
        targets = bin_values[joint].copy()
        if joint < action_dim - 1:
            targets += current_q[joint]
        in_envelope = (targets >= joint_min[joint]) & (targets <= joint_max[joint])
        scores = np.where(
            in_envelope & (np.abs(targets - current_q[joint]) <= max_delta[joint]),
            logits[0, joint],
            -np.inf,
        )
        if not np.isfinite(scores).any():
            raise ValueError(
                f"no safe discrete token at step 0, joint {joint}; "
                f"q={current_q[joint]:.3f}, envelope="
                f"[{joint_min[joint]:.3f},{joint_max[joint]:.3f}], "
                f"max_jump={max_delta[joint]:.3f}"
            )

        backpointers = np.full((horizon, bins), -1, dtype=np.int64)
        transition_ok = (
            np.abs(targets[:, None] - targets[None, :]) <= max_delta[joint]
        )
        for step in range(1, horizon):
            candidates = scores[:, None] + logits[step, joint][None, :]
            candidates = np.where(transition_ok, candidates, -np.inf)
            previous = np.argmax(candidates, axis=0)
            next_scores = candidates[previous, np.arange(bins)]
            next_scores = np.where(in_envelope, next_scores, -np.inf)
            if not np.isfinite(next_scores).any():
                raise ValueError(
                    f"no safe discrete token path at step {step}, joint {joint}; "
                    f"max_jump={max_delta[joint]:.3f}"
                )
            backpointers[step] = previous
            scores = next_scores

        token = int(np.argmax(scores))
        paths[-1, joint] = token
        for step in range(horizon - 1, 0, -1):
            token = int(backpointers[step, token])
            paths[step - 1, joint] = token
    return paths


def map_delta_trajectory(
    logits: np.ndarray,
    bin_values: np.ndarray,
    current_q: np.ndarray,
    joint_min: np.ndarray,
    joint_max: np.ndarray,
    max_delta: np.ndarray,
) -> GuidedDeltaResult:
    """The highest-probability safe chunk: arm targets ``qpos[t] + delta``, gripper absolute."""
    logits, bin_values, current_q, joint_min, joint_max, max_delta = _validate_inputs(
        logits, bin_values, current_q, joint_min, joint_max, max_delta
    )
    log_probs = action_log_probabilities(logits)
    raw_greedy_token_indices = np.argmax(logits, axis=-1)
    token_indices = constrained_map_token_paths(
        logits, bin_values, current_q, joint_min, joint_max, max_delta
    )
    dims = np.arange(logits.shape[1])
    deltas = np.asarray(
        [bin_values[dims, token_indices[h]] for h in range(logits.shape[0])],
        dtype=np.float64,
    )
    absolute = deltas.copy()
    absolute[:, :-1] += current_q[None, :-1]
    command_steps = np.diff(np.vstack([current_q, absolute]), axis=0)
    if np.any(np.abs(command_steps) > max_delta[None, :]):
        bad = np.argwhere(np.abs(command_steps) > max_delta[None, :])[0]
        raise ValueError(
            f"constrained command jump exceeds safety limit at step {int(bad[0])}, "
            f"joint {int(bad[1])}"
        )
    if np.any((absolute < joint_min[None, :]) | (absolute > joint_max[None, :])):
        bad = np.argwhere(
            (absolute < joint_min[None, :]) | (absolute > joint_max[None, :])
        )[0]
        raise ValueError(
            f"constrained delta leaves joint envelope at step {int(bad[0])}, "
            f"joint {int(bad[1])}"
        )
    policy_logp = float(
        sum(log_probs[h, dims, token_indices[h]].sum() for h in range(logits.shape[0]))
    )
    return GuidedDeltaResult(
        delta_actions=deltas,
        absolute_actions=absolute,
        token_indices=token_indices,
        policy_log_probability=policy_logp,
        energies=np.full(logits.shape[0], np.nan),
        posterior_score=policy_logp,
        retained_particles=[1] * logits.shape[0],
        raw_greedy_token_indices=raw_greedy_token_indices,
        constrained_token_count=int(
            np.count_nonzero(token_indices != raw_greedy_token_indices)
        ),
    )


def guide_delta_trajectory(
    logits: np.ndarray,
    bin_values: np.ndarray,
    current_q: np.ndarray,
    joint_min: np.ndarray,
    joint_max: np.ndarray,
    max_delta: np.ndarray,
    energy_fn: EnergyFunction,
    config: DeltaGuidanceConfig,
) -> GuidedDeltaResult:
    """Sample the posterior ``log p_policy - beta * energy`` step by step over the horizon.

    Particles draw a six-joint target per step from the fixed OFT logits, score it with the
    caller's energy and are resampled; the safe MAP path is always kept as one particle.
    """
    logits, bin_values, current_q, joint_min, joint_max, max_delta = _validate_inputs(
        logits, bin_values, current_q, joint_min, joint_max, max_delta
    )
    horizon, action_dim, bins = logits.shape
    # top_k shapes the proposal only; the posterior scores the full policy distribution.
    policy_log_probs = action_log_probabilities(logits, config.temperature, 0)
    proposal_log_probs = action_log_probabilities(
        logits, config.temperature, config.top_k
    )
    proposal_probabilities = np.exp(proposal_log_probs)
    safe_map_path = constrained_map_token_paths(
        logits, bin_values, current_q, joint_min, joint_max, max_delta
    )
    rng = np.random.default_rng(config.seed)

    q = current_q[None, :]
    deltas_hist = np.zeros((1, horizon, action_dim), dtype=np.float64)
    tokens_hist = np.zeros((1, horizon, action_dim), dtype=np.int64)
    energies_hist = np.full((1, horizon), np.nan, dtype=np.float64)
    policy_logp = np.zeros(1, dtype=np.float64)
    scores = np.zeros(1, dtype=np.float64)
    retained: list[int] = []
    dims = np.arange(action_dim)
    target_values = bin_values.copy()
    target_values[:-1] += current_q[:-1, None]
    safe_parent = 0

    for step in range(horizon):
        parent_count = len(q)
        feasible = np.empty((parent_count, action_dim, bins), dtype=bool)
        for dim in range(action_dim):
            targets = target_values[dim]
            feasible[:, dim] = (
                (targets[None, :] >= joint_min[dim])
                & (targets[None, :] <= joint_max[dim])
                & (
                    np.abs(targets[None, :] - q[:, dim, None])
                    <= max_delta[dim]
                )
            )
        eligible = np.flatnonzero(np.all(np.any(feasible, axis=2), axis=1))
        if len(eligible) == 0:
            raise RuntimeError(
                f"RAAG delta decoder has no safe token path at step {step}"
            )
        if safe_parent not in eligible:
            raise RuntimeError(
                f"RAAG safe-MAP backbone became infeasible at step {step}"
            )
        # The single parent of step 0 expands to the full particle budget.
        branches = (
            max(int(config.branches_per_particle), int(config.particles))
            if step == 0
            else int(config.branches_per_particle)
        )
        parent_indices = np.repeat(eligible, branches)
        expansion_count = len(parent_indices)
        token_indices = np.empty((expansion_count, action_dim), dtype=np.int64)
        for dim in range(action_dim):
            for parent in eligible:
                rows = np.flatnonzero(parent_indices == parent)
                allowed = feasible[parent, dim]
                weights = proposal_probabilities[step, dim] * allowed
                # No feasible top-k token: sample the policy restricted to the feasible set.
                if not np.any(weights > 0.0):
                    allowed_log_probs = np.where(
                        allowed, policy_log_probs[step, dim], -np.inf
                    )
                    weights = np.exp(
                        allowed_log_probs - np.max(allowed_log_probs)
                    )
                weights /= weights.sum()
                token_indices[rows, dim] = rng.choice(
                    bins, size=len(rows), p=weights
                )

        # Particle 0 follows the safe MAP path.
        parent_indices[0] = safe_parent
        token_indices[0] = safe_map_path[step]

        deltas = bin_values[dims[None, :], token_indices]
        q_next = deltas.copy()
        q_next[:, :-1] += current_q[None, :-1]
        command_steps = q_next - q[parent_indices]
        valid = np.all(np.abs(command_steps) <= max_delta[None, :], axis=1)
        valid &= np.all(q_next >= joint_min[None, :], axis=1)
        valid &= np.all(q_next <= joint_max[None, :], axis=1)
        if not np.any(valid):
            raise RuntimeError(
                f"RAAG delta decoder has no safe particle at step {step}"
            )

        step_logp = policy_log_probs[
            step, dims[None, :], token_indices
        ].sum(axis=1)
        next_policy_logp = policy_logp[parent_indices] + step_logp
        energy = np.asarray(energy_fn(q_next), dtype=np.float64).reshape(-1)
        if energy.shape != (expansion_count,) or not np.isfinite(energy[valid]).all():
            raise ValueError(
                "energy_fn must return one finite scalar per valid particle"
            )
        # Posterior: the parent's score plus this step's policy log-probability minus beta * energy.
        next_scores = scores[parent_indices] + step_logp - float(config.beta) * energy
        next_scores[~valid] = -np.inf

        valid_indices = np.flatnonzero(valid)
        best = int(valid_indices[np.argmax(next_scores[valid_indices])])
        keep_count = min(int(config.particles), len(valid_indices))
        if keep_count == 1:
            chosen = np.asarray([0], dtype=np.int64)
        else:
            mandatory = [best] if best == 0 else [best, 0]
            pool = valid_indices[~np.isin(valid_indices, mandatory)]
            pool_scores = next_scores[pool]
            sample_count = keep_count - len(mandatory)
            if sample_count:
                pool_weights = np.exp(
                    np.clip(pool_scores - np.max(pool_scores), -700.0, 0.0)
                )
                pool_weights = np.maximum(
                    pool_weights, np.finfo(np.float64).tiny
                )
                pool_weights /= pool_weights.sum()
                sampled = rng.choice(
                    pool,
                    size=sample_count,
                    replace=False,
                    p=pool_weights,
                )
            else:
                sampled = np.empty(0, dtype=np.int64)
            chosen = np.concatenate(
                (np.asarray(mandatory, dtype=np.int64), sampled)
            )

        next_deltas_hist = deltas_hist[parent_indices].copy()
        next_tokens_hist = tokens_hist[parent_indices].copy()
        next_energies_hist = energies_hist[parent_indices].copy()
        next_deltas_hist[:, step] = deltas
        next_tokens_hist[:, step] = token_indices
        next_energies_hist[:, step] = energy
        q = q_next[chosen]
        deltas_hist = next_deltas_hist[chosen]
        tokens_hist = next_tokens_hist[chosen]
        energies_hist = next_energies_hist[chosen]
        policy_logp = next_policy_logp[chosen]
        scores = next_scores[chosen]
        safe_parent = int(np.flatnonzero(chosen == 0)[0])
        retained.append(len(chosen))

    winner = int(np.argmax(scores))
    deltas = deltas_hist[winner]
    absolute = deltas.copy()
    absolute[:, :-1] += current_q[None, :-1]
    return GuidedDeltaResult(
        delta_actions=deltas,
        absolute_actions=absolute,
        token_indices=tokens_hist[winner],
        policy_log_probability=float(policy_logp[winner]),
        energies=energies_hist[winner],
        posterior_score=float(scores[winner]),
        retained_particles=retained,
        raw_greedy_token_indices=np.argmax(logits, axis=-1),
        constrained_token_count=int(
            np.count_nonzero(tokens_hist[winner] != np.argmax(logits, axis=-1))
        ),
    )
