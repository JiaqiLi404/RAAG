"""PutOnPlate25 episode-id arithmetic and the ManiSkill output root.

Within a split (the env's ``obj_set``) an episode id is mixed-radix: carrot = eid // cstride,
scene = (eid // sstride) % n_scenes, position = (eid % sstride) // 4, quaternion = eid % 4 (784 positions x 4
quaternions per cell). train: carrots 0-15 x scenes 0-15; test: carrots 16-24 x scenes 16-20 (global ids).
"""
from __future__ import annotations

from raag import paths

ENV_ID = "PutOnPlateInScene25Main-v3"
DATASET = "maniskill_25main"

# split -> (n_carrots, n_scenes, carrot_offset, scene_offset); the env adds the offsets when decoding
_SPLITS = {"train": (16, 16, 0, 0), "test": (9, 5, 16, 16), "all": (25, 21, 0, 0)}
_L1, _L2, _LP = 784, 4, 1  # xyz positions, quaternions, lp


def _strides(split: str):
    lc, lo, lc_off, lo_off = _SPLITS[split]
    return lc, lo, _LP * lo * _L1 * _L2, _L1 * _L2, lc_off, lo_off  # lc, lo, cstride, sstride, lc_off, lo_off


def random_cell_eids(split: str, n_tries: int, seed: int = 0):
    """Per (carrot, scene) cell, n_tries episode ids with a random position and quaternion, from a fixed seed (a
    resumed collector draws the same ids). Returns [((global_carrot, global_scene), [eid, ...]), ...]."""
    import torch
    lc, lo, cstride, sstride, lc_off, lo_off = _strides(split)
    gen = torch.Generator().manual_seed(seed)
    cells = []
    for c in range(lc):
        for s in range(lo):
            base = c * cstride + s * sstride
            pos = torch.randint(0, _L1, (n_tries,), generator=gen).tolist()
            quat = torch.randint(0, _L2, (n_tries,), generator=gen).tolist()
            eids = [base + p * _L2 + q for p, q in zip(pos, quat)]
            cells.append(((c + lc_off, s + lo_off), eids))
    return cells


def grid_dims(split: str):
    """(n_carrots, n_scenes, carrot_offset, scene_offset) of a split."""
    lc, lo, _, _, lc_off, lo_off = _strides(split)
    return lc, lo, lc_off, lo_off


def targeted_eid(carrot: int, overlay: int, split: str, rng) -> int:
    """An episode id that decodes to (carrot, overlay) (global ids) with a random position and quaternion."""
    lc, lo, cstride, sstride, lc_off, lo_off = _strides(split)
    return ((carrot - lc_off) * cstride + (overlay - lo_off) * sstride
            + int(rng.integers(0, _L1)) * _L2 + int(rng.integers(0, _L2)))


def memory_root() -> str:
    """outputs/memory/maniskill_25main."""
    return paths.memory_root(DATASET)
