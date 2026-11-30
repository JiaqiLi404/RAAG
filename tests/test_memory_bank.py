"""MemoryBank's restrictions of the bank: per_cell (the first n successes of every object/scene case) and subsample
(every sample of n cells drawn by a seed).

    pytest tests/test_memory_bank.py
"""
from __future__ import annotations

from raag.memory.bank import MemoryBank


def _bank(paths):
    b = MemoryBank.__new__(MemoryBank)
    b.paths, b.tag, b.split = sorted(paths), "t", "train"
    return b


def test_per_cell_keeps_the_first_success_of_every_cell():
    b = _bank(["/m/c00_s00/mem0_eid241.npz", "/m/c00_s00/mem1_eid1919.npz", "/m/c00_s00/mem2_eid1858.npz",
               "/m/c00_s01/mem10_eid7.npz", "/m/c00_s01/mem2_eid9.npz", "/m/c01_s00/mem0_eid5.npz"])
    assert b.per_cell(1) == 3
    assert b.paths == ["/m/c00_s00/mem0_eid241.npz", "/m/c00_s01/mem2_eid9.npz", "/m/c01_s00/mem0_eid5.npz"]


def test_per_cell_two_keeps_collection_order():
    b = _bank(["/m/c00_s00/mem0_eid241.npz", "/m/c00_s00/mem1_eid1919.npz", "/m/c00_s00/mem2_eid1858.npz"])
    assert b.per_cell(2) == 2 and [p[-15:] for p in b.paths] == ["mem0_eid241.npz", "em1_eid1919.npz"]


def test_subsample_keeps_whole_cells_drawn_by_the_seed():
    paths = [f"/m/c{c:02d}_s00/mem{k}_eid{10 * c + k}.npz" for c in range(6) for k in range(3)]
    a, b, c = _bank(paths), _bank(paths), _bank(paths)
    assert a.subsample(n_cells=2, seed=0) == 6 and b.subsample(n_cells=2, seed=0) == 6
    assert a.paths == b.paths and len(a.cells()) == 2 and all(n == 3 for n in a.cells().values())
    c.subsample(n_cells=2, seed=1)
    assert len(c.cells()) == 2
    assert _bank(paths).subsample() == 18   # n_cells None: the whole bank
