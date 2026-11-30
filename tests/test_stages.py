"""Stage arithmetic that must stay bit-identical, and the stages' input checks.

    pytest tests/test_stages.py
"""
from __future__ import annotations

import numpy as np
import pytest

from raag.core.geometry import quat_rotate
from raag.method.localize_guide import _fuse_xyz
from raag.method.transport_guide import _obj_in_gripper


def test_linear_fusion_keeps_its_float32_arithmetic():
    """_fuse_xyz("linear") on a float32 chunk equals the blend as LocalizeGuide always computed it, bit for bit."""
    rng = np.random.default_rng(0)
    for _ in range(200):
        v = rng.normal(scale=0.02, size=(8, 7)).astype(np.float32)
        u = rng.normal(scale=0.02, size=3)
        w = float(np.clip(rng.uniform(-0.2, 1.2), 0.0, 1.0))
        expected = ((1.0 - w) * v[:, :3] + w * u[None, :3]).astype(np.float32)
        got = _fuse_xyz("linear", v[:, :3], u[:3], w).astype(np.float32)
        assert np.array_equal(got, expected)


def test_an_unknown_fusion_form_is_an_error():
    with pytest.raises(ValueError, match="fuse mode"):
        _fuse_xyz("servo", np.zeros((2, 3)), np.zeros(3), 0.5)


def test_the_object_in_the_gripper_frame_is_unchanged():
    """_obj_in_gripper (now through dxyz_of) equals the conjugate rotation it computed directly, bit for bit."""
    rng = np.random.default_rng(1)
    for dtype in (np.float32, np.float64):
        for _ in range(200):
            q = rng.normal(size=4)
            eef = np.concatenate([rng.normal(size=3), q / np.linalg.norm(q)]).astype(dtype)
            obj = rng.normal(size=3).astype(dtype)
            p = np.asarray(eef, float)
            expected = quat_rotate(np.array([p[3], -p[4], -p[5], -p[6]], float), np.asarray(obj, float)[:3] - p[:3])
            assert np.array_equal(_obj_in_gripper(eef, obj), expected)


def test_confidence_gate_terms(monkeypatch, tmp_path):
    """c_ret = tau / (D + tau); c_risk = d / (d + tau_emb), d the mean distance to the K=2 nearest anchors and
    tau_emb the 95th percentile of the anchors' leave-one-trajectory-out distances; RAAG_CG names the terms."""
    from raag.method import gate

    assert gate.retrieval_confidence(1.0, 1.0) == 0.5
    assert gate.retrieval_confidence(float("inf"), 1.0) == 0.0 and gate.retrieval_confidence(-1.0, 1.0) == 0.0
    anchors = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 2.0], [3.0, 0.0]])
    assert gate.knn_distance([0.0, 0.0], anchors, k=2) == pytest.approx(0.5)
    assert gate.knn_distance([0.0, 0.0], anchors, k=2, exclude=[True, False, False, False]) == pytest.approx(1.5)
    traj = np.array([0, 0, 1, 1])
    loo = [gate.knn_distance(anchors[i], anchors, 2, exclude=traj == traj[i]) for i in range(4)]
    assert gate.calibrate_tau_emb(anchors, traj) == pytest.approx(np.percentile(loo, 95.0))
    path = tmp_path / "anchors.npz"
    np.savez(path, anchors=anchors, traj=traj)
    risk = gate.PolicyRisk(str(path))
    c, d = risk([0.0, 0.0])
    assert d == pytest.approx(0.5) and c == pytest.approx(0.5 / (0.5 + risk.tau))
    for value, mode in (("joint", "joint"), ("RET", "ret"), ("risk", "risk"), ("off", ""), ("", "")):
        monkeypatch.setenv("RAAG_CG", value)
        assert gate.cg_mode() == mode


def test_an_unknown_localize_key_is_an_error(monkeypatch):
    from raag.method.localize import LocalizeIndex

    bank = type("Bank", (), {"paths": [], "__len__": lambda self: 0})()   # an empty bank
    monkeypatch.setenv("RAAG_LOCALIZE_KEY", "iou")
    with pytest.raises(ValueError, match="RAAG_LOCALIZE_KEY"):
        LocalizeIndex(bank)
    monkeypatch.setenv("RAAG_LOCALIZE_KEY", "emb")
    assert LocalizeIndex(bank).key == "emb"
    assert LocalizeIndex(bank, reference="tgt").key == "relational"   # transport always retrieves relationally
