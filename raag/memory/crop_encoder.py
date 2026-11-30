"""Frozen DINOv2-small crop embeddings for the grasp stage of policies without their own vision-embedding API
(the SIMPLER policies). The bank backfill (``raag.memory.embed_crops``) and the online query
(``PolicyAdapter.encode_crops``) both use this module, so memory and live crops are preprocessed identically.
"""
from __future__ import annotations

import numpy as np

_ENC = None  # (model, device) singleton — load once per process


def _load():
    global _ENC
    if _ENC is None:
        import torch
        from transformers import Dinov2Model

        from raag import paths
        m = Dinov2Model.from_pretrained(paths.path("DINOV2_SMALL"))
        m.eval()
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        _ENC = (m.to(dev), dev)
    return _ENC


_MEAN = (0.485, 0.456, 0.406)   # ImageNet norm (DINOv2 default preprocessing)
_STD = (0.229, 0.224, 0.225)


def encode_crops(crops, batch=64):
    """(T, H, W, 3) uint8 RGB crops -> (T, 384) float32 CLS embeddings (frozen DINOv2-small).

    Resize straight to 224x224 bilinear (no center-crop: the collector's gripper-centered crop IS the
    framing), ImageNet-normalize, CLS token. L2-normalization happens downstream (GraspIndex)."""
    import torch
    m, dev = _load()
    x = np.asarray(crops)
    if x.ndim == 3:
        x = x[None]
    mean = torch.tensor(_MEAN, device=dev).view(1, 3, 1, 1)
    std = torch.tensor(_STD, device=dev).view(1, 3, 1, 1)
    out = []
    with torch.no_grad():
        for i in range(0, len(x), int(batch)):
            xb = torch.from_numpy(np.ascontiguousarray(x[i:i + int(batch)])).to(dev)
            xb = xb.permute(0, 3, 1, 2).float().div_(255.0)
            xb = torch.nn.functional.interpolate(xb, size=(224, 224), mode="bilinear", align_corners=False)
            xb = (xb - mean) / std
            e = m(pixel_values=xb).last_hidden_state[:, 0]
            out.append(e.float().cpu().numpy())
    return np.concatenate(out, 0).astype(np.float32)
