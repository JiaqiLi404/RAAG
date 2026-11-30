"""Pure image / mask geometry ops for relational memory — env- and model-agnostic.

Used by SceneAdapters (sim GT masks or, on real robots, SAM masks) and by the video overlay.
No project-specific imports.
"""
from __future__ import annotations

import numpy as np

try:
    import torch
except Exception:  # torch optional for pure-numpy callers
    torch = None


def to_np(x):
    if torch is not None and torch.is_tensor(x):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def project(K, E, xyz):
    """World xyz -> (u_px, v_px, depth) or None if behind the camera. K[3,3], E[3,4] world->cam (OpenCV)."""
    Xc = E @ np.array([xyz[0], xyz[1], xyz[2], 1.0], np.float64)
    if abs(Xc[2]) < 1e-9:
        return None
    uv = K @ Xc
    return float(uv[0] / uv[2]), float(uv[1] / uv[2]), float(Xc[2])


def backproject_to_plane(K, E, px, py, plane_z):
    """Pixel (px,py) -> world (x,y) where its camera ray pierces the plane z=plane_z (the inverse of project()
    for a point of known height); None for a ray parallel to the plane."""
    R, t = E[:, :3], E[:, 3]
    C = -R.T @ t                                  # camera center in world
    ray = R.T @ (np.linalg.inv(K) @ np.array([px, py, 1.0], float))
    if abs(ray[2]) < 1e-9:
        return None
    s = (plane_z - C[2]) / ray[2]
    return (C + s * ray)[:2]


def mask_centroid_pixel(mask):
    """Centroid (mean pixel coordinates) over the entire object mask."""
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return None
    return float(np.mean(xs)), float(np.mean(ys))


def mask_geom(mask):
    """Normalized center (u,v in [0,1]), area frac, bbox (w,h frac), principal-axis theta, pixel center, n_px.
    None for a missing / non-2D / empty mask (e.g. a fully gripper-occluded object -> annotate passes None)."""
    if mask is None:
        return None
    mask = np.asarray(mask)
    if mask.ndim != 2 or mask.size == 0:
        return None
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return None
    H, W = mask.shape
    cx, cy = float(xs.mean()), float(ys.mean())
    pts = np.stack([xs - cx, ys - cy], 0).astype(np.float64)
    cov = (pts @ pts.T) / max(xs.size, 1)
    evals, evecs = np.linalg.eigh(cov)
    major = evecs[:, int(np.argmax(evals))]
    lo, hi = float(min(evals)), float(max(evals))
    elong = float(1.0 - (lo / hi) ** 0.5) if hi > 1e-9 else 0.0   # 0=round, ~1=long sliver (PCA axis-length ratio)
    return {
        "center_uv": (cx / W, cy / H),
        "area": xs.size / float(H * W),
        "bbox_wh": ((xs.max() - xs.min() + 1) / W, (ys.max() - ys.min() + 1) / H),
        "theta": float(np.arctan2(major[1], major[0])),
        "elong": elong,
        "px": (cx, cy),
        "n_px": int(xs.size),
    }


def mask_table_orientation(mask, K, E, table_z, n_px_span=8.0):
    """The object's long-axis angle in the table plane: the mask's major axis back-projected onto the table.
    Returns (angle_rad in [-pi/2, pi/2), elong in [0, 1]; ~0 round, the angle then meaningless), None without a
    mask."""
    g = mask_geom(mask)
    if g is None:
        return None
    cx, cy = g["px"]
    dx, dy = np.cos(g["theta"]), np.sin(g["theta"])
    p1 = backproject_to_plane(K, E, cx + n_px_span * dx, cy + n_px_span * dy, table_z)
    p2 = backproject_to_plane(K, E, cx - n_px_span * dx, cy - n_px_span * dy, table_z)
    if p1 is None or p2 is None:
        return None
    angle = float(np.arctan2(p2[1] - p1[1], p2[0] - p1[0]))
    angle = (angle + np.pi / 2.0) % np.pi - np.pi / 2.0    # wrap to [-pi/2, pi/2): axis (180-sym)
    return angle, float(g["elong"])


def phi16(mask, n=16):
    """Texture-free low-res shape: bbox-crop the mask and nearest-resample to n x n binary."""
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return np.zeros((n, n), np.uint8)
    crop = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = crop.shape
    ri = np.linspace(0, h - 1, n).round().astype(int)
    ci = np.linspace(0, w - 1, n).round().astype(int)
    return crop[ri][:, ci].astype(np.uint8)


def outline(mask):
    """Boolean boundary = mask minus its 4-neighbour erosion (no scipy)."""
    e = mask.copy()
    e[1:, :] &= mask[:-1, :]
    e[:-1, :] &= mask[1:, :]
    e[:, 1:] &= mask[:, :-1]
    e[:, :-1] &= mask[:, 1:]
    return mask & ~e


def _dilate1(mask):
    """1-pixel 4-neighbour dilation (no scipy), mirroring outline()'s neighbour convention."""
    m = mask.copy()
    m[1:, :] |= mask[:-1, :]
    m[:-1, :] |= mask[1:, :]
    m[:, 1:] |= mask[:, :-1]
    m[:, :-1] |= mask[:, 1:]
    return m


def masks_touch(a, b):
    """True if boolean masks a, b overlap or are 4-adjacent (the gripper occludes / touches a reference object):
    the occlusion test of both memory collection and online grounding."""
    a = np.asarray(a, bool) if a is not None else None
    b = np.asarray(b, bool) if b is not None else None
    if a is None or b is None or not a.any() or not b.any():
        return False
    return bool((_dilate1(a) & b).any())


def occlusion_clean_src(masks, raw_obj, raw_tgt, obj_val=1, tgt_val=2, grip_val=3):
    """Per-frame SOURCE-frame index for the occlusion-clean obj/tgt reference (the ONE shared routine).
    masks: (T,H,W) seg with obj/tgt/grip pixel values. raw_obj/raw_tgt: (T,2) per-frame centroids (NaN if
    absent). A reference is occluded at frame f when the gripper mask TOUCHES it (or its centroid is absent)
    -> reuse the LAST clean frame's index. The SAME index is applied to BOTH the position AND the footprint
    (phi/bbox) so they stay mutually consistent. Returns (obj_src, tgt_src) int arrays; -1 = none clean yet."""
    T = len(masks)
    osrc = np.full(T, -1, np.int64)
    tsrc = np.full(T, -1, np.int64)
    lo = lt = -1
    for f in range(T):
        m = np.asarray(masks[f])
        grip = m == grip_val
        if np.all(np.isfinite(raw_obj[f])) and not masks_touch(grip, m == obj_val):
            lo = f
        if np.all(np.isfinite(raw_tgt[f])) and not masks_touch(grip, m == tgt_val):
            lt = f
        osrc[f], tsrc[f] = lo, lt
    return osrc, tsrc


def gather_clean(arr, src):
    """arr[src[f]] per frame; frames with src<0 (no clean source yet) are left unchanged. Apply with the obj
    src to position AND footprint (obj_phi/obj_bbox) so the matched contour matches the matched position."""
    arr = np.asarray(arr)
    out = arr.copy()
    for f in range(len(src)):
        if src[f] >= 0:
            out[f] = arr[int(src[f])]
    return out


def stamp(img, px, py, color, r=4):
    if px is None or not np.isfinite(px) or not np.isfinite(py):
        return
    H, W = img.shape[:2]
    x, y = int(round(px)), int(round(py))
    y0, y1 = max(0, y - r), min(H, y + r + 1)
    x0, x1 = max(0, x - r), min(W, x + r + 1)
    if y1 > y0 and x1 > x0:
        img[y0:y1, x0:x1] = color


def border(img, color, k=8):
    o = img.copy()
    o[:k, :] = color
    o[-k:, :] = color
    o[:, :k] = color
    o[:, -k:] = color
    return o
