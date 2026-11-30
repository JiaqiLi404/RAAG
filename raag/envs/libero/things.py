"""What the cameras see of a LIBERO scene's things, shared by RAAG's client and the memory's tools: Things (a task's
entities and which entity each geom belongs to), frame_view (both cameras), seen_points (a thing's pixels, thing_mask,
lifted to world points), held_thing (which free thing the hand holds, the same rule for the memory and at test) and
the camera helpers.
"""
from __future__ import annotations

import numpy as np

SIZE = 256                    # the cameras' pictures for the seen points
CAMERAS = ("agentview", "robot0_eye_in_hand")
ROBOT = ("robot0", "gripper0", "mount0")   # the robot's body-name prefixes (arm, gripper, mount)
SEEN_MIN = 16                # fewer: the thing is not seen well enough to take its middle
W_SHUT = 0.0015               # m: a hand closed further holds nothing
GRIP_X, GRIP_Y = 0.002, 0.025  # m: the room between the fingers (grip-site frame, x the closing axis): |x| < w / 2 +
GRIP_Z = (-0.045, 0.015)      # GRIP_X, |y| < GRIP_Y, z in GRIP_Z (m)
HELD_MIN = 3                  # seen points in that room that make a thing held
ROBOT_EDGE = 2                # px: a thing's pixels this near the robot's are left out (thing_mask)


def held_thing(seen: dict, kinds, R: np.ndarray, h: np.ndarray, w: float, closing: bool) -> int:
    """The free thing the hand holds, from what the cameras see: the hand told to close (the last gripper command)
    and not shut (opening above W_SHUT), and of the free things the one with the most seen points in the room between
    the fingers, at least HELD_MIN; -1 for none. seen: thing -> its seen points (k, 9, world); R, h the grip site's turn
    (columns: its axes) and place, w the opening."""
    if not closing or w <= W_SHUT:
        return -1
    best, most = -1, HELD_MIN - 1
    for k, P in seen.items():
        if kinds[k] != "free":
            continue
        L = (P[:, :3] - h) @ R                             # (in the grip site's frame)
        n = int(((np.abs(L[:, 0]) < w / 2 + GRIP_X) & (np.abs(L[:, 1]) < GRIP_Y) & (L[:, 2] > GRIP_Z[0])
                 & (L[:, 2] < GRIP_Z[1])).sum())
        if n > most:
            best, most = k, n
    return best


def camera_matrix(mj, name: str) -> np.ndarray:
    """A camera's world -> pixel matrix (4 x 4) at SIZE."""
    from robosuite.utils import camera_utils as CU

    return np.asarray(CU.get_camera_transform_matrix(mj, name, SIZE, SIZE), np.float64)


def camera_centre(M: np.ndarray) -> np.ndarray:
    """Where a camera (world -> pixel matrix M) stands."""
    return -np.linalg.solve(M[:3, :3], M[:3, 3])


def frame_view(mj, own: np.ndarray):
    """Both cameras now: colour (upright), depth (m), which entity each pixel shows (-1 scene, -2 robot), the camera
    matrices, and which geom each pixel shows (-1 none)."""
    from robosuite.utils import camera_utils as CU

    img = np.zeros((2, SIZE, SIZE, 3), np.uint8)
    depth = np.zeros((2, SIZE, SIZE), np.float32)
    ent = np.zeros((2, SIZE, SIZE), np.int16)
    cam = np.zeros((2, 4, 4), np.float64)
    geoms = np.full((2, SIZE, SIZE), -1, np.int32)
    for c, name in enumerate(CAMERAS):
        rgb, dep = mj.render(width=SIZE, height=SIZE, camera_name=name, depth=True)
        seg = mj.render(width=SIZE, height=SIZE, camera_name=name, segmentation=True)[::-1]
        dep = CU.get_real_depth_map(mj, dep[::-1])
        depth[c] = dep[..., 0] if dep.ndim == 3 else dep
        geom = np.where(seg[..., 0] == 5, seg[..., 1], -1)
        geoms[c] = geom
        ent[c] = np.where(geom >= 0, own[np.clip(geom, 0, len(own) - 1)], -1)
        cam[c] = camera_matrix(mj, name)
        img[c] = rgb[::-1]
    return img, depth, ent, cam, geoms


def body_subtree(model, root_body: int) -> set[int]:
    """A body and every body below it."""
    parent = model.body_parentid
    tree, changed = {root_body}, True
    while changed:
        changed = False
        for b in range(len(parent)):
            if b not in tree and parent[b] in tree:
                tree.add(b)
                changed = True
    return tree


def free_joint(model, body: int) -> bool:
    """Whether a body's joint is a free one (a free object, not a fixture or an articulated object)."""
    j = int(model.body_jntadr[body])
    return j >= 0 and int(model.jnt_type[j]) == 0


def entities(sim) -> list[dict]:
    """Everything an interaction can involve: each free object, each jointed part of a fixture or an articulated
    object (the bodies its joint moves), and what remains fixed of that fixture."""
    model = sim.inner.sim.model
    out = []
    for name, root in sim.inner.obj_body_id.items():
        root = int(root)
        tree = body_subtree(model, root)
        if free_joint(model, root):
            out.append({"name": name, "kind": "free", "body": root, "bodies": sorted(tree)})
            continue
        jointed = set()
        for j in range(model.njnt):
            b = int(model.jnt_bodyid[j])
            if b in tree and b != root and int(model.jnt_type[j]) in (2, 3):
                sub = body_subtree(model, b)
                out.append({"name": f"{name}/{model.body_id2name(b)}", "kind": "part", "body": b, "bodies": sorted(sub)})
                jointed |= sub
        out.append({"name": name, "kind": "fixture", "body": root, "bodies": sorted(tree - jointed)})
    return out


def owners(sim, ents: list[dict]) -> np.ndarray:
    """For every geom the index of the entity it belongs to (-1: the robot, the table, the walls)."""
    gb = np.asarray(sim.inner.sim.model.geom_bodyid)
    own = np.full(len(gb), -1)
    for i, e in enumerate(ents):
        own[np.isin(gb, e["bodies"])] = i
    return own


def seen_points(depth: np.ndarray, cam: np.ndarray, mask: np.ndarray, jump: float = 0.02) -> np.ndarray:
    """What one camera sees of a thing: the thing's pixels (mask) lifted to world points (k, 9) - the place; the
    surface's normal there from the depth image (the cross product of the points 2 pixels apart left-right and up-down,
    else 1 apart, else on one side - never across a step in depth of more than ``jump`` m or out of the mask), turned
    to face the camera, or the way to the camera where no neighbour serves; and the unit vector to the camera. cam:
    world -> pixel (4 x 4)."""
    M = cam.astype(np.float64)
    H, W = depth.shape
    z = depth.astype(np.float64)
    rr, cc = np.mgrid[0:H, 0:W]
    X = (np.linalg.inv(M) @ np.stack([cc * z, rr * z, z, np.ones_like(z)]).reshape(4, -1))[:3].T.reshape(H, W, 3)
    C = camera_centre(M)
    rows, cols = np.nonzero(mask)
    P = X[rows, cols]
    view = C - P
    view /= np.maximum(np.linalg.norm(view, axis=1, keepdims=True), 1e-12)

    def ok(r, c):
        inside = (r >= 0) & (r < H) & (c >= 0) & (c < W)
        r, c = np.clip(r, 0, H - 1), np.clip(c, 0, W - 1)
        return inside & mask[r, c] & (np.abs(z[r, c] - z[rows, cols]) < jump), r, c

    def tangent(dr, dc):
        t, have = np.zeros_like(P), np.zeros(len(P), bool)
        for k in (2, 1):                                                         # both sides
            a, ra, ca = ok(rows + k * dr, cols + k * dc)
            b, rb, cb = ok(rows - k * dr, cols - k * dc)
            u = a & b & ~have
            t[u], have = X[ra[u], ca[u]] - X[rb[u], cb[u]], have | u
        a, ra, ca = ok(rows + dr, cols + dc)                                     # one side
        u = a & ~have
        t[u], have = X[ra[u], ca[u]] - P[u], have | u
        b, rb, cb = ok(rows - dr, cols - dc)
        u = b & ~have
        t[u], have = P[u] - X[rb[u], cb[u]], have | u
        return t, have

    tu, hu = tangent(0, 1)
    tv, hv = tangent(1, 0)
    n = np.cross(tu, tv)
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    good = hu & hv & (ln[:, 0] > 1e-12)
    n = np.where(good[:, None], n / np.maximum(ln, 1e-12), view)
    n *= np.where((n * view).sum(1, keepdims=True) < 0, -1.0, 1.0)              # facing the camera
    return np.concatenate([P, n, view], 1)


def thing_mask(ent: np.ndarray, depth: np.ndarray, x: int, edge: int = ROBOT_EDGE) -> np.ndarray:
    """The pixels of thing x a seen point is taken from: x's, nearer than 3 m, and not within ``edge`` px of the robot's
    (where the depth mixes the arm and what is behind it)."""
    m = (ent == x) & (depth < 3.0)
    if edge:
        from scipy.ndimage import binary_dilation

        m &= ~binary_dilation(ent == -2, structure=np.ones((2 * edge + 1, 2 * edge + 1), bool))
    return m


class Things:
    """A task's things as its simulator has them: ents (entities), their kinds, K of them, which entity each geom shows
    (own: the entity, -1 the scene, -2 the robot) and which geoms are the gripper's (grip). Built once per task from its
    simulator (a reset makes a new MjSim; the geoms stay)."""

    def __init__(self, sim):
        mj = sim.inner.sim
        self.ents = entities(sim)
        gb = np.asarray(mj.model.geom_bodyid)
        robot = np.array([mj.model.body_id2name(int(b)).startswith(ROBOT) for b in gb])
        self.own = np.where(robot, -2, owners(sim, self.ents))
        self.kinds = [e["kind"] for e in self.ents]
        self.K = len(self.ents)
