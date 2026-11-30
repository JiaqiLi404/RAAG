"""What the two WidowX simulators (ManiSkill's PutOnPlateInScene25, the SIMPLER bridge tasks) share: the RelationalObs
built from the roles' masks and the camera, the grasp crop, and the base-frame actions [dpos(3), drot(3), gripper(1,
+1 open)] that retarget a memory chunk or servo toward a pose. Each scene supplies its own reads of the simulator.
"""
from __future__ import annotations

import numpy as np

import raag.core.image as IU
from raag.core.geometry import quat2mat, quat_angle, quat_mul
from raag.core.interfaces import RelationalObs

_NAN2 = (np.nan, np.nan)


def role_geometry(mask):
    """(center_uv, area, bbox_wh, theta, phi16, vis, mask) of one role's mask; an absent or empty mask gives NaN
    geometry, vis 0 and mask None."""
    g = IU.mask_geom(mask) if mask is not None else None
    if g is None:
        return (np.array(_NAN2, np.float32), 0.0, np.array(_NAN2, np.float32),
                float("nan"), np.zeros((16, 16), np.uint8), 0, None)
    return (np.asarray(g["center_uv"], np.float32), float(g["area"]), np.asarray(g["bbox_wh"], np.float32),
            float(g["theta"]), IU.phi16(mask), 1, mask)


def relational_obs(rgb, obj_mask, tgt_mask, grip_mask, K, E, tcp, quat, grip_open, table_z, n_px_span,
                   sim_obj_xyz, sim_tgt_xyz):
    """The frame's RelationalObs: the roles' mask geometry, their centroids back-projected onto the table plane,
    the object at the gripper's height (its centroid's ray cut there: a held object stays fixed in the gripper
    frame), the object's table-plane axis, and the gripper from proprioception (tcp, quat wxyz, grip_open).
    sim_*_xyz are the simulator's poses, for scoring and diagnosis only."""
    oc, oa, ob, ot, ophi, ov, omask = role_geometry(obj_mask)
    tc, ta, tb, tt, tphi, tv, tmask = role_geometry(tgt_mask)
    H, W = grip_mask.shape
    gp = IU.project(K, E, tcp)
    grip_uv = np.array([gp[0] / W, gp[1] / H], np.float32) if gp else np.array(_NAN2, np.float32)

    def ground_xy(mask):
        bp = IU.mask_centroid_pixel(mask) if mask is not None else None
        xy = IU.backproject_to_plane(K, E, bp[0], bp[1], table_z) if bp is not None else None
        return xy.astype(np.float32) if xy is not None else np.array(_NAN2, np.float32)

    bp = IU.mask_centroid_pixel(omask) if omask is not None else None
    z = max(float(tcp[2]) - 0.01, float(table_z))
    xy = IU.backproject_to_plane(K, E, bp[0], bp[1], z) if bp is not None else None
    obj_xyz = None if xy is None else np.array([xy[0], xy[1], z], np.float64)
    ot_table = IU.mask_table_orientation(omask, K, E, table_z, n_px_span=n_px_span)
    obj_table_theta, obj_elong = ot_table if ot_table is not None else (float("nan"), 0.0)
    return RelationalObs(
        obj_center=oc, obj_area=oa, obj_bbox=ob, obj_theta=ot, obj_phi=ophi, obj_vis=ov,
        tgt_center=tc, tgt_area=ta, tgt_bbox=tb, tgt_theta=tt, tgt_phi=tphi, tgt_vis=tv,
        grip_uv=grip_uv, eef_pose=np.concatenate([tcp.astype(np.float32), quat]), grip_open=grip_open,
        obj_ground_xy=ground_xy(omask), tgt_ground_xy=ground_xy(tmask),
        obj_table_theta=float(obj_table_theta), obj_elong=float(obj_elong), table_z=table_z,
        rgb=rgb, obj_mask=omask, tgt_mask=tmask, grip_mask=grip_mask, obj_xyz=obj_xyz, tgt_xyz=None,
        sim_obj_xyz=sim_obj_xyz, sim_tgt_xyz=sim_tgt_xyz,
    )


def mask_and_crop(rgb, obj_m, tgt_m, grip_m, K, E, tcp, box):
    """(mask, crop): the H×W uint8 mask (object 1, receptacle 2, gripper 3; the object wins overlaps) and the
    box×box object+gripper RGB crop centred on the projected TCP (the image centre when it does not project)."""
    H, W = obj_m.shape
    mask = np.zeros((H, W), np.uint8)
    mask[tgt_m] = 2
    mask[grip_m] = 3
    mask[obj_m] = 1
    masked = (rgb * (obj_m | grip_m)[..., None]).astype(np.uint8)
    gp = IU.project(K, E, tcp)
    ok = gp is not None and np.all(np.isfinite(gp))
    u = int(np.clip(gp[0], 0, W - 1)) if ok else W // 2
    v = int(np.clip(gp[1], 0, H - 1)) if ok else H // 2
    s = box // 2
    pad = np.zeros((H + box, W + box, 3), np.uint8)
    pad[s:s + H, s:s + W] = masked
    return mask, pad[v:v + box, u:u + box]


def retarget_chunk(chunk, Rb, q_mem, q_cur):
    """A memory chunk's position deltas turned from the recorded gripper frame to the current one,
    dpos_cur = Rb^T·(R_cur·R_mem^T)·Rb·dpos_mem (Rb: the robot base); rotation deltas and gripper unchanged, no
    gripper-symmetry flip (the deltas are bound to the recorded orientation)."""
    chunk = np.asarray(chunk, np.float64).reshape(-1, 7)
    if not len(chunk):
        return chunk.astype(np.float32)
    M = Rb.T @ quat2mat(np.asarray(q_cur, float)) @ quat2mat(np.asarray(q_mem, float)).T @ Rb
    out = chunk.copy()
    out[:, :3] = (M @ chunk[:, :3].T).T
    return out.astype(np.float32)


def servo_action(R, eef_w, qc, eef_star_world, q_star, max_step, max_rot, flip_q, rotvec):
    """One base-frame action toward (eef_star_world, q_star), clipped to max_step / max_rot: the position delta
    R^T·(target - eef) (R: the robot base); the rotation delta the base-frame relative rotation toward the closer
    of q_star and its 2-finger twin (q_star·flip_q), as an axis-angle vector (rotvec) or Euler xyz. Gripper open."""
    from scipy.spatial.transform import Rotation
    db = R.T @ (np.asarray(eef_star_world, np.float64)[:3] - eef_w)
    n = float(np.linalg.norm(db))
    if n > max_step:
        db *= max_step / n
    drot = np.zeros(3)
    if q_star is not None:
        r_cur = Rotation.from_quat([qc[1], qc[2], qc[3], qc[0]])
        qs = np.asarray(q_star, float)
        qs_flip = quat_mul(qs, flip_q)
        if quat_angle(qc, qs_flip) < quat_angle(qc, qs):
            qs = qs_flip
        r_star = Rotation.from_quat([qs[1], qs[2], qs[3], qs[0]])
        r_base = Rotation.from_matrix(R)
        r_rel = r_base.inv() * (r_star * r_cur.inv()) * r_base
        ev = r_rel.as_rotvec() if rotvec else r_rel.as_euler("xyz")
        nr = float(np.linalg.norm(ev))
        if nr > max_rot:
            ev *= max_rot / nr
        drot = ev
    return np.array([db[0], db[1], db[2], drot[0], drot[1], drot[2], 1.0], np.float32)
