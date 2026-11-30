"""Gripper and object geometry shared by the stages, the scenes and the ablations: wxyz quaternions, the reference
point in the gripper frame, table-plane angles. The robot profile gives the finger axis and the 2-finger flip."""
from __future__ import annotations

import numpy as np

from raag.core.embodiment import profile


def _gripper_flip():
    """The robot profile's 180° turn about the approach axis (wxyz) that swaps a 2-finger gripper's fingers;
    right-multiplying folds the two equivalent gripper orientations (gripper poses only)."""
    return profile().flip_quat_np()



def quat_mul(a, b):
    """Hamilton product of wxyz quaternions, broadcast over leading axes."""
    aw, ax, ay, az = np.moveaxis(np.asarray(a, float), -1, 0)
    bw, bx, by, bz = np.moveaxis(np.asarray(b, float), -1, 0)
    return np.stack([aw * bw - ax * bx - ay * by - az * bz,
                     aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw], axis=-1)


def quat2mat(q):
    """Rotation matrix of a wxyz quaternion."""
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]], np.float64)


def quat_angle(a, b, *, gripper_sym=False):
    """Geodesic angle (rad) between unit wxyz quaternions. abs(dot) folds the ±q double-cover; gripper_sym
    also folds the gripper's 180°-about-approach-axis 2-finger symmetry (takes the smaller of the two)."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    ang = 2.0 * float(np.arccos(min(1.0, abs(float(np.dot(a, b))))))
    if gripper_sym:
        bf = quat_mul(b, _gripper_flip())
        ang = min(ang, 2.0 * float(np.arccos(min(1.0, abs(float(np.dot(a, bf)))))))
    return ang


def quat_angle_batch(Q, q, *, gripper_sym=False):
    """Batched quat_angle: each unit wxyz row of Q (M,4) vs q (4,). Same double-cover + gripper symmetry."""
    Q = np.asarray(Q, float)
    q = np.asarray(q, float)
    ang = 2.0 * np.arccos(np.minimum(1.0, np.abs(Q @ q)))
    if gripper_sym:
        qf = quat_mul(q, _gripper_flip())
        ang = np.minimum(ang, 2.0 * np.arccos(np.minimum(1.0, np.abs(Q @ qf))))
    return ang


def quat_rotate(q, v):
    """Rotate vector ``v`` by a wxyz quaternion ``q``."""
    q = np.asarray(q, float)
    q = q / max(float(np.linalg.norm(q)), 1e-12)
    w, xyz = q[0], q[1:]
    t = 2.0 * np.cross(xyz, np.asarray(v, float))
    return np.asarray(v, float) + w * t + np.cross(xyz, t)


def rotate_quat_world_z(q, dtheta):
    """Pre-rotate ``q`` by ``dtheta`` about the WORLD vertical (z): yaws the gripper in the table plane by
    dtheta without changing its approach/tilt (gripper_table_angle(result) == gripper_table_angle(q)+dtheta).
    Used to align a retrieved grasp orientation to the CURRENT object's long-axis direction."""
    h = 0.5 * float(dtheta)
    return quat_mul(np.array([np.cos(h), 0.0, 0.0, np.sin(h)], float), np.asarray(q, float))


def table_z_of(source, default=None):
    """The table height of a memory sample or RelationalObs; ``default``, else the robot profile's, when it has
    none."""
    z = source.get("table_z") if isinstance(source, dict) else getattr(source, "table_z", None)
    if z is None:
        return float(default) if default is not None else profile().table_z_default
    return float(np.asarray(z).reshape(-1)[0])


def dxyz_of(eef, obj_ground_xy, ground_z=None):
    """Reference-ground point expressed in the gripper frame, so relative XYZ includes gripper pose."""
    eef = np.asarray(eef, float)
    g = np.asarray(obj_ground_xy, float)
    gz = profile().table_z_default if ground_z is None else float(ground_z)
    world_delta = np.array([g[0] - eef[0], g[1] - eef[1], gz - eef[2]], float)
    q_inv = np.array([eef[3], -eef[4], -eef[5], -eef[6]], float)
    return quat_rotate(q_inv, world_delta)


def eef_xyz_from_dxyz(ground_xy, ground_z, d_xyz, q):
    """Invert :func:`dxyz_of`: ground a gripper-frame relative vector in world coordinates."""
    point = np.array([ground_xy[0], ground_xy[1], float(ground_z)], float)
    return point - quat_rotate(q, d_xyz)


def dxy_world(ground_xy, eef_xy):
    """Horizontal gripper-reference distance ||ground_xy - eef_xy|| (world frame)."""
    g = np.asarray(ground_xy, float)
    e = np.asarray(eef_xy, float)
    return float(np.linalg.norm(g[:2] - e[:2]))


def gripper_table_angle(eef_quat):
    """Table-plane angle (rad, wrapped to [-pi/2, pi/2), i.e. modulo pi) of the gripper's finger line (the robot
    profile's finger axis)."""
    d = quat_rotate(np.asarray(eef_quat, float), profile().finger_axis_np())
    a = float(np.arctan2(d[1], d[0]))
    return (a + np.pi / 2.0) % np.pi - np.pi / 2.0


def rel_orient(eef_quat, obj_table_theta):
    """Gripper-vs-object relative table-plane angle = gripper finger-line angle - object long-axis angle,
    wrapped to [-pi/2, pi/2) (both 180-sym). NaN if the object orientation is absent (round/no mask)."""
    if obj_table_theta is None or not np.isfinite(obj_table_theta):
        return np.nan
    d = gripper_table_angle(eef_quat) - float(obj_table_theta)
    return (d + np.pi / 2.0) % np.pi - np.pi / 2.0


def ang_dist_pi(a, b):
    """Smallest absolute difference between two axis angles modulo pi, in [0, pi/2]. NaN-safe -> 0."""
    if not (np.isfinite(a) and np.isfinite(b)):
        return 0.0
    d = (float(a) - float(b) + np.pi / 2.0) % np.pi - np.pi / 2.0
    return abs(d)
