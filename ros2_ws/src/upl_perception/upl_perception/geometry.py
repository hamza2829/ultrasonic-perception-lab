"""Small geometry helpers shared by the simulator and the perception core."""
import math

import numpy as np


def ray_aabb(origins, dirs, lo, hi):
    """Distance along each ray to its first intersection with an axis-aligned box.

    origins, dirs: (N, D) arrays (broadcastable). Distances are in units of |dir|.
    lo, hi: (D,) box corners. Returns an (N,) array; inf where the ray misses.
    A ray that starts inside the box returns 0.
    """
    o = np.atleast_2d(np.asarray(origins, dtype=float))
    d = np.atleast_2d(np.asarray(dirs, dtype=float))
    o, d = np.broadcast_arrays(o, d)
    lo = np.asarray(lo, dtype=float)
    hi = np.asarray(hi, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = (lo - o) / d
        t2 = (hi - o) / d
        zero = d == 0
        inside = (o >= lo) & (o <= hi)
        tn = np.where(zero, np.where(inside, -np.inf, np.inf), np.minimum(t1, t2))
        tf = np.where(zero, np.where(inside, np.inf, -np.inf), np.maximum(t1, t2))
    t_enter = tn.max(axis=1)
    t_exit = tf.min(axis=1)
    hit = t_exit >= np.maximum(t_enter, 0.0)
    return np.where(hit, np.maximum(t_enter, 0.0), np.inf)


def cone_directions(yaw, half_fov, n):
    """n unit 2D directions spread evenly over [yaw - half_fov, yaw + half_fov]."""
    a = yaw + np.linspace(-half_fov, half_fov, n)
    return np.stack([np.cos(a), np.sin(a)], axis=1)


def point_box_distance(px, py, lo, hi):
    """Euclidean distance from a 2D point to a 2D axis-aligned box (0 inside)."""
    dx = max(lo[0] - px, 0.0, px - hi[0])
    dy = max(lo[1] - py, 0.0, py - hi[1])
    return math.hypot(dx, dy)
