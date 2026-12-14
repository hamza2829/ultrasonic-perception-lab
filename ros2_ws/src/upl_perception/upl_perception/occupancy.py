"""Log-odds 2D occupancy grid fed by LiDAR rays and ultrasonic arcs."""
import math

import numpy as np


class OccupancyGrid:
    def __init__(self, resolution=0.1, x_min=0.0, x_max=16.0, y_min=-8.0, y_max=8.0,
                 l_occ=0.85, l_free=-0.4, l_min=-4.0, l_max=4.0):
        self.res = float(resolution)
        self.x_min, self.x_max, self.y_min, self.y_max = float(x_min), float(x_max), float(y_min), float(y_max)
        self.nx = int(round((self.x_max - self.x_min) / self.res))
        self.ny = int(round((self.y_max - self.y_min) / self.res))
        self.l_occ, self.l_free, self.l_min, self.l_max = l_occ, l_free, l_min, l_max
        self.logodds = np.zeros((self.nx, self.ny))
        xs = self.x_min + (np.arange(self.nx) + 0.5) * self.res
        ys = self.y_min + (np.arange(self.ny) + 0.5) * self.res
        self.cx, self.cy = np.meshgrid(xs, ys, indexing="ij")

    def world_to_cell(self, x, y):
        ix = np.floor((np.asarray(x, dtype=float) - self.x_min) / self.res).astype(int)
        iy = np.floor((np.asarray(y, dtype=float) - self.y_min) / self.res).astype(int)
        return ix, iy

    def in_bounds(self, ix, iy):
        return (ix >= 0) & (ix < self.nx) & (iy >= 0) & (iy < self.ny)

    def _flat(self, ix, iy):
        ok = self.in_bounds(ix, iy)
        return np.unique(ix[ok] * self.ny + iy[ok])

    def _clip(self):
        np.clip(self.logodds, self.l_min, self.l_max, out=self.logodds)

    def update_lidar(self, points, origin, z_ground=0.08):
        """points: (N,2) hits or (N,3) with ground points (z <= z_ground) used only as free-space rays."""
        pts = np.asarray(points, dtype=float)
        if pts.size == 0:
            return
        pts = pts.reshape(len(pts), -1)
        inside = ((pts[:, 0] >= self.x_min) & (pts[:, 0] < self.x_max)
                  & (pts[:, 1] >= self.y_min) & (pts[:, 1] < self.y_max))
        pts = pts[inside]
        if len(pts) == 0:
            return
        is_hit = pts[:, 2] > z_ground if pts.shape[1] >= 3 else np.ones(len(pts), dtype=bool)
        ox, oy = float(origin[0]), float(origin[1])
        dx, dy = pts[:, 0] - ox, pts[:, 1] - oy
        k = max(int(math.ceil(np.hypot(dx, dy).max() / (0.5 * self.res))), 1)
        s = np.arange(k) / k
        fix, fiy = self.world_to_cell((ox + s[None, :] * dx[:, None]).ravel(),
                                      (oy + s[None, :] * dy[:, None]).ravel())
        gix, giy = self.world_to_cell(pts[~is_hit, 0], pts[~is_hit, 1])
        hix, hiy = self.world_to_cell(pts[is_hit, 0], pts[is_hit, 1])
        hit = self._flat(hix, hiy)
        free = np.union1d(self._flat(fix, fiy), self._flat(gix, giy))
        free = np.setdiff1d(free, hit, assume_unique=True)
        flat = self.logodds.reshape(-1)
        flat[free] += self.l_free
        flat[hit] += self.l_occ
        self._clip()

    def update_ultrasonic(self, sensor, distance, arc_width=None):
        """Free space inside the cone before the echo, weak occupied evidence on the echo arc."""
        if distance is None or not math.isfinite(distance):
            return
        w = arc_width if arc_width is not None else self.res
        rx, ry = self.cx - sensor.x, self.cy - sensor.y
        r = np.hypot(rx, ry)
        ang = (np.arctan2(ry, rx) - sensor.yaw + math.pi) % (2 * math.pi) - math.pi
        cone = np.abs(ang) <= sensor.h_half_fov
        free = cone & (r >= sensor.min_range) & (r < distance - w)
        occ = cone & (np.abs(r - distance) <= w)
        self.logodds[free] += 0.5 * self.l_free
        self.logodds[occ] += 0.5 * self.l_occ
        self._clip()

    def probabilities(self):
        return 1.0 / (1.0 + np.exp(-self.logodds))

    def occupied(self, threshold=0.65):
        return self.probabilities() > threshold

    def to_ros_data(self):
        """nav_msgs/OccupancyGrid data: row-major over y, values 0..100, -1 unknown."""
        vals = np.round(self.probabilities() * 100).astype(int)
        vals[self.logodds == 0] = -1
        return vals.T.ravel().tolist()
