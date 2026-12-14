"""Vehicle sensor layout (vehicle frame: x forward, y left, z up, origin at rear axle on the ground)."""
import math
from dataclasses import dataclass

import numpy as np

from .geometry import cone_directions, ray_aabb

VEHICLE_BOUNDS = (-1.0, 2.0, -0.95, 0.95)  # x_min, x_max, y_min, y_max of the car body


@dataclass(frozen=True)
class UltrasonicSensor:
    sensor_id: int
    x: float
    y: float
    z: float
    yaw: float
    h_half_fov: float = math.radians(35.0)
    v_half_fov: float = math.radians(12.0)
    min_range: float = 0.2
    max_range: float = 5.5

    def lower_beam_edge(self, r):
        """Height of the lower edge of the vertical beam at horizontal range r (clipped at ground)."""
        return np.maximum(0.0, self.z - np.asarray(r, dtype=float) * math.tan(self.v_half_fov))

    def cone_hits(self, lo2, hi2, n_rays=15):
        dirs = cone_directions(self.yaw, self.h_half_fov, n_rays)
        return ray_aabb(np.array([[self.x, self.y]]), dirs, lo2, hi2)

    def cone_range(self, lo2, hi2, n_rays=15):
        """Shortest in-range horizontal distance to a box inside the horizontal cone (inf if none)."""
        t = self.cone_hits(lo2, hi2, n_rays)
        t = t[(t >= self.min_range) & (t <= self.max_range)]
        return float(t.min()) if t.size else math.inf

    def axis_point(self, distance):
        return (self.x + distance * math.cos(self.yaw), self.y + distance * math.sin(self.yaw))


FRONT_BUMPER = tuple(
    UltrasonicSensor(i, 2.0, y, 0.5, math.radians(yaw_deg))
    for i, (y, yaw_deg) in enumerate(
        [(0.85, 60.0), (0.55, 25.0), (0.18, 5.0), (-0.18, -5.0), (-0.55, -25.0), (-0.85, -60.0)]
    )
)


@dataclass(frozen=True)
class LidarMount:
    x: float = 1.0
    y: float = 0.0
    z: float = 1.8


LIDAR = LidarMount()


def echo_points(sensors, distances):
    """Beam-axis points for finite distances. Returns (points (M,2), sensor_ids, distances)."""
    pts, ids, ds = [], [], []
    for s, d in zip(sensors, distances):
        if d is not None and math.isfinite(d):
            pts.append(s.axis_point(d))
            ids.append(s.sensor_id)
            ds.append(float(d))
    return np.array(pts, dtype=float).reshape(-1, 2), ids, ds
