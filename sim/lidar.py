"""Simple multi-channel LiDAR: ray cast against flat ground and obstacle boxes."""
from dataclasses import dataclass

import numpy as np

from upl_perception.geometry import ray_aabb
from upl_perception.layout import LIDAR


@dataclass
class LidarConfig:
    n_azimuth: int = 360
    az_fov_deg: float = 120.0
    elev_min_deg: float = -15.0
    elev_max_deg: float = 5.0
    n_channels: int = 16
    max_range: float = 30.0
    range_sigma: float = 0.02
    dropout_prob: float = 0.05


def ray_directions(cfg):
    az = np.radians(np.linspace(-cfg.az_fov_deg / 2, cfg.az_fov_deg / 2, cfg.n_azimuth))
    el = np.radians(np.linspace(cfg.elev_min_deg, cfg.elev_max_deg, cfg.n_channels))
    a, e = np.meshgrid(az, el, indexing="ij")
    return np.stack([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)], axis=-1).reshape(-1, 3)


def simulate_lidar(scene, rng, cfg=None, mount=LIDAR):
    """Returns points (N,3) in vehicle frame and labels (N,): obj_id, or -1 for ground."""
    cfg = cfg or LidarConfig()
    dirs = ray_directions(cfg)
    origin = np.array([[mount.x, mount.y, mount.z]])
    with np.errstate(divide="ignore", invalid="ignore"):
        t_best = np.where(dirs[:, 2] < 0, -mount.z / dirs[:, 2], np.inf)
    label = np.where(np.isfinite(t_best), -1, -2)
    for ob in scene.obstacles:
        t = ray_aabb(origin, dirs, ob.lo3, ob.hi3)
        closer = t < t_best
        t_best = np.where(closer, t, t_best)
        label = np.where(closer, ob.obj_id, label)
    keep = (t_best <= cfg.max_range) & (rng.random(len(dirs)) >= cfg.dropout_prob)
    t = t_best[keep] + rng.normal(0.0, cfg.range_sigma, int(keep.sum()))
    return origin + dirs[keep] * t[:, None], label[keep]
