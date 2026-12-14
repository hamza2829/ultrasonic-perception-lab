"""Object detection: Euclidean clustering of non-ground LiDAR points plus ultrasonic-only echoes."""
import math
from dataclasses import asdict, dataclass, fields

import numpy as np

from .layout import FRONT_BUMPER, echo_points

BOX_PAD = 0.05


def _nan_to_none(v):
    return None if isinstance(v, float) and not math.isfinite(v) else v


@dataclass
class Detection:
    det_id: int
    source: str  # "lidar" or "ultrasonic"
    cx: float
    cy: float
    x_min: float
    x_max: float
    y_min: float
    y_max: float
    n_points: int
    max_z: float = math.nan
    mean_z: float = math.nan
    sensor_ids: tuple = ()
    us_ranges: tuple = ()

    @property
    def extent_x(self):
        return self.x_max - self.x_min

    @property
    def extent_y(self):
        return self.y_max - self.y_min

    @property
    def range(self):
        return math.hypot(self.cx, self.cy)

    @property
    def lo2(self):
        return np.array([self.x_min - BOX_PAD, self.y_min - BOX_PAD])

    @property
    def hi2(self):
        return np.array([self.x_max + BOX_PAD, self.y_max + BOX_PAD])

    def to_dict(self):
        d = {k: _nan_to_none(v) for k, v in asdict(self).items()}
        d["sensor_ids"] = list(self.sensor_ids)
        d["us_ranges"] = list(self.us_ranges)
        d.update(extent_x=self.extent_x, extent_y=self.extent_y, range=self.range)
        return d

    @classmethod
    def from_dict(cls, d):
        kw = {}
        for f in fields(cls):
            v = d.get(f.name)
            if f.name in ("sensor_ids", "us_ranges"):
                v = tuple(v or ())
            elif v is None:
                v = math.nan
            kw[f.name] = v
        return cls(**kw)


def remove_ground(points, z_ground=0.08):
    """Mask of non-ground points (flat ground assumed at z=0)."""
    return np.asarray(points)[:, 2] > z_ground


def euclidean_cluster(xy, radius=0.45, cell=0.1):
    """Cluster 2D points: downsample to grid cells, flood-fill cells within radius. Returns labels."""
    xy = np.asarray(xy, dtype=float).reshape(-1, 2)
    if len(xy) == 0:
        return np.zeros(0, dtype=int)
    keys = np.floor(xy / cell).astype(np.int64)
    uniq, inv = np.unique(keys, axis=0, return_inverse=True)
    inv = np.asarray(inv).reshape(-1)
    centers = (uniq + 0.5) * cell
    labels = -np.ones(len(uniq), dtype=int)
    r2 = radius * radius
    cur = 0
    for i in range(len(uniq)):
        if labels[i] >= 0:
            continue
        labels[i] = cur
        stack = [i]
        while stack:
            j = stack.pop()
            d2 = ((centers - centers[j]) ** 2).sum(axis=1)
            nb = np.nonzero((d2 <= r2) & (labels < 0))[0]
            labels[nb] = cur
            stack.extend(nb.tolist())
        cur += 1
    return labels[inv]


def detect_objects(points, sensors=FRONT_BUMPER, distances=None, z_ground=0.08, radius=0.45,
                   min_points=3, us_tol=0.35, us_merge=1.0):
    pts = np.asarray(points, dtype=float).reshape(-1, 3)
    ng = pts[remove_ground(pts, z_ground)] if len(pts) else pts
    dets = []
    if len(ng):
        labels = euclidean_cluster(ng[:, :2], radius)
        for lab in np.unique(labels):
            p = ng[labels == lab]
            if len(p) < min_points:
                continue
            dets.append(Detection(
                len(dets), "lidar", float(p[:, 0].mean()), float(p[:, 1].mean()),
                float(p[:, 0].min()), float(p[:, 0].max()), float(p[:, 1].min()), float(p[:, 1].max()),
                int(len(p)), float(p[:, 2].max()), float(p[:, 2].mean())))
    if distances is None:
        return dets
    lidar_dets = list(dets)
    unexplained = []
    for s, d in zip(sensors, distances):
        if d is None or not math.isfinite(d):
            continue
        if any(abs(s.cone_range(det.lo2, det.hi2) - d) <= us_tol for det in lidar_dets):
            continue
        unexplained.append((s, d))
    if unexplained:
        xy, ids, ds = echo_points([s for s, _ in unexplained], [d for _, d in unexplained])
        labels = euclidean_cluster(xy, radius=us_merge, cell=0.05)
        for lab in np.unique(labels):
            m = labels == lab
            p = xy[m]
            dets.append(Detection(
                len(dets), "ultrasonic", float(p[:, 0].mean()), float(p[:, 1].mean()),
                float(p[:, 0].min()), float(p[:, 0].max()), float(p[:, 1].min()), float(p[:, 1].max()),
                int(m.sum()), sensor_ids=tuple(int(i) for i, k in zip(ids, m) if k),
                us_ranges=tuple(float(x) for x, k in zip(ds, m) if k)))
    return dets
