"""Object height from LiDAR (top of cluster) fused with ultrasonic beam-geometry bounds.

An ultrasonic sensor mounted at height z with vertical half angle a only hears an object at
horizontal range r if the object reaches above the lower beam edge z - r*tan(a).
 - echo explained by the object  -> height >= edge(r)   (lower bound)
 - object in cone, close, silent -> height <  edge(r)   (upper bound)
"""
import math
from dataclasses import dataclass


@dataclass
class HeightEstimate:
    det_id: int
    height: float
    height_lidar: float
    lower: float
    upper: float
    source: str  # lidar | fused | ultrasonic
    us_lower: float = 0.0

    def to_dict(self):
        return {k: (None if isinstance(v, float) and not math.isfinite(v) else v)
                for k, v in self.__dict__.items()}


def _finite(d):
    return d is not None and math.isfinite(d)


def ultrasonic_bounds(det, sensors, distances, tol=0.35, upper_max_range=3.0):
    lower, upper = 0.0, math.inf
    for s, d in zip(sensors, distances):
        if det.source == "ultrasonic" and s.sensor_id in det.sensor_ids and _finite(d):
            lower = max(lower, float(s.lower_beam_edge(d)))
            continue
        r = s.cone_range(det.lo2, det.hi2)
        if not math.isfinite(r):
            continue
        edge = float(s.lower_beam_edge(r))
        if _finite(d) and abs(d - r) <= tol:
            lower = max(lower, edge)
        elif (not _finite(d) or d > r + tol) and edge > 0 and r <= upper_max_range:
            upper = min(upper, edge)
    return lower, upper


def estimate_height(det, sensors, distances, tol=0.35, upper_max_range=3.0):
    lo_us, up_us = ultrasonic_bounds(det, sensors, distances, tol, upper_max_range)
    h_lidar = det.max_z if det.source == "lidar" and _finite(det.max_z) else math.nan
    if math.isfinite(h_lidar):
        h = max(h_lidar, lo_us)
        source = "fused" if lo_us > h_lidar else "lidar"
        upper = up_us if up_us >= h else math.inf  # conflict: trust the direct LiDAR hit
        return HeightEstimate(det.det_id, h, h_lidar, h, upper, source, lo_us)
    h = lo_us if not math.isfinite(up_us) or up_us < lo_us else 0.5 * (lo_us + up_us)
    return HeightEstimate(det.det_id, h, math.nan, lo_us, up_us, "ultrasonic", lo_us)
