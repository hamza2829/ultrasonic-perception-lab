"""Ultrasonic echo simulator: time of flight, temperature, jitter, dropouts, multipath, clutter."""
import math
from dataclasses import dataclass

import numpy as np

from upl_perception.geometry import cone_directions, ray_aabb
from upl_perception.layout import FRONT_BUMPER
from upl_perception.tof import speed_of_sound

# Relative echo strength per class (made up, but ordered plausibly: big flat car front > person > pole).
RCS = {"curb": 0.6, "pole": 0.5, "pedestrian": 0.7, "car": 2.0}


@dataclass
class UltrasonicConfig:
    n_pings: int = 3
    n_cone_rays: int = 15
    time_jitter_s: float = 30e-6
    dropout_prob: float = 0.08
    multipath_prob: float = 0.15
    multipath_factor: tuple = (1.4, 2.2)
    noise_echoes_mean: float = 1.0
    noise_amp: float = 0.01
    amp_lognorm_sigma: float = 0.3
    listen_time_s: float = 0.04


def visible_range(obstacle, sensor, n_rays=15):
    """Shortest horizontal range at which the sensor's beam reaches the obstacle (inf if never)."""
    dirs = cone_directions(sensor.yaw, sensor.h_half_fov, n_rays)
    t = ray_aabb(np.array([[sensor.x, sensor.y]]), dirs, obstacle.lo2, obstacle.hi2)
    ok = np.isfinite(t) & (t >= sensor.min_range) & (t <= sensor.max_range)
    ok &= obstacle.height >= sensor.lower_beam_edge(np.where(np.isfinite(t), t, 0.0))
    return float(t[ok].min()) if ok.any() else math.inf


def echo_targets(scene, sensor, n_rays=15):
    out = [(visible_range(ob, sensor, n_rays), ob) for ob in scene.obstacles]
    return sorted([(d, ob) for d, ob in out if math.isfinite(d)], key=lambda e: e[0])


def simulate_ultrasonic(scene, rng, cfg=None, sensors=FRONT_BUMPER):
    """One frame: per sensor, n_pings lists of (time_s, amplitude) echoes plus ground truth."""
    cfg = cfg or UltrasonicConfig()
    c = speed_of_sound(scene.temperature_c)
    out = []
    for s in sensors:
        targets = echo_targets(scene, s, cfg.n_cone_rays)
        pings = []
        for _ in range(cfg.n_pings):
            echoes = []
            for d, ob in targets:
                t = 2.0 * d / c + rng.normal(0.0, cfg.time_jitter_s)
                amp = RCS[ob.kind] / d ** 2 * rng.lognormal(0.0, cfg.amp_lognorm_sigma)
                if rng.random() >= cfg.dropout_prob:
                    echoes.append((t, amp))
                if rng.random() < cfg.multipath_prob:
                    echoes.append((t * rng.uniform(*cfg.multipath_factor), amp * rng.uniform(0.3, 0.7)))
            for _ in range(int(rng.poisson(cfg.noise_echoes_mean))):
                echoes.append((rng.uniform(2 * s.min_range / c, cfg.listen_time_s), rng.exponential(cfg.noise_amp)))
            pings.append(sorted((float(t), float(a)) for t, a in echoes if 0 < t <= cfg.listen_time_s))
        true_d, true_id = (targets[0][0], targets[0][1].obj_id) if targets else (math.nan, None)
        out.append({"sensor_id": s.sensor_id, "true_distance": true_d, "true_obj_id": true_id, "pings": pings})
    return out


def measure_temperature(scene, rng, sigma=1.0):
    """Ambient temperature as seen by the car's (noisy) thermometer."""
    return float(scene.temperature_c + rng.normal(0.0, sigma))
