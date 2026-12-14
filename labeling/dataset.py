"""Run the full per-scene chain (sim -> perception -> labels) and collect a dataset."""
import json
import os

import numpy as np

from sim.lidar import LidarConfig, simulate_lidar
from sim.scene import generate_scene
from sim.ultrasonic import UltrasonicConfig, measure_temperature, simulate_ultrasonic
from upl_perception.detection import detect_objects
from upl_perception.height import estimate_height
from upl_perception.layout import FRONT_BUMPER, LIDAR
from upl_perception.occupancy import OccupancyGrid
from upl_perception.tof import estimate_distance

from .label_tool import build_records

CONFIG_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs", "default.json")


def load_config(path=None):
    with open(path or CONFIG_PATH, encoding="utf-8") as f:
        return json.load(f)


def occupancy_scores(grid, scene, threshold=0.65):
    occ = grid.occupied(threshold)
    gt = np.zeros_like(occ)
    hits, n_in = 0, 0
    pad = grid.res
    for ob in scene.obstacles:
        lo, hi = ob.lo2 - pad, ob.hi2 + pad
        inside = (grid.cx >= lo[0]) & (grid.cx <= hi[0]) & (grid.cy >= lo[1]) & (grid.cy <= hi[1])
        if inside.any():
            n_in += 1
            hits += bool((occ & inside).any())
        gt |= inside
    n_occ = int(occ.sum())
    return {"occupied_cells": n_occ,
            "precision": float((occ & gt).sum() / n_occ) if n_occ else None,
            "object_hit_rate": hits / n_in if n_in else None}


def process_scene(scene_id, rng, cfg):
    sc = generate_scene(scene_id, rng, **cfg["scene"])
    readings = simulate_ultrasonic(sc, rng, UltrasonicConfig(**cfg["ultrasonic"]))
    e = cfg["estimator"]
    temp_meas = measure_temperature(sc, rng, e["temp_sensor_sigma_c"])
    pings = [r["pings"] for r in readings]
    est = [estimate_distance(p, temp_meas, e["threshold"], min_valid=e["min_valid"]) for p in pings]
    est_uncomp = [estimate_distance(p, e["assumed_temp_c"], e["threshold"], min_valid=e["min_valid"]) for p in pings]
    est_single = [estimate_distance(p[:1], temp_meas, e["threshold"], min_valid=1) for p in pings]

    points, _ = simulate_lidar(sc, rng, LidarConfig(**cfg["lidar"]))
    dets = detect_objects(points, FRONT_BUMPER, est, **cfg["detector"])
    heights = [estimate_height(d, FRONT_BUMPER, est) for d in dets]

    grid = OccupancyGrid(**cfg["occupancy"])
    grid.update_lidar(points, (LIDAR.x, LIDAR.y), z_ground=cfg["detector"]["z_ground"])
    for s, d in zip(FRONT_BUMPER, est):
        grid.update_ultrasonic(s, d)

    records, objects = build_records(sc, dets, heights, FRONT_BUMPER, cfg["match_dist"])
    us_rows = [{"scene_id": sc.scene_id, "sensor_id": r["sensor_id"], "temperature_c": sc.temperature_c,
                "true_distance": r["true_distance"], "est": a, "est_uncomp": b, "est_single": c}
               for r, a, b, c in zip(readings, est, est_uncomp, est_single)]
    return {"scene": sc, "records": records, "objects": objects, "ultrasonic": us_rows,
            "occupancy": occupancy_scores(grid, sc)}


def build_dataset(n_scenes, seed=0, cfg=None):
    cfg = cfg or load_config()
    rng = np.random.default_rng(seed)
    out = {"records": [], "objects": [], "ultrasonic": [], "occupancy": [], "scenes": []}
    for i in range(n_scenes):
        r = process_scene(i, rng, cfg)
        out["scenes"].append(r["scene"].to_dict())
        for k in ("records", "objects", "ultrasonic"):
            out[k].extend(r[k])
        out["occupancy"].append(r["occupancy"])
    return out
