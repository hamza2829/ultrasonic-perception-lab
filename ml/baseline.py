"""Hand-written threshold baseline: estimated height and footprint width only."""
import numpy as np

CURB_MAX_H = 0.35
CAR_MIN_W = 1.2
POLE_MAX_W = 0.25


def baseline_predict_one(r):
    h = r.get("height_est")
    h = 0.0 if h is None or h != h else float(h)
    w = max(float(r["extent_x"]), float(r["extent_y"]))
    if h < CURB_MAX_H:
        return "curb"
    if w >= CAR_MIN_W:
        return "car"
    if w <= POLE_MAX_W:
        return "pole"
    return "pedestrian"


def baseline_predict(records):
    return np.array([baseline_predict_one(r) for r in records])
