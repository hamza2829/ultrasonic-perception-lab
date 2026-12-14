"""Feature matrix from labeled detection records."""
import math

import numpy as np

FEATURES = ["range", "extent_x", "extent_y", "n_points", "max_z", "mean_z", "height_est",
            "us_lower", "us_upper", "is_ultrasonic"]
US_UPPER_CAP = 3.0


def _num(v, default):
    if v is None or v == "":
        return default
    v = float(v)
    return default if math.isnan(v) else v


def to_matrix(records):
    rows = [[_num(r["range"], 0.0), _num(r["extent_x"], 0.0), _num(r["extent_y"], 0.0), _num(r["n_points"], 0.0),
             _num(r["max_z"], -1.0), _num(r["mean_z"], -1.0), _num(r["height_est"], -1.0),
             _num(r["us_lower"], 0.0), min(_num(r["us_upper"], US_UPPER_CAP), US_UPPER_CAP),
             1.0 if r["source"] == "ultrasonic" else 0.0] for r in records]
    return np.array(rows, dtype=float).reshape(-1, len(FEATURES))


def labels(records):
    return np.array([r["label"] for r in records])
