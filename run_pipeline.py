"""End-to-end run: simulate scenes, run perception, write labels, train/evaluate, write metrics.

Usage: python run_pipeline.py --scenes 400 --seed 0 --out results
"""
import argparse
import json
import math
import os

import numpy as np

from labeling.dataset import build_dataset, load_config
from labeling.label_tool import clean, write_labels
from ml.train import RANGE_BINS, train_and_evaluate

KINDS = ("curb", "pole", "pedestrian", "car")
TEMP_BINS = [(-10.0, 5.0), (5.0, 25.0), (25.0, 35.0)]


def _f(x):
    return x is not None and isinstance(x, (int, float)) and math.isfinite(x)


def _stats(errs):
    errs = np.asarray(errs, dtype=float)
    if not len(errs):
        return {"n": 0, "mae_m": None, "median_m": None, "p95_m": None, "gross_error_rate": None}
    return {"n": int(len(errs)), "mae_m": float(errs.mean()), "median_m": float(np.median(errs)),
            "p95_m": float(np.percentile(errs, 95)), "gross_error_rate": float((errs > 0.3).mean())}


def ultrasonic_summary(rows):
    gt = [r for r in rows if _f(r["true_distance"])]
    no_gt = [r for r in rows if not _f(r["true_distance"])]
    out = {"n_readings": len(rows), "n_with_target": len(gt)}
    for key, name in (("est", "median3_compensated"), ("est_single", "single_ping_compensated"),
                      ("est_uncomp", "median3_uncompensated_20C")):
        s = _stats([abs(r[key] - r["true_distance"]) for r in gt if _f(r[key])])
        s["detection_rate"] = s["n"] / len(gt) if gt else None
        s["false_alarm_rate"] = float(np.mean([_f(r[key]) for r in no_gt])) if no_gt else None
        by_t = {}
        for lo, hi in TEMP_BINS:
            e = [abs(r[key] - r["true_distance"]) for r in gt if _f(r[key]) and lo <= r["temperature_c"] < hi + 1e-9]
            by_t[f"{lo:g}..{hi:g} C"] = _stats(e)["median_m"]
        s["median_err_by_temp"] = by_t
        out[name] = s
    return out


def detection_summary(objects, records):
    def recall(objs):
        return float(np.mean([o["detected"] for o in objs])) if objs else None
    out = {"n_objects": len(objects), "n_detections": len(records), "recall": recall(objects),
           "clutter_fraction": float(np.mean([r["label"] == "clutter" for r in records])) if records else None,
           "duplicate_detections": int(sum(max(o["n_detections"] - 1, 0) for o in objects)),
           "recall_by_kind": {k: recall([o for o in objects if o["kind"] == k]) for k in KINDS},
           "recall_by_range": {f"{lo:g}-{hi:g} m": recall([o for o in objects if lo <= o["range"] < hi])
                               for lo, hi in RANGE_BINS}}
    return out


def height_summary(records):
    m = [r for r in records if r["label"] != "clutter"]
    out = {}
    for k in KINDS:
        lid = [r for r in m if r["label"] == k and r["source"] == "lidar"]
        us = [r for r in m if r["label"] == k and r["source"] == "ultrasonic"]
        out[k] = {
            "n_lidar": len(lid),
            "mae_lidar_only_m": float(np.mean([abs(r["height_lidar"] - r["gt_height"]) for r in lid])) if lid else None,
            "mae_fused_m": float(np.mean([abs(r["height_est"] - r["gt_height"]) for r in lid])) if lid else None,
            "bias_fused_m": float(np.mean([r["height_est"] - r["gt_height"] for r in lid])) if lid else None,
            "n_ultrasonic_only": len(us),
            "mae_ultrasonic_only_m": float(np.mean([abs(r["height_est"] - r["gt_height"]) for r in us])) if us else None,
        }
    return out


def occupancy_summary(occ):
    p = [o["precision"] for o in occ if o["precision"] is not None]
    h = [o["object_hit_rate"] for o in occ if o["object_hit_rate"] is not None]
    return {"mean_precision": float(np.mean(p)) if p else None, "mean_object_hit_rate": float(np.mean(h)) if h else None,
            "mean_occupied_cells": float(np.mean([o["occupied_cells"] for o in occ])) if occ else None}


def _fmt(v, nd=3):
    return "n/a" if v is None else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))


def render_markdown(m):
    L = [f"# Results (seed {m['seed']}, {m['n_scenes']} scenes, config {m['config']['version']})", "",
         "All numbers come from simulated data only.", "", "## Ultrasonic distance (time of flight)", "",
         "| estimator | detection rate | MAE [m] | median [m] | p95 [m] | gross err >0.3 m | false alarms |",
         "|---|---|---|---|---|---|---|"]
    for k in ("median3_compensated", "single_ping_compensated", "median3_uncompensated_20C"):
        s = m["ultrasonic"][k]
        L.append(f"| {k} | {_fmt(s['detection_rate'])} | {_fmt(s['mae_m'])} | {_fmt(s['median_m'])} | "
                 f"{_fmt(s['p95_m'])} | {_fmt(s['gross_error_rate'])} | {_fmt(s['false_alarm_rate'])} |")
    L += ["", "Median absolute error by true air temperature:", "", "| estimator | " +
          " | ".join(m["ultrasonic"]["median3_compensated"]["median_err_by_temp"]) + " |", "|---|---|---|---|"]
    for k in ("median3_compensated", "median3_uncompensated_20C"):
        L.append(f"| {k} | " + " | ".join(_fmt(v, 4) for v in m["ultrasonic"][k]["median_err_by_temp"].values()) + " |")
    d = m["detection"]
    L += ["", "## Detection", "", f"objects {d['n_objects']}, detections {d['n_detections']}, recall {_fmt(d['recall'])}, "
          f"clutter fraction {_fmt(d['clutter_fraction'])}, duplicate detections {d['duplicate_detections']}", "",
          "| | " + " | ".join(d["recall_by_kind"]) + " | " + " | ".join(d["recall_by_range"]) + " |",
          "|---|" + "---|" * (len(d["recall_by_kind"]) + len(d["recall_by_range"])),
          "| recall | " + " | ".join(_fmt(v) for v in d["recall_by_kind"].values()) + " | " +
          " | ".join(_fmt(v) for v in d["recall_by_range"].values()) + " |"]
    L += ["", "## Height (matched detections)", "",
          "| kind | n lidar | MAE lidar only [m] | MAE fused [m] | bias fused [m] | n ultrasonic only | MAE ultrasonic only [m] |",
          "|---|---|---|---|---|---|---|"]
    for k, h in m["height"].items():
        L.append(f"| {k} | {h['n_lidar']} | {_fmt(h['mae_lidar_only_m'])} | {_fmt(h['mae_fused_m'])} | "
                 f"{_fmt(h['bias_fused_m'])} | {h['n_ultrasonic_only']} | {_fmt(h['mae_ultrasonic_only_m'])} |")
    o = m["occupancy"]
    L += ["", "## Occupancy grid", "", f"mean precision {_fmt(o['mean_precision'])}, mean object hit rate "
          f"{_fmt(o['mean_object_hit_rate'])}, mean occupied cells {_fmt(o['mean_occupied_cells'], 1)}"]
    c = m["classification"]
    L += ["", "## Classification (test split by scene)", "",
          f"train {c['n_train']} detections / {c['n_train_scenes']} scenes, test {c['n_test']} / {c['n_test_scenes']}", "",
          "| model | accuracy | macro F1 | " + " | ".join(f"recall {k}" for k in c["classes"]) + " |",
          "|---|---|---|" + "---|" * len(c["classes"])]
    for name, key in (("random forest", "ml"), ("threshold baseline", "baseline")):
        e = c[key]
        L.append(f"| {name} | {_fmt(e['accuracy'])} | {_fmt(e['macro_f1'])} | " +
                 " | ".join(_fmt(e["per_class"][k]["recall"]) for k in c["classes"]) + " |")
    L += ["", "| slice | n | random forest acc | baseline acc |", "|---|---|---|---|"]
    for group in ("by_range", "by_source"):
        for name, v in c[group].items():
            L.append(f"| {name} | {v['n']} | {_fmt(v['ml'])} | {_fmt(v['baseline'])} |")
    L += ["", "Where the model loses to the baseline:", ""]
    L += [f"- {x}" for x in c["ml_loses"]] or ["- nowhere in these slices"]
    return "\n".join(L) + "\n"


def run(n_scenes, seed, out, cfg=None):
    cfg = cfg or load_config()
    ds = build_dataset(n_scenes, seed, cfg)
    write_labels(ds, os.path.join(out, "labels"))
    cls, _ = train_and_evaluate(ds["records"], seed, cfg["ml"]["test_size"], cfg["ml"]["n_estimators"])
    metrics = {"seed": seed, "n_scenes": n_scenes, "config": cfg,
               "ultrasonic": ultrasonic_summary(ds["ultrasonic"]),
               "detection": detection_summary(ds["objects"], ds["records"]),
               "height": height_summary(ds["records"]),
               "occupancy": occupancy_summary(ds["occupancy"]),
               "classification": cls}
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(_deep_clean(metrics), f, indent=1, allow_nan=False)
    with open(os.path.join(out, "results.md"), "w", encoding="utf-8") as f:
        f.write(render_markdown(metrics))
    return metrics


def _deep_clean(v):
    if isinstance(v, dict):
        return {k: _deep_clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_deep_clean(x) for x in v]
    return clean(v)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scenes", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--config", default=None)
    ap.add_argument("--out", default="results")
    a = ap.parse_args(argv)
    m = run(a.scenes, a.seed, a.out, load_config(a.config))
    print(render_markdown(m))


if __name__ == "__main__":
    main()
