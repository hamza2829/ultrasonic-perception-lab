"""Match detections to simulated ground truth and write labeled records as JSON and CSV.

Usage: python -m labeling.label_tool --scenes 50 --seed 0 --out labels/
"""
import argparse
import csv
import json
import math
import os

from upl_perception.geometry import point_box_distance

DETECTION_FIELDS = ["scene_id", "det_id", "source", "cx", "cy", "range", "extent_x", "extent_y", "n_points",
                    "max_z", "mean_z", "height_est", "height_lidar", "us_lower", "us_upper", "height_source",
                    "temperature_c", "label", "gt_obj_id", "gt_height"]
OBJECT_FIELDS = ["scene_id", "obj_id", "kind", "x", "y", "length", "width", "height", "range",
                 "detected", "n_detections"]


def match_detection(det, scene, sensors, max_dist=1.0, us_tol=0.4):
    """Ground-truth obstacle that caused a detection, or None (= clutter)."""
    best, best_cost = None, math.inf
    if det.source == "lidar":
        for ob in scene.obstacles:
            cost = point_box_distance(det.cx, det.cy, ob.lo2, ob.hi2)
            if cost <= max_dist and cost < best_cost:
                best, best_cost = ob, cost
        return best
    by_id = {s.sensor_id: s for s in sensors}
    for sid, d in zip(det.sensor_ids, det.us_ranges):
        s = by_id[sid]
        for ob in scene.obstacles:
            cost = abs(s.cone_range(ob.lo2, ob.hi2) - d)
            if cost <= us_tol and cost < best_cost:
                best, best_cost = ob, cost
    return best


def build_records(scene, detections, heights, sensors, max_dist=1.0):
    records, hits = [], {}
    for det, h in zip(detections, heights):
        ob = match_detection(det, scene, sensors, max_dist)
        if ob is not None:
            hits[ob.obj_id] = hits.get(ob.obj_id, 0) + 1
        records.append({
            "scene_id": scene.scene_id, "det_id": det.det_id, "source": det.source,
            "cx": det.cx, "cy": det.cy, "range": det.range, "extent_x": det.extent_x, "extent_y": det.extent_y,
            "n_points": det.n_points, "max_z": det.max_z, "mean_z": det.mean_z,
            "height_est": h.height, "height_lidar": h.height_lidar, "us_lower": h.us_lower,
            "us_upper": h.upper, "height_source": h.source, "temperature_c": scene.temperature_c,
            "label": ob.kind if ob is not None else "clutter",
            "gt_obj_id": ob.obj_id if ob is not None else None,
            "gt_height": ob.height if ob is not None else None,
        })
    objects = [{**ob.to_dict(), "scene_id": scene.scene_id, "range": math.hypot(ob.x, ob.y),
                "detected": ob.obj_id in hits, "n_detections": hits.get(ob.obj_id, 0)}
               for ob in scene.obstacles]
    return records, objects


def clean(v):
    if hasattr(v, "item"):
        v = v.item()
    if isinstance(v, float) and not math.isfinite(v):
        return None
    return v


def write_json(records, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump([{k: clean(v) for k, v in r.items()} for r in records], f, indent=1, allow_nan=False)


def write_csv(records, path, fields=None):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fields = fields or (list(records[0].keys()) if records else [])
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in records:
            w.writerow({k: "" if clean(r.get(k)) is None else clean(r.get(k)) for k in fields})


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_labels(dataset, out_dir):
    write_json(dataset["records"], os.path.join(out_dir, "detections.json"))
    write_csv(dataset["records"], os.path.join(out_dir, "detections.csv"), DETECTION_FIELDS)
    write_json(dataset["objects"], os.path.join(out_dir, "objects.json"))
    write_csv(dataset["objects"], os.path.join(out_dir, "objects.csv"), OBJECT_FIELDS)


def main(argv=None):
    from labeling.dataset import build_dataset, load_config

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scenes", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--config", default=None)
    ap.add_argument("--out", default="labels")
    a = ap.parse_args(argv)
    ds = build_dataset(a.scenes, a.seed, load_config(a.config))
    write_labels(ds, a.out)
    print(f"wrote {len(ds['records'])} detections and {len(ds['objects'])} objects to {a.out}")


if __name__ == "__main__":
    main()
