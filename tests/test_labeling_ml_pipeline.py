import json
import math
import os
import re

import numpy as np
import pytest

from labeling.dataset import build_dataset, load_config
from labeling.label_tool import build_records, main as label_main, match_detection, read_csv, write_csv, write_json
from ml.baseline import baseline_predict_one
from ml.features import FEATURES, to_matrix
from ml.train import evaluate, split_by_scene, train_and_evaluate, where_ml_loses
from run_pipeline import run
from sim.scene import Obstacle, Scene
from upl_perception.detection import Detection
from upl_perception.height import estimate_height
from upl_perception.layout import FRONT_BUMPER

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = os.path.join(ROOT, "ros2_ws", "src", "upl_perception")
SCENE = Scene(7, 15.0, [Obstacle(0, "car", 6.0, 0.0, 4.0, 1.8, 1.5), Obstacle(1, "pole", 9.0, 3.0, 0.1, 0.1, 2.0)])


def lidar_det(i, cx, cy, max_z=1.0):
    return Detection(i, "lidar", cx, cy, cx - 0.1, cx + 0.1, cy - 0.1, cy + 0.1, 10, max_z, max_z / 2)


def test_match_lidar_detection_to_car():
    assert match_detection(lidar_det(0, 4.1, 0.0), SCENE, FRONT_BUMPER).obj_id == 0


def test_far_detection_is_clutter():
    assert match_detection(lidar_det(0, 13.0, -5.0), SCENE, FRONT_BUMPER) is None


def test_ultrasonic_detection_matched_by_range():
    det = Detection(0, "ultrasonic", 4.0, 0.35, 4.0, 4.0, 0.35, 0.35, 1, sensor_ids=(2,), us_ranges=(2.0,))
    assert match_detection(det, SCENE, FRONT_BUMPER).obj_id == 0


def _records():
    dets = [lidar_det(0, 4.1, 0.0, 1.4), lidar_det(1, 13.0, -5.0)]
    hs = [estimate_height(d, FRONT_BUMPER, [math.nan] * 6) for d in dets]
    return build_records(SCENE, dets, hs, FRONT_BUMPER)


def test_build_records_labels_and_objects():
    recs, objs = _records()
    assert [r["label"] for r in recs] == ["car", "clutter"]
    assert [o["detected"] for o in objs] == [True, False]
    assert recs[0]["gt_height"] == 1.5 and recs[1]["gt_obj_id"] is None


def test_csv_roundtrip(tmp_path):
    recs, _ = _records()
    p = tmp_path / "d.csv"
    write_csv(recs, p)
    back = read_csv(p)
    assert len(back) == 2 and back[0]["label"] == "car" and back[1]["gt_height"] == ""
    assert float(back[0]["cx"]) == pytest.approx(4.1)


def test_json_is_strict_and_nan_free(tmp_path):
    recs, _ = _records()
    p = tmp_path / "d.json"
    write_json(recs, p)
    data = json.loads(p.read_text())
    assert data[1]["gt_height"] is None and data[0]["us_upper"] is None


def test_feature_matrix_has_no_nan():
    recs, _ = _records()
    X = to_matrix(recs)
    assert X.shape == (2, len(FEATURES)) and np.isfinite(X).all()


@pytest.mark.parametrize("h,ex,ey,expected", [(0.15, 0.2, 2.5, "curb"), (1.5, 2.0, 1.8, "car"),
                                             (2.0, 0.1, 0.1, "pole"), (1.7, 0.4, 0.5, "pedestrian")])
def test_baseline_rules(h, ex, ey, expected):
    assert baseline_predict_one({"height_est": h, "extent_x": ex, "extent_y": ey}) == expected


def _synthetic(n=240, seed=0):
    rng = np.random.default_rng(seed)
    proto = {"curb": (0.15, 0.2, 2.5), "pole": (2.0, 0.1, 0.1), "pedestrian": (1.7, 0.4, 0.5), "car": (1.5, 2.0, 1.8)}
    recs = []
    for i in range(n):
        k = list(proto)[i % 4]
        h, ex, ey = (v * rng.uniform(0.9, 1.1) for v in proto[k])
        recs.append({"scene_id": i // 6, "source": "lidar", "range": rng.uniform(3, 14), "extent_x": ex,
                     "extent_y": ey, "n_points": rng.integers(5, 200), "max_z": h, "mean_z": h / 2, "height_est": h,
                     "us_lower": 0.0, "us_upper": None, "label": k})
    return recs


def test_split_has_no_shared_scenes():
    recs = _synthetic()
    tr, te = split_by_scene(recs, 0.3, 0)
    assert not {recs[i]["scene_id"] for i in tr} & {recs[i]["scene_id"] for i in te}


def test_model_learns_separable_data():
    res, _ = train_and_evaluate(_synthetic(), seed=0, n_estimators=50)
    assert res["ml"]["accuracy"] > 0.9 and res["baseline"]["accuracy"] > 0.9
    assert set(res["by_range"]) == {"0-5 m", "5-9 m", "9-100 m"}


def test_evaluate_perfect_predictions():
    e = evaluate(np.array(["a", "b", "b"]), np.array(["a", "b", "b"]), ["a", "b"])
    assert e["accuracy"] == 1.0 and e["macro_f1"] == 1.0 and e["confusion"] == [[1, 0], [0, 2]]


def test_where_ml_loses_reports_slices():
    pc = {"precision": 1.0, "recall": 0.5, "f1": 0.6, "support": 4}
    res = {"classes": ["a"], "ml": {"per_class": {"a": pc}},
           "baseline": {"per_class": {"a": {**pc, "recall": 0.9}}},
           "by_range": {"0-5 m": {"n": 3, "ml": 0.5, "baseline": 0.7}}, "by_source": {}}
    out = where_ml_loses(res)
    assert len(out) == 2 and "recall" in out[0] and "0-5 m" in out[1]


def test_dataset_is_deterministic():
    a, b = build_dataset(3, seed=5), build_dataset(3, seed=5)
    assert [r["label"] for r in a["records"]] == [r["label"] for r in b["records"]]
    assert a["scenes"] == b["scenes"]


def test_dataset_labels_are_known():
    ds = build_dataset(4, seed=2)
    assert {r["label"] for r in ds["records"]} <= {"curb", "pole", "pedestrian", "car", "clutter"}
    assert len(ds["ultrasonic"]) == 4 * 6 and len(ds["occupancy"]) == 4


def test_pipeline_end_to_end(tmp_path):
    m = run(12, 1, str(tmp_path), load_config())
    for f in ("metrics.json", "results.md", "labels/detections.csv", "labels/objects.json"):
        assert (tmp_path / f).exists()
    assert json.loads((tmp_path / "metrics.json").read_text())["n_scenes"] == 12
    assert m["ultrasonic"]["n_readings"] == 72 and "## Classification" in (tmp_path / "results.md").read_text()


def test_label_tool_cli(tmp_path):
    label_main(["--scenes", "3", "--seed", "0", "--out", str(tmp_path)])
    assert sorted(os.listdir(tmp_path)) == ["detections.csv", "detections.json", "objects.csv", "objects.json"]


def _entry_points():
    text = open(os.path.join(PKG, "setup.py"), encoding="utf-8").read()
    return re.findall(r'"(\w+) = (upl_perception\.nodes\.\w+):main"', text)


def test_ros_entry_points_exist():
    eps = _entry_points()
    assert {n for n, _ in eps} == {"sensor_sim", "distance_estimator", "occupancy_map", "object_detector",
                                   "height_estimator"}
    for _, mod in eps:
        src = open(os.path.join(PKG, *mod.split(".")) + ".py", encoding="utf-8").read()
        assert "def main(" in src


def test_launch_file_starts_every_node():
    launch = open(os.path.join(PKG, "launch", "perception.launch.py"), encoding="utf-8").read()
    for name, _ in _entry_points():
        assert f'executable="{name}"' in launch


def test_core_modules_do_not_import_ros():
    core = os.path.join(PKG, "upl_perception")
    for f in os.listdir(core):
        if f.endswith(".py"):
            assert "rclpy" not in open(os.path.join(core, f), encoding="utf-8").read(), f


def test_package_xml_name():
    assert "<name>upl_perception</name>" in open(os.path.join(PKG, "package.xml"), encoding="utf-8").read()
