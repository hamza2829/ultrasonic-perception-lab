import math

import numpy as np
import pytest

from upl_perception.detection import Detection, detect_objects, euclidean_cluster, remove_ground
from upl_perception.height import estimate_height
from upl_perception.layout import FRONT_BUMPER
from upl_perception.occupancy import OccupancyGrid

NAN6 = [math.nan] * 6
TAN12 = math.tan(math.radians(12))


def prob_at(g, x, y):
    ix, iy = g.world_to_cell(x, y)
    return g.probabilities()[int(ix), int(iy)]


def test_grid_starts_unknown():
    g = OccupancyGrid()
    assert np.allclose(g.probabilities(), 0.5)


def test_lidar_hit_marks_occupied_and_ray_free():
    g = OccupancyGrid()
    g.update_lidar(np.array([[5.0, 0.05, 1.0]]), (1.0, 0.0))
    assert prob_at(g, 5.0, 0.05) > 0.5
    assert prob_at(g, 3.0, 0.025) < 0.5


def test_ground_return_only_clears_space():
    g = OccupancyGrid()
    g.update_lidar(np.array([[5.0, 0.05, 0.0]]), (1.0, 0.0))
    assert prob_at(g, 5.0, 0.05) < 0.5 and not g.occupied().any()


def test_points_outside_grid_are_ignored():
    g = OccupancyGrid()
    g.update_lidar(np.array([[50.0, 0.0, 1.0]]), (1.0, 0.0))
    assert np.all(g.logodds == 0)


def test_ultrasonic_arc_and_cone():
    g = OccupancyGrid()
    s = FRONT_BUMPER[2]
    g.update_ultrasonic(s, 3.0)
    assert prob_at(g, *s.axis_point(3.0)) > 0.5
    assert prob_at(g, *s.axis_point(1.5)) < 0.5
    assert prob_at(g, 2.5, -3.0) == 0.5


def test_ultrasonic_nan_is_no_update():
    g = OccupancyGrid()
    g.update_ultrasonic(FRONT_BUMPER[0], math.nan)
    assert np.all(g.logodds == 0)


def test_logodds_are_clipped():
    g = OccupancyGrid()
    for _ in range(20):
        g.update_lidar(np.array([[5.0, 0.0, 1.0]]), (1.0, 0.0))
    assert g.logodds.max() == pytest.approx(g.l_max)


def test_ros_grid_data():
    g = OccupancyGrid()
    data = g.to_ros_data()
    assert len(data) == g.nx * g.ny and set(data) == {-1}
    g.update_lidar(np.array([[5.0, 0.0, 1.0]]), (1.0, 0.0))
    data = g.to_ros_data()
    assert max(data) <= 100 and min(data) >= -1 and max(data) > 50


def test_remove_ground():
    pts = np.array([[1, 0, 0.0], [1, 0, 0.05], [1, 0, 0.5]])
    assert remove_ground(pts).tolist() == [False, False, True]


def test_cluster_two_blobs():
    a = np.random.default_rng(0).normal([0, 0], 0.1, (30, 2))
    b = np.random.default_rng(1).normal([5, 5], 0.1, (30, 2))
    lab = euclidean_cluster(np.vstack([a, b]))
    assert len(set(lab[:30])) == 1 and len(set(lab[30:])) == 1 and lab[0] != lab[30]


def test_cluster_empty():
    assert euclidean_cluster(np.zeros((0, 2))).shape == (0,)


def _wall_points():
    ys, zs = np.linspace(-0.5, 0.5, 11), [0.3, 0.6, 0.9]
    return np.array([[4.0, y, z] for y in ys for z in zs])


def test_detect_objects_lidar_clusters():
    pole = np.array([[8.0, 3.0 + 0.02 * i, 0.5 + 0.2 * i] for i in range(6)])
    ground = np.array([[x, 0.0, 0.0] for x in np.linspace(3, 10, 30)])
    lonely = np.array([[12.0, -4.0, 1.0]])
    dets = detect_objects(np.vstack([_wall_points(), pole, ground, lonely]), distances=None)
    assert len(dets) == 2
    wall = min(dets, key=lambda d: d.cx)
    assert wall.extent_y == pytest.approx(1.0) and wall.max_z == pytest.approx(0.9) and wall.n_points == 33


def test_unexplained_echo_becomes_ultrasonic_detection():
    d = NAN6.copy()
    d[2] = 2.0
    dets = detect_objects(np.zeros((0, 3)), FRONT_BUMPER, d)
    assert len(dets) == 1 and dets[0].source == "ultrasonic" and dets[0].sensor_ids == (2,)
    assert dets[0].cx == pytest.approx(2.0 + 2.0 * math.cos(math.radians(5)))


def test_echo_explained_by_lidar_adds_nothing():
    d = NAN6.copy()
    d[2] = 1.97
    dets = detect_objects(_wall_points(), FRONT_BUMPER, d)
    assert [x.source for x in dets] == ["lidar"]


def test_detection_dict_roundtrip():
    det = Detection(3, "ultrasonic", 4.0, 0.2, 4.0, 4.0, 0.2, 0.2, 1, sensor_ids=(2,), us_ranges=(2.0,))
    back = Detection.from_dict(det.to_dict())
    assert back.sensor_ids == (2,) and back.us_ranges == (2.0,) and back.cx == 4.0 and math.isnan(back.max_z)


def test_height_lidar_only_when_out_of_ultrasonic_range():
    det = Detection(0, "lidar", 8.0, 0.0, 7.9, 8.1, -0.1, 0.1, 10, 1.2, 0.8)
    h = estimate_height(det, FRONT_BUMPER, NAN6)
    assert h.height == pytest.approx(1.2) and h.source == "lidar" and math.isinf(h.upper)


def test_height_ultrasonic_only_lower_bound():
    det = Detection(0, "ultrasonic", 3.8, 0.33, 3.8, 3.8, 0.33, 0.33, 1, sensor_ids=(2,), us_ranges=(1.8,))
    d = NAN6.copy()
    d[2] = 1.8
    h = estimate_height(det, FRONT_BUMPER, d)
    assert h.source == "ultrasonic" and h.us_lower == pytest.approx(0.5 - 1.8 * TAN12)


def test_height_fused_raises_low_lidar_estimate():
    det = Detection(0, "lidar", 4.0, 0.0, 3.9, 4.1, -1.0, 1.0, 5, 0.05, 0.04)
    d = NAN6.copy()
    d[2] = 1.85
    h = estimate_height(det, FRONT_BUMPER, d)
    assert h.source == "fused" and h.height == pytest.approx(0.5 - 1.85 * TAN12, abs=1e-6)


def test_height_upper_bound_from_silent_sensors():
    det = Detection(0, "lidar", 3.1, 0.0, 3.05, 3.15, -1.0, 1.0, 5, 0.1, 0.05)
    h = estimate_height(det, FRONT_BUMPER, NAN6)
    assert h.height == pytest.approx(0.1) and h.upper == pytest.approx(0.5 - 1.0 * TAN12, abs=1e-6)
