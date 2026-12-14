import math

import numpy as np
import pytest

from sim.lidar import LidarConfig, ray_directions, simulate_lidar
from sim.scene import KINDS, SIZES, Obstacle, Scene, generate_scene
from sim.ultrasonic import UltrasonicConfig, simulate_ultrasonic
from upl_perception.tof import estimate_distance

CLEAN = UltrasonicConfig(time_jitter_s=0.0, dropout_prob=0.0, multipath_prob=0.0, noise_echoes_mean=0.0,
                         amp_lognorm_sigma=0.0)


def car_scene(face_x=4.0, temp=20.0):
    return Scene(0, temp, [Obstacle(0, "car", face_x + 1.0, 0.0, 2.0, 1.8, 1.5)])


def curb_scene(face_x):
    return Scene(0, 20.0, [Obstacle(0, "curb", face_x + 0.1, 0.0, 0.2, 3.0, 0.15)])


def test_scene_is_deterministic_for_seed():
    a = generate_scene(0, np.random.default_rng(3)).to_dict()
    b = generate_scene(0, np.random.default_rng(3)).to_dict()
    assert a == b


@pytest.mark.parametrize("seed", range(5))
def test_scene_objects_valid(seed):
    sc = generate_scene(seed, np.random.default_rng(seed))
    assert 2 <= len(sc.obstacles) <= 5
    assert -10.0 <= sc.temperature_c <= 35.0
    for i, a in enumerate(sc.obstacles):
        assert a.kind in KINDS
        assert SIZES[a.kind]["height"][0] <= a.height <= SIZES[a.kind]["height"][1]
        assert a.lo2[0] > 2.0  # in front of the bumper
        for b in sc.obstacles[i + 1:]:
            assert not a.overlaps(b, margin=0.0)


def test_clean_echo_gives_exact_distance():
    r = simulate_ultrasonic(car_scene(), np.random.default_rng(0), CLEAN)[2]
    assert r["true_distance"] == pytest.approx(2.0)
    assert estimate_distance(r["pings"], 20.0) == pytest.approx(2.0, abs=1e-6)


def test_near_curb_is_below_the_beam():
    r = simulate_ultrasonic(curb_scene(3.0), np.random.default_rng(0), CLEAN)[2]
    assert math.isnan(r["true_distance"])


def test_farther_curb_is_heard():
    r = simulate_ultrasonic(curb_scene(4.5), np.random.default_rng(0), CLEAN)[2]
    assert r["true_distance"] == pytest.approx(2.5)


def test_full_dropout_gives_empty_pings():
    cfg = UltrasonicConfig(dropout_prob=1.0, multipath_prob=0.0, noise_echoes_mean=0.0)
    for r in simulate_ultrasonic(car_scene(), np.random.default_rng(0), cfg):
        assert all(p == [] for p in r["pings"])


def test_multipath_ghost_arrives_later():
    cfg = UltrasonicConfig(time_jitter_s=0.0, dropout_prob=0.0, multipath_prob=1.0, noise_echoes_mean=0.0)
    r = simulate_ultrasonic(car_scene(), np.random.default_rng(1), cfg)[2]
    for ping in r["pings"]:
        assert len(ping) == 2
        assert 1.4 <= ping[1][0] / ping[0][0] <= 2.2
        assert ping[1][1] < ping[0][1]


def test_echoes_sorted_and_inside_listen_window():
    cfg = UltrasonicConfig(noise_echoes_mean=5.0)
    for r in simulate_ultrasonic(car_scene(), np.random.default_rng(2), cfg):
        for ping in r["pings"]:
            ts = [t for t, _ in ping]
            assert ts == sorted(ts) and all(0 < t <= cfg.listen_time_s for t in ts)


def test_empty_scene_has_no_target():
    for r in simulate_ultrasonic(Scene(0, 20.0, []), np.random.default_rng(0), CLEAN):
        assert math.isnan(r["true_distance"]) and r["pings"] == [[], [], []]


def test_lidar_ray_directions_are_unit():
    d = ray_directions(LidarConfig())
    assert d.shape == (360 * 16, 3)
    assert np.allclose(np.linalg.norm(d, axis=1), 1.0)


def test_lidar_empty_scene_is_flat_ground():
    pts, lab = simulate_lidar(Scene(0, 20.0, []), np.random.default_rng(0))
    assert len(pts) > 0 and np.all(lab == -1) and np.all(np.abs(pts[:, 2]) < 0.05)


def test_lidar_hits_box_within_its_height():
    pts, lab = simulate_lidar(car_scene(face_x=4.0), np.random.default_rng(0))
    on = pts[lab == 0]
    assert len(on) > 50
    assert on[:, 2].max() <= 1.5 + 0.1 and on[:, 0].min() >= 4.0 - 0.1  # range noise sigma 0.02 m


def test_lidar_full_dropout():
    pts, _ = simulate_lidar(car_scene(), np.random.default_rng(0), LidarConfig(dropout_prob=1.0))
    assert len(pts) == 0
