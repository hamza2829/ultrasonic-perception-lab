import math

import numpy as np
import pytest

from upl_perception.geometry import point_box_distance, ray_aabb
from upl_perception.layout import FRONT_BUMPER, echo_points
from upl_perception.tof import (distance_to_tof, estimate_distance, first_echo, speed_of_sound,
                                tof_to_distance)


def test_speed_of_sound_at_zero_celsius():
    assert speed_of_sound(0.0) == pytest.approx(331.3)


def test_speed_of_sound_at_twenty_celsius():
    assert speed_of_sound(20.0) == pytest.approx(343.2, abs=0.1)


def test_speed_of_sound_increases_with_temperature():
    temps = np.linspace(-20, 40, 13)
    v = [speed_of_sound(t) for t in temps]
    assert all(b > a for a, b in zip(v, v[1:]))


def test_speed_of_sound_below_absolute_zero_raises():
    with pytest.raises(ValueError):
        speed_of_sound(-300.0)


@pytest.mark.parametrize("d,temp", [(0.3, -10.0), (1.0, 0.0), (2.5, 20.0), (5.0, 35.0)])
def test_tof_roundtrip(d, temp):
    assert tof_to_distance(distance_to_tof(d, temp), temp) == pytest.approx(d)


def test_first_echo_skips_weak_echoes():
    assert first_echo([(0.001, 0.01), (0.002, 0.5)], threshold=0.03) == 0.002


def test_first_echo_respects_blind_zone():
    assert first_echo([(0.0005, 1.0), (0.003, 0.5)], threshold=0.03, min_time=0.001) == 0.003


def test_first_echo_none_when_empty():
    assert first_echo([], threshold=0.03) is None


def test_median_rejects_one_spurious_early_echo():
    t2, t1 = distance_to_tof(2.0, 20), distance_to_tof(1.0, 20)
    pings = [[(t2, 0.1)], [(t1, 0.05), (t2, 0.1)], [(t2, 0.1)]]
    assert estimate_distance(pings, 20.0) == pytest.approx(2.0)


def test_estimate_nan_when_too_few_valid_pings():
    t2 = distance_to_tof(2.0, 20)
    assert math.isnan(estimate_distance([[(t2, 0.1)], [], []], 20.0, min_valid=2))


def test_wrong_temperature_biases_distance():
    t = distance_to_tof(3.0, -10.0)
    est = estimate_distance([[(t, 0.2)]] * 3, 20.0)
    assert est == pytest.approx(3.0 * speed_of_sound(20.0) / speed_of_sound(-10.0))
    assert est - 3.0 > 0.15  # ~5 % too long when the car assumes 20 C on a -10 C day


def test_ray_hits_box_front_face():
    t = ray_aabb([[0.0, 0.0]], [[1.0, 0.0]], [2.0, -1.0], [3.0, 1.0])
    assert t[0] == pytest.approx(2.0)


def test_ray_misses_box():
    assert np.isinf(ray_aabb([[0.0, 0.0]], [[0.0, 1.0]], [2.0, -1.0], [3.0, 1.0])[0])


def test_box_behind_ray_is_missed():
    assert np.isinf(ray_aabb([[5.0, 0.0]], [[1.0, 0.0]], [2.0, -1.0], [3.0, 1.0])[0])


def test_origin_inside_box_returns_zero():
    assert ray_aabb([[2.5, 0.0]], [[1.0, 0.0]], [2.0, -1.0], [3.0, 1.0])[0] == 0.0


def test_3d_ray_passes_over_low_box():
    assert np.isinf(ray_aabb([[0, 0, 2.0]], [[1, 0, 0]], [2, -1, 0], [3, 1, 1.0])[0])


def test_sensor_cone_range_to_wall():
    s = FRONT_BUMPER[2]
    assert s.cone_range(np.array([4.0, -1.0]), np.array([4.2, 1.0])) == pytest.approx(2.0, abs=1e-6)


def test_lower_beam_edge_reaches_ground():
    s = FRONT_BUMPER[2]
    assert float(s.lower_beam_edge(0.0)) == pytest.approx(0.5)
    assert float(s.lower_beam_edge(3.0)) == 0.0


def test_point_box_distance():
    assert point_box_distance(0.0, 0.0, [3.0, 4.0], [5.0, 6.0]) == pytest.approx(5.0)
    assert point_box_distance(4.0, 5.0, [3.0, 4.0], [5.0, 6.0]) == 0.0


def test_echo_points_skip_nan():
    pts, ids, ds = echo_points(FRONT_BUMPER, [math.nan, 1.0, math.nan, math.nan, 2.0, math.nan])
    assert pts.shape == (2, 2) and ids == [1, 4] and ds == [1.0, 2.0]
