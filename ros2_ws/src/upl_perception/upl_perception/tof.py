"""Ultrasonic time of flight to distance."""
import math

import numpy as np


def speed_of_sound(temp_c):
    """Speed of sound in dry air [m/s], ideal gas approximation 331.3 * sqrt(1 + T/273.15)."""
    return 331.3 * math.sqrt(1.0 + temp_c / 273.15)


def tof_to_distance(tof_s, temp_c):
    """Round trip time of flight [s] to one-way distance [m]."""
    return speed_of_sound(temp_c) * tof_s / 2.0


def distance_to_tof(distance_m, temp_c):
    return 2.0 * distance_m / speed_of_sound(temp_c)


def first_echo(echoes, threshold, min_time=0.0):
    """Time of the earliest echo with amplitude >= threshold after min_time (blind zone), or None."""
    for t, amp in sorted(echoes, key=lambda e: e[0]):
        if t >= min_time and amp >= threshold:
            return float(t)
    return None


def estimate_distance(pings, temp_c, threshold=0.03, min_range=0.2, max_range=5.5, min_valid=2):
    """Distance from several pings: first echo per ping, then the median over valid pings.

    Returns nan if fewer than min(min_valid, len(pings)) pings gave a valid echo.
    """
    c = speed_of_sound(temp_c)
    min_time = 2.0 * min_range / c
    ds = []
    for ping in pings:
        t = first_echo(ping, threshold, min_time)
        if t is None:
            continue
        d = c * t / 2.0
        if d <= max_range:
            ds.append(d)
    if not ds or len(ds) < min(min_valid, len(pings)):
        return math.nan
    return float(np.median(ds))
