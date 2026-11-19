"""Synthetic tests for the generic drill rep features."""

import numpy as np
import pytest

from bdb27.oline.combine_features import rep_features

DT = 0.1


def shuttle(legs=(5.0, 10.0, 5.0), speed=5.0, accel=10.0):
    """Out-and-back runs along x: accelerate, run, brake to a stop, turn, repeat."""
    x, s, pos, direction = [0.0, 0.0], [0.0, 0.0], 0.0, 1.0
    for leg in legs:
        covered, v = 0.0, 0.0
        while covered < leg - 1e-9:
            remaining = leg - covered
            v = min(speed, v + accel * DT, np.sqrt(2 * accel * remaining))
            v = max(v, 0.6)
            step = min(v * DT, remaining)
            covered += step
            pos += direction * step
            x.append(pos)
            s.append(v)
        x.append(pos)
        s.append(0.2)  # the plant at the line
        direction *= -1
    t = np.arange(len(x)) * DT
    return t, np.array(x), np.zeros(len(x)), np.array(s), np.zeros(len(x))


def test_shuttle_counts_two_interior_redirects():
    f = rep_features(*shuttle())
    assert f["n_redirects"] == 2
    assert f["peak_speed"] == pytest.approx(5.0)
    assert 0 < f["redirect_retention"] < 0.5


def test_straight_sprint_has_no_redirects():
    t = np.arange(0, 3, DT)
    s = np.minimum(0.6 + 4 * t, 8.0)
    x = np.cumsum(s * DT)
    f = rep_features(t, x, np.zeros_like(x), s, np.full_like(t, 4.0))
    assert f["n_redirects"] == 0
    assert f["time_to_2yd"] < 1.0
