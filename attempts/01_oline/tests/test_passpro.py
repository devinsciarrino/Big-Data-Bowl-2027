"""Synthetic tests for pass-set and lateral-redirect metrics."""

import math

import numpy as np
import pytest

from bdb27.oline.passpro import principal_axis, redirect_metrics, reversals, set_metrics

DT = 0.1


def test_set_metrics_constant_speed_backpedal():
    t = np.round(np.arange(0, 2.0, DT), 1)
    s = np.where(t < 0.3, 0.0, 2.0)
    x = -np.concatenate([[0.0], np.cumsum(s[1:] * DT)])  # straight back
    m = set_metrics(t, x, np.zeros_like(x), s)
    # 1 yd at 2 yd/s = 0.5 s; movement starts between frames, so 0.4-0.5 s from onset
    assert 0.39 <= m["time_to_1yd"] <= 0.51
    assert m["set_peak_speed"] == 2.0


def shuffle(period=2.0, amp=1.0, n=4, retreat=0.0):
    """Sideways sine shuffle (peak lateral speed 2*pi*amp/period ~ 3.1 yd/s) over n periods."""
    t = np.round(np.arange(0, n * period, DT), 2)
    lat = amp * np.sin(2 * np.pi * t / period)
    depth = -retreat * t
    v = np.gradient(lat, t)
    return t, lat, depth, np.hypot(v, retreat)


def test_lateral_flips_counted_even_while_retreating():
    t, lat, _, s = shuffle(retreat=2.0)  # retreating fast: heading never flips 90 deg
    assert len(reversals(t, lat)) == 8  # velocity flips at each position peak, t = 0.5..7.5 s
    m = redirect_metrics(t, lat, s)
    assert m["reaccel_03"] > 1.0
    assert 2.0 <= m["speed_at_flip"] < 3.0  # still retreating at 2 yd/s through the flip


def test_slow_drift_is_not_a_redirect():
    t, lat, _, s = shuffle(amp=0.05)
    m = redirect_metrics(t, lat, s)
    assert m["n_reversals"] == 0 and math.isnan(m["reaccel_03"])


def test_principal_axis_recovers_shuffle_line():
    _, lat, _, _ = shuffle()
    ang = 0.7
    x, y = 3 + lat * np.cos(ang), -2 + lat * np.sin(ang)
    p = principal_axis(x, y)
    assert abs(np.corrcoef(p, lat)[0, 1]) == pytest.approx(1.0, abs=1e-9)
