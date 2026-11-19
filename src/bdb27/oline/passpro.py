"""Pass protection: Combine pass-pro drills vs. the same movements in NFL pass sets.

Two movement phases are measured with ONE definition in drill and game:

1. **Set** (``set_metrics``): the first SET_WINDOW s after movement onset, progress along the
   set direction (origin -> first point SET_AXIS_DIST yd away). Drill: PASS_RUSH_DROP (a ~1-2
   yd set, then a plant and a sprint, so the window stops before the plant). Game: every
   pass-block snap, from the snap.
2. **Lateral redirects** (``redirect_metrics``): sign flips of velocity along the lateral axis,
   with real lateral movement (> LAT_VMIN) on both sides of the flip. Lateral axis: the line of
   scrimmage in games (a lineman keeps retreating while he slides, so his overall heading rarely
   flips; only ~1% of snaps had a > 90 deg heading reversal); the principal axis of the shuffle
   phase in the mirror / wave drills (cut before the closing sprint). Game window: snap -> end
   of the dropback (<= 3 s).

Pre-specified metric set (chosen before looking at outcomes, after Result 2 showed screening
~150 features at n ~ 79 has no power): set ``time_to_1yd``, ``set_peak_speed``, ``speed_05``;
redirect ``reaccel_03`` (lateral speed 0.3 s after a flip: how fast he gets going the other way),
``decel_into`` (lateral speed 0.3 s before: how much he was carrying into the change).
"""

from __future__ import annotations

import numpy as np
import polars as pl

from bdb27.data import load
from bdb27.oline.combine_features import drill_frames
from bdb27.oline.pulls import combine_ol_ids, onset_index, run_snap_frames

ONSET_SPEED, ONSET_FRAMES = 0.5, 2
SET_WINDOW = 1.2  # s after onset
SET_AXIS_DIST = 1.0  # yd
REV_LOOK = 0.2  # s each side of a flip that must show real lateral movement
LAT_VMIN = 0.5  # yd/s lateral speed required on both sides of a flip
SPRINT_SPEED = 4.5  # yd/s; drill shuffle phase ends before the closing sprint reaches this
DRILL_SET = ("drop",)
DRILL_REDIRECT = ("mirror", "wave")
SET_KEYS = ("time_to_1yd", "set_peak_speed", "speed_05", "set_dist_10")
REV_KEYS = ("n_reversals", "reversal_rate", "reaccel_03", "decel_into", "speed_at_flip")


# --------------------------------------------------------------------------- metrics


def set_metrics(t: np.ndarray, x: np.ndarray, y: np.ndarray, s: np.ndarray) -> dict[str, float]:
    """Set-phase quickness, from movement onset. Units: s, yd/s, yd."""
    out = dict.fromkeys(SET_KEYS, float("nan"))
    i0 = onset_index(s, ONSET_SPEED, ONSET_FRAMES)
    if i0 is None:
        return out
    j = max(i0 - 1, 0)
    t, x, y, s = t[j:] - t[i0], x[j:] - x[j], y[j:] - y[j], s[j:]
    d = np.hypot(x, y)
    far = np.flatnonzero(d >= SET_AXIS_DIST)
    if far.size:
        k = far[0]
        ex = np.array([x[k], y[k]]) / d[k]
        prog = x * ex[0] + y * ex[1]
        i1 = np.flatnonzero(prog >= SET_AXIS_DIST)
        if i1.size:
            i = i1[0]
            out["time_to_1yd"] = float(np.interp(SET_AXIS_DIST, [prog[i - 1], prog[i]],
                                                 [t[i - 1], t[i]])) if i > 0 else float(t[i])
    win = t <= SET_WINDOW + 1e-9
    out["set_peak_speed"] = float(s[win].max())
    if t[-1] >= 0.5:
        out["speed_05"] = float(np.interp(0.5, t, s))
    if t[-1] >= 1.0:
        out["set_dist_10"] = float(np.interp(1.0, t, d))
    return out


def reversals(t: np.ndarray, lat: np.ndarray) -> list[int]:
    """Indices where lateral velocity changes sign with |v| > LAT_VMIN REV_LOOK s each side."""
    v = np.gradient(lat, t)
    n = round(REV_LOOK / 0.1)
    out: list[int] = []
    for i in range(n, len(v) - n):
        if v[i - 1] * v[i] > 0 or (v[i - 1] == 0 and v[i] == 0):
            continue  # no sign change between i-1 and i
        if abs(v[i - n]) < LAT_VMIN or abs(v[i + n - 1]) < LAT_VMIN:
            continue
        if np.sign(v[i - n]) == np.sign(v[i + n - 1]):
            continue
        if out and i - out[-1] < n:
            continue
        out.append(i)
    return out


def principal_axis(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Projection of a path onto its first principal axis (the drill's shuffle line)."""
    xy = np.c_[x - x.mean(), y - y.mean()]
    _, _, vt = np.linalg.svd(xy, full_matrices=False)
    return xy @ vt[0]


def redirect_metrics(t: np.ndarray, lat: np.ndarray, s: np.ndarray) -> dict[str, float]:
    """Mean lateral-redirect quality over a rep's flips (NaN where a rep has none)."""
    out = dict.fromkeys(REV_KEYS, float("nan"))
    idx = reversals(t, lat)
    dur = float(t[-1] - t[0])
    out["n_reversals"] = float(len(idx))
    out["reversal_rate"] = len(idx) / dur if dur > 0 else float("nan")
    if not idx:
        return out
    v = np.abs(np.gradient(lat, t))
    k = round(0.3 / 0.1)
    out.update(reaccel_03=float(np.mean([v[min(i + k, len(v) - 1)] for i in idx])),
               decel_into=float(np.mean([v[max(i - k, 0)] for i in idx])),
               speed_at_flip=float(np.mean(s[idx])))
    return out


def shuffle_phase(t: np.ndarray, s: np.ndarray) -> slice:
    """Drill frames before the closing sprint (first time speed hits SPRINT_SPEED, minus 0.5 s)."""
    hit = np.flatnonzero(s >= SPRINT_SPEED)
    if not hit.size:
        return slice(None)
    end = np.searchsorted(t, t[hit[0]] - 0.5)
    return slice(0, max(end, 1))


# ----------------------------------------------------------------------------- Combine


def combine_reps() -> pl.DataFrame:
    """One row per Combine pass-pro drill rep: set metrics (drop) or redirect metrics."""
    frames = drill_frames().filter(pl.col("drill").is_in(DRILL_SET + DRILL_REDIRECT))
    rows = []
    for (rep_id,), r in frames.group_by(["rep_id"], maintain_order=True):
        t, x, y, s = (r[c].to_numpy() for c in ("t", "x", "y", "s"))
        drill = r["drill"][0]
        if drill in DRILL_SET:
            m = set_metrics(t, x, y, s)
        else:
            ph = shuffle_phase(t, s)
            m = (redirect_metrics(t[ph], principal_axis(x[ph], y[ph]), s[ph])
                 if len(t[ph]) >= 5 else {})
        rows.append({"rep_id": rep_id, "nfl_id": r["nfl_id"][0], "drill": drill, **m})
    return pl.DataFrame(rows).fill_nan(None)


# -------------------------------------------------------------------------------- Game


def pass_block_plays() -> pl.DataFrame:
    """Pass-block snaps (pressure fields populated) of Combine OL at T/G/C."""
    pp = load("player_play")
    return pp.filter(
        pl.col("nfl_id").is_in(combine_ol_ids().implode()),
        pl.col("lined_up_position").is_in(["T", "G", "C"]),
        pl.col("pressure_allowed").is_not_null(),
    ).select("game_id", "play_id", "nfl_id", "team_abbr", "lined_up_position", "play_direction",
             "down", "yards_to_go", "offense_formation", "dropback_duration",
             "pass_rushers_encountered", "pressure_allowed", "sack_allowed",
             "peak_pressure_probability_allowed", "time_to_pressure_allowed", "quick_pressure",
             "unblocked_pressure", "team_coverage_man_zone")


def game_snaps(plays: pl.DataFrame | None = None) -> pl.DataFrame:
    """One row per pass-block snap: set + redirect metrics (field frame, from the snap)."""
    plays = pass_block_plays() if plays is None else plays
    frames = run_snap_frames(plays)  # generic: field frame from snap to 3 s for these keys
    drop_end = plays.select("game_id", "play_id", "nfl_id", "dropback_duration")
    k = ["game_id", "play_id", "nfl_id"]
    frames = frames.join(drop_end, on=k).filter(pl.col("t_snap") >= 0)
    rows = []
    for key, r in frames.group_by(k, maintain_order=True):
        t, x, y, s = (r[c].to_numpy() for c in ("t_snap", "fx", "fy", "s"))
        m = set_metrics(t, x, y, s)
        m["getoff_s"] = float(t[i]) if (i := onset_index(s, ONSET_SPEED, ONSET_FRAMES)) is not None \
            else float("nan")
        db = r["dropback_duration"][0]
        end = min(float(db), 3.0) if db is not None else 3.0
        w = t <= end + 1e-9
        m |= redirect_metrics(t[w], y[w], s[w]) if w.sum() >= 5 else {}
        rows.append(dict(zip(k, key), **m))
    return pl.DataFrame(rows).fill_nan(None).join(plays, on=k, how="left")
