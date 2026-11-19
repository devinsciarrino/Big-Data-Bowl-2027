"""Engineered Combine movement features for every OL drill, one row per lineman.

Every tracked rep of every OL drill (40, short shuttle, 3-cone, wave, mirror, pass-rush drop,
screen, 3 pulls) gets the same generic kinematic summary (``rep_features``), averaged over a
player's reps of that drill. The 40 also contributes its speed curve (speed every 0.1 s for
the first 1.5 s after onset). Columns are ``<drill>__<feature>``.

No OL drill tracks a ball or another stimulus, so there is no reaction-time feature to
match game get-off; these features describe how a lineman moves, not how fast he reacts.
"""

from __future__ import annotations

import numpy as np
import polars as pl

from bdb27.data import load
from bdb27.oline.pulls import combine_ol_ids, onset_index

DRILLS = {  # drill_name -> short key (two mirror spellings merge)
    "FORTY_YARD_DASH": "forty",
    "SHORT_SHUTTLE": "shuttle",
    "THREE_CONE_DRILL": "cone3",
    "FIVE_YARD_WAVE_DRILL_SLIDE_AND_SHUFFLE": "wave",
    "PASS_PRO_MIRROR_DRILL": "mirror",
    "PASS_PRO-MIRROR_DRILL": "mirror",
    "PASS_RUSH_DROP": "drop",
    "SCREEN_DRILL": "screen",
    "OL_PULL_DRILL_FOLD_BLOCK_RIGHT": "pull_fold",
    "OL_PULL_DRILL_DEEP_SHORT_PULL_LEFT": "pull_short",
    "OL_PULL_DRILL_LONG_PULL_RIGHT": "pull_long",
}
ONSET_SPEED, ONSET_FRAMES = 0.5, 2
CURVE_T = np.round(np.arange(0.1, 1.51, 0.1), 1)  # 40 speed-curve sample times


def rep_features(t: np.ndarray, x: np.ndarray, y: np.ndarray, s: np.ndarray, a: np.ndarray
                 ) -> dict[str, float]:
    """Generic movement summary of one rep (any drill). Time is from movement onset."""
    nan = float("nan")
    i0 = onset_index(s, ONSET_SPEED, ONSET_FRAMES) or 0
    t, x, y, s, a = t[i0:] - t[i0], x[i0:], y[i0:], s[i0:], a[i0:]
    if len(t) < 5:
        return {}
    step = np.r_[0.0, np.hypot(np.diff(x), np.diff(y))]
    path = np.cumsum(step)
    ds = np.gradient(s, t)
    peak = float(s.max())
    i_pk = int(s.argmax())

    def at(v: np.ndarray, tt: float) -> float:
        return float(np.interp(tt, t, v)) if tt <= t[-1] else nan

    def first_time(v: np.ndarray, target: float) -> float:
        idx = np.flatnonzero(v >= target)
        return float(t[idx[0]]) if idx.size else nan

    # Redirects: interior local speed minima below 50% of peak (stops / changes of direction).
    interior = np.flatnonzero((s[1:-1] <= s[:-2]) & (s[1:-1] <= s[2:]) & (s[1:-1] < 0.5 * peak)) + 1
    interior = interior[(interior > 2) & (interior < len(s) - 3)]
    low = s < 0.5 * peak
    low_frames = low[2:-3].sum() if len(low) > 5 else 0
    return {
        "peak_speed": peak,
        "time_to_peak": float(t[i_pk]),
        "peak_accel": float(ds.max()),
        "peak_decel": float(-ds.min()),
        "peak_a": float(a.max()),
        "speed_03": at(s, 0.3),
        "speed_05": at(s, 0.5),
        "dist_05": at(path, 0.5),
        "dist_10": at(path, 1.0),
        "time_to_2yd": first_time(path, 2.0),
        "mean_speed": float(path[-1] / t[-1]) if t[-1] > 0 else nan,
        "duration": float(t[-1]),
        "n_redirects": float(len(interior)),
        "redirect_retention": float(np.mean(s[interior]) / peak) if len(interior) and peak else nan,
        "low_speed_time": float(low_frames) * 0.1,
        "jerk": float(np.std(np.gradient(ds, t))),
    }


def drill_frames() -> pl.DataFrame:
    ct = load("combine_tracking", lazy=True)
    return (ct.filter(pl.col("entity_type") == "PLAYER", pl.col("drill_name").is_in(list(DRILLS)),
                      pl.col("nfl_id").is_in(combine_ol_ids().implode()))
            .with_columns(pl.col("time").str.to_datetime(),
                          drill=pl.col("drill_name").replace_strict(DRILLS),
                          rep_id=pl.concat_str("event_id", "nfl_id", "drill_name", "attempt",
                                               separator="|"))
            .sort("rep_id", "time")
            .with_columns(t=(pl.col("time") - pl.col("time").first().over("rep_id"))
                          .dt.total_milliseconds() / 1000)
            .select("rep_id", "nfl_id", "drill", "t", "x", "y", "s", "a")
            .collect())


def player_features() -> pl.DataFrame:
    """One row per Combine OL: per-drill mean of rep features, 40 speed curve, measurables."""
    frames = drill_frames()
    rows = []
    for (rep_id,), r in frames.group_by(["rep_id"], maintain_order=True):
        t, x, y, s, a = (r[c].to_numpy() for c in ("t", "x", "y", "s", "a"))
        f = rep_features(t, x, y, s, a)
        if not f:
            continue
        drill = r["drill"][0]
        if drill == "forty":
            i0 = onset_index(s, ONSET_SPEED, ONSET_FRAMES) or 0
            tt = t[i0:] - t[i0]
            f |= {f"curve_{c:.1f}": float(np.interp(c, tt, s[i0:])) for c in CURVE_T}
        rows.append({"nfl_id": r["nfl_id"][0], "drill": drill, **f})
    reps = pl.DataFrame(rows).fill_nan(None)
    feat_cols = [c for c in reps.columns if c not in ("nfl_id", "drill")]
    per = reps.group_by("nfl_id", "drill").agg([pl.col(c).mean() for c in feat_cols])
    wide = None
    for drill in sorted(set(DRILLS.values())):
        d = per.filter(pl.col("drill") == drill).drop("drill")
        d = d.select("nfl_id", *[pl.col(c).alias(f"{drill}__{c}") for c in feat_cols
                                  if d[c].null_count() < d.height])
        wide = d if wide is None else wide.join(d, on="nfl_id", how="full", coalesce=True)
    meas = load("combine_results").filter(pl.col("combine_position") == "OL").select(
        "nfl_id", *[pl.col(c).alias(f"meas__{c}") for c in (
            "combine_height", "combine_weight", "hand_size", "arm_length", "wing_span",
            "ten_yd_split", "forty", "vertical", "broad_jump", "three_cone", "short_shuttle",
            "bench_reps")])
    return meas.join(wide, on="nfl_id", how="left")
