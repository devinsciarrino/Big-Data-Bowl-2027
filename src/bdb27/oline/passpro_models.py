"""Pass protection links, on a small pre-specified metric set.

A. game set movement  -> game pressure allowed   (does the in-game movement matter?)
B. Combine drill      -> same game movement      (does the drill predict the movement?)
C. Combine drill      -> game pressure allowed   (the Big Data Bowl linkage)

Outcome: each lineman's adjusted pressure = random intercept of a snap-level mixed model of
``peak_pressure_probability_allowed`` (split-half reliability 0.85) with position (T/G/C),
dropback duration, down, yards to go and rushers encountered as fixed effects.
For A, movement and pressure come from disjoint random halves of a lineman's snaps (and the
reverse split), so one bad snap can't drive both sides.
All correlations are within position (T/G/C-centered Spearman) with bootstrap CIs.

Drop drill: the two reps are mirror-image versions (one breaks right, one left) and don't agree
(rep-to-rep r ~ 0), so each version is its own feature (``drop_R`` / ``drop_L``).
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import polars as pl
import statsmodels.formula.api as smf

from bdb27.data import PROCESSED, load

PASSPRO = PROCESSED / "passpro"
MIN_SNAPS = 100
GAME_METRICS = ("getoff_s", "time_to_1yd", "set_peak_speed", "set_dist_10")
DRILL_METRICS = {
    "drop_R": ("time_to_1yd", "set_peak_speed", "set_dist_10"),
    "drop_L": ("time_to_1yd", "set_peak_speed", "set_dist_10"),
    "mirror": ("reversal_rate", "reaccel_03", "decel_into"),
    "wave": ("reversal_rate", "reaccel_03", "decel_into"),
}
MEASURABLES = ("arm_length", "combine_weight", "ten_yd_split", "short_shuttle", "three_cone")
OUTCOME = "peak_pressure_probability_allowed"


def adjusted_pressure(snaps: pl.DataFrame) -> pl.DataFrame:
    """Random intercept per lineman for OUTCOME, context-adjusted."""
    d = snaps.select("nfl_id", OUTCOME, "lined_up_position", "dropback_duration", "down",
                     "yards_to_go", "pass_rushers_encountered").drop_nulls().to_pandas()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = smf.mixedlm(f"{OUTCOME} ~ C(lined_up_position) + dropback_duration + C(down)"
                          " + yards_to_go + pass_rushers_encountered", d,
                          groups=d["nfl_id"]).fit(reml=True, method="lbfgs")
    return pl.DataFrame({"nfl_id": [int(k) for k in res.random_effects],
                         "pressure_adj": [float(np.asarray(v)[0])
                                          for v in res.random_effects.values()]})


def drill_table(reps: pl.DataFrame) -> pl.DataFrame:
    """Per lineman: drill metrics, with drop reps split by break direction."""
    drop = reps.filter(pl.col("drill") == "drop")
    side = drill_break_side()
    drop = drop.join(side, on="rep_id", how="left")
    parts = []
    for name, sel in (("drop_R", drop.filter(pl.col("break_side") == "R")),
                      ("drop_L", drop.filter(pl.col("break_side") == "L")),
                      ("mirror", reps.filter(pl.col("drill") == "mirror")),
                      ("wave", reps.filter(pl.col("drill") == "wave"))):
        parts.append(sel.group_by("nfl_id").agg(
            [pl.col(m).mean().alias(f"{name}__{m}") for m in DRILL_METRICS[name]]))
    out = parts[0]
    for p in parts[1:]:
        out = out.join(p, on="nfl_id", how="full", coalesce=True)
    return out


def drill_break_side() -> pl.DataFrame:
    """For each drop rep: does the path break right (R) or left (L) of its initial set line?"""
    from bdb27.oline.combine_features import drill_frames

    f = drill_frames().filter(pl.col("drill") == "drop")
    rows = []
    for (rep_id,), r in f.group_by(["rep_id"]):
        x = (r["x"] - r["x"][0]).to_numpy()
        y = (r["y"] - r["y"][0]).to_numpy()
        i = np.flatnonzero(np.hypot(x, y) >= 1.0)
        if not i.size:
            continue
        a0 = np.arctan2(y[i[0]], x[i[0]])
        a1 = np.arctan2(y[-1], x[-1])
        turn = (a1 - a0 + np.pi) % (2 * np.pi) - np.pi
        rows.append({"rep_id": rep_id, "break_side": "L" if turn > 0 else "R"})
    return pl.DataFrame(rows)


def player_table(seed: int = 0) -> pl.DataFrame:
    snaps = pl.read_parquet(PASSPRO / "game_snaps.parquet")
    reps = pl.read_parquet(PASSPRO / "combine_reps.parquet")
    keep = snaps.group_by("nfl_id").len().filter(pl.col("len") >= MIN_SNAPS).select("nfl_id")
    snaps = snaps.join(keep, on="nfl_id")
    rng = np.random.default_rng(seed)
    snaps = snaps.with_columns(half=pl.Series(rng.integers(0, 2, snaps.height)))

    game = snaps.group_by("nfl_id").agg([pl.col(m).mean() for m in GAME_METRICS],
                                        snaps=pl.len())
    halves = [snaps.filter(pl.col("half") == h) for h in (0, 1)]
    hm = [h.group_by("nfl_id").agg([pl.col(m).mean().alias(f"{m}__h{i}") for m in GAME_METRICS])
          for i, h in enumerate(halves)]
    hp = [adjusted_pressure(h).rename({"pressure_adj": f"pressure_adj__h{i}"})
          for i, h in enumerate(halves)]
    pos = load("players").select("nfl_id", "nfl_position")
    meas = load("combine_results").select("nfl_id", *MEASURABLES)
    out = (game.join(adjusted_pressure(snaps), on="nfl_id")
           .join(hm[0], on="nfl_id").join(hm[1], on="nfl_id")
           .join(hp[0], on="nfl_id").join(hp[1], on="nfl_id")
           .join(pos, on="nfl_id").join(meas, on="nfl_id", how="left")
           .join(drill_table(reps), on="nfl_id", how="left"))
    return out


def _within(df: pl.DataFrame, cols: list[str]) -> pl.DataFrame:
    return df.with_columns([(pl.col(c) - pl.col(c).mean().over("nfl_position")).alias(c)
                            for c in cols])


def spearman_ci(a: np.ndarray, b: np.ndarray, n_boot: int = 2000, seed: int = 0
                ) -> tuple[float, float, float, int]:
    ok = ~(np.isnan(a) | np.isnan(b))
    a, b = a[ok], b[ok]
    rk = lambda v: pd.Series(v).rank().to_numpy()
    r = float(np.corrcoef(rk(a), rk(b))[0, 1])
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        i = rng.integers(0, len(a), len(a))
        boots.append(np.corrcoef(rk(a[i]), rk(b[i]))[0, 1])
    lo, hi = np.nanquantile(boots, [0.025, 0.975])
    return r, float(lo), float(hi), len(a)


def links(pt: pl.DataFrame | None = None) -> pl.DataFrame:
    """All three links as one table of within-position Spearman r with 95% bootstrap CIs."""
    pt = player_table() if pt is None else pt
    drill_cols = [c for c in pt.columns if "__" in c and c.split("__")[0] in DRILL_METRICS]
    half_cols = [c for c in pt.columns if c.endswith(("__h0", "__h1"))]
    num = [*GAME_METRICS, "pressure_adj", *MEASURABLES, *drill_cols, *half_cols]
    w = _within(pt, num)
    rows = []
    for m in GAME_METRICS:  # A: movement from one half vs pressure from the other, both ways
        r0 = spearman_ci(w[f"{m}__h0"].to_numpy(), w["pressure_adj__h1"].to_numpy())
        r1 = spearman_ci(w[f"{m}__h1"].to_numpy(), w["pressure_adj__h0"].to_numpy())
        rows.append({"link": "A game->pressure", "x": m, "y": "pressure_adj",
                     "r": (r0[0] + r1[0]) / 2, "lo": (r0[1] + r1[1]) / 2,
                     "hi": (r0[2] + r1[2]) / 2, "n": r0[3]})
    for dc in drill_cols:  # B: drill set metrics vs the same game metric
        metric = dc.split("__")[1]
        if metric in GAME_METRICS:
            r = spearman_ci(w[dc].to_numpy(), w[metric].to_numpy())
            rows.append({"link": "B drill->game", "x": dc, "y": metric, "r": r[0], "lo": r[1],
                         "hi": r[2], "n": r[3]})
    for xc in [*drill_cols, *MEASURABLES]:  # C: drill / measurable vs adjusted pressure
        r = spearman_ci(w[xc].to_numpy(), w["pressure_adj"].to_numpy())
        rows.append({"link": "C drill->pressure" if xc in drill_cols else "C measurable->pressure",
                     "x": xc, "y": "pressure_adj", "r": r[0], "lo": r[1], "hi": r[2], "n": r[3]})
    return pl.DataFrame(rows)
