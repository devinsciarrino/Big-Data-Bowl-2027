"""Flexible-model and engineered-feature check of Combine -> game drive-block signal.

    uv run python attempts/01_oline/scripts/analyze_drive_ml.py     # ~6 min

Writes to data/processed/drive/:
- combine_features.parquet : engineered features, all OL drills (one row per lineman)
- ml_cv.parquet            : repeated-CV R^2 / Spearman for mean, ridge, MLP x feature sets
- ml_controls.parquet      : positive control + power simulation for the same harness
- feature_screen.parquet   : univariate screen of every feature, + global permutation p
"""

import numpy as np
import polars as pl

from bdb27.oline import drive_ml as ml
from bdb27.oline import drive_models as dm
from bdb27.oline.combine_features import player_features


def main() -> None:
    player_features().write_parquet(dm.DRIVE / "combine_features.parquet")

    rows = []
    for o in dm.OUTCOMES:
        for fs in ("measurables", "tracked", "all"):
            X, y, _ = ml.dataset(o, fs)
            for kind in ("mean", "ridge", "mlp"):
                if kind == "mean" and fs != "all":
                    continue
                rows.append({"outcome": o, "features": fs, "model": kind, "n": len(y),
                             "p": X.shape[1], **ml.cv_scores(X, y, kind, repeats=5)})
    cv = pl.DataFrame(rows)
    cv.write_parquet(dm.DRIVE / "ml_cv.parquet")
    print(cv.pivot(on="model", index=["outcome", "features"], values="r2").sort("outcome"))

    # Positive control: tracked 40 features should predict the stopwatch 10-yd split.
    X, _, names = ml.dataset("fwd_10", "all")
    ten = X[:, names.index("meas__ten_yd_split")]
    keep, tracked = ~np.isnan(ten), [i for i, c in enumerate(names) if not c.startswith("meas__")]
    ctrl = [{"check": f"control_10yd_{k}", **ml.cv_scores(X[keep][:, tracked], ten[keep], k, 3)}
            for k in ("ridge", "mlp")]
    # Power: synthetic target with true r to one feature, all other features as distractors.
    rng = np.random.default_rng(1)
    f = X[:, names.index("wave__peak_speed")]
    f = np.nan_to_num((f - np.nanmean(f)) / np.nanstd(f))
    for r in (0.3, 0.5):
        for k in ("ridge", "mlp"):
            r2 = [ml.cv_scores(X, r * f + np.sqrt(1 - r * r) * rng.standard_normal(len(f)), k, 1,
                               seed=s)["r2"] for s in range(5)]
            ctrl.append({"check": f"power_r{r}_{k}", "r2": float(np.mean(r2))})
    ctrl = pl.DataFrame(ctrl, strict=False)
    ctrl.write_parquet(dm.DRIVE / "ml_controls.parquet")
    print(ctrl.select("check", "r2"))

    screens = []
    for o in dm.OUTCOMES:
        df, p = ml.feature_screen(o)
        screens.append(df.with_columns(global_p=pl.lit(p)))
        print(f"{o:20s} global p={p:.3f}  top: {df['feature'][0]} r={df['r'][0]:+.2f}")
    pl.concat(screens).write_parquet(dm.DRIVE / "feature_screen.parquet")


if __name__ == "__main__":
    main()
