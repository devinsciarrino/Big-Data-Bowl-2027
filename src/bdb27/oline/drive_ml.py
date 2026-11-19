"""Can a flexible model (MLP) find Combine -> game drive-block signal the linear models missed?

Setup (n is small, so the evaluation is the point):
- Target: each lineman's position- and context-adjusted game outcome (random intercepts from
  ``drive_models.player_outcomes_shrunk``), linemen with >= MIN_SNAPS drive snaps.
- Features: ``combine_features.player_features()`` (all OL drills + measurables), centered
  within T/G/C so position size differences can't leak in, plus per-drill missing indicators.
- Models: mean (baseline), ridge, MLP. Hyperparameters are tuned in an inner CV inside each
  outer training fold, so the outer score is honest.
- Score: repeated 5-fold CV over linemen; out-of-fold R^2 and Spearman r per repeat.
- Significance: permutation test (shuffle the target, rerun the whole procedure).
"""

from __future__ import annotations

import warnings

import numpy as np
import polars as pl
from scipy.stats import spearmanr
from sklearn.dummy import DummyRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from bdb27.oline import drive_models as dm
from bdb27.oline.combine_features import player_features

MIN_COVERAGE = 0.6  # drop features observed for < 60% of the modeled linemen


def dataset(outcome: str, feature_set: str = "all") -> tuple[np.ndarray, np.ndarray, list[str]]:
    """X (position-centered features + missing indicators), y, feature names."""
    po = dm.player_outcomes_shrunk()
    pos = pl.read_parquet(dm.DRIVE / "players.parquet").select("nfl_id", "nfl_position")
    feats = player_features()
    j = po.select("nfl_id", outcome).drop_nulls().join(pos, on="nfl_id").join(feats, on="nfl_id")
    cols = [c for c in feats.columns if c != "nfl_id"]
    if feature_set == "measurables":
        cols = [c for c in cols if c.startswith("meas__")]
    elif feature_set == "tracked":
        cols = [c for c in cols if not c.startswith("meas__")]
    cols = [c for c in cols if j[c].is_not_null().mean() >= MIN_COVERAGE]
    j = j.with_columns([(pl.col(c) - pl.col(c).mean().over("nfl_position")).alias(c) for c in cols])
    drills = sorted({c.split("__")[0] for c in cols if not c.startswith("meas__")})
    miss = [pl.col(next(c for c in cols if c.startswith(d + "__"))).is_null().cast(pl.Float64)
            .alias(f"{d}__missing") for d in drills]
    j = j.with_columns(miss)
    names = cols + [f"{d}__missing" for d in drills]
    return j.select(names).to_numpy().astype(float), j[outcome].to_numpy(), names


def make_model(kind: str, seed: int = 0):
    prep = [("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]
    if kind == "mean":
        return DummyRegressor()
    if kind == "ridge":
        return Pipeline(prep + [("m", RidgeCV(alphas=np.logspace(-1, 4, 30)))])
    if kind == "mlp":
        mlp = MLPRegressor(hidden_layer_sizes=(16,), solver="lbfgs", max_iter=3000,
                           random_state=seed)
        pipe = Pipeline(prep + [("m", mlp)])
        grid = {"m__alpha": [1.0, 10.0, 100.0], "m__hidden_layer_sizes": [(8,), (32,)]}
        return GridSearchCV(pipe, grid, cv=KFold(3, shuffle=True, random_state=seed),
                            scoring="r2")
    raise ValueError(kind)


def cv_scores(X: np.ndarray, y: np.ndarray, kind: str, repeats: int = 5, seed: int = 0
              ) -> dict[str, float]:
    """Repeated 5-fold CV. Returns mean/sd of out-of-fold R^2 and Spearman across repeats."""
    r2s, rhos = [], []
    for rep in range(repeats):
        oof = np.empty_like(y)
        for tr, te in KFold(5, shuffle=True, random_state=seed + rep).split(X):
            m = make_model(kind, seed=seed + rep)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                warnings.simplefilter("ignore", UserWarning)
                m.fit(X[tr], y[tr])
            oof[te] = m.predict(X[te])
        r2s.append(1 - ((y - oof) ** 2).sum() / ((y - y.mean()) ** 2).sum())
        rhos.append(spearmanr(y, oof).statistic if kind != "mean" else 0.0)
    return {"r2": float(np.mean(r2s)), "r2_sd": float(np.std(r2s)),
            "rho": float(np.mean(rhos)), "rho_sd": float(np.std(rhos))}


def permutation_p(X: np.ndarray, y: np.ndarray, kind: str, observed_r2: float,
                  n_perm: int = 50, repeats: int = 1, seed: int = 0) -> float:
    """Share of target-shuffled runs whose CV R^2 >= the observed one (with +1 smoothing)."""
    rng = np.random.default_rng(seed)
    null = [cv_scores(X, rng.permutation(y), kind, repeats, seed=seed + i)["r2"]
            for i in range(n_perm)]
    return (1 + sum(r >= observed_r2 for r in null)) / (1 + n_perm)


def feature_screen(outcome: str, n_perm: int = 300, seed: int = 0
                   ) -> tuple[pl.DataFrame, float]:
    """Univariate within-position Spearman r of every feature with the outcome, plus a global
    permutation p-value for "more correlation than chance" (statistic: sum of r^2).

    At n ~ 79 this is far more powerful than fitting one model on ~150 features, and it
    answers "is there any signal?" without multiple-testing every feature separately.
    """
    X, y, names = dataset(outcome, "all")
    keep = [i for i, c in enumerate(names) if not c.endswith("__missing")
            and np.nanstd(X[:, i]) > 0]
    X, names = X[:, keep], [names[i] for i in keep]
    masks = [~np.isnan(X[:, j]) for j in range(X.shape[1])]
    xr = [spearmanr_rank(X[m, j]) for j, m in enumerate(masks)]

    def corr_all(yv: np.ndarray) -> np.ndarray:
        return np.array([np.corrcoef(xr[j], spearmanr_rank(yv[m]))[0, 1]
                         for j, m in enumerate(masks)])

    obs = corr_all(y)
    rng = np.random.default_rng(seed)
    stat = float(np.sum(obs**2))
    null = [np.sum(corr_all(rng.permutation(y)) ** 2) for _ in range(n_perm)]
    p = (1 + sum(v >= stat for v in null)) / (1 + n_perm)
    df = pl.DataFrame({"outcome": outcome, "feature": names, "r": obs,
                       "n": [int(m.sum()) for m in masks]})
    return df.sort(pl.col("r").abs(), descending=True), float(p)


def spearmanr_rank(v: np.ndarray) -> np.ndarray:
    """Average ranks (ties share a rank), for Spearman via Pearson on ranks."""
    from scipy.stats import rankdata
    return rankdata(v)
