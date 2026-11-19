"""Figures for the O-line writeup (writeup/oline_null.md) -> figures/*.png.

    uv run python attempts/01_oline/scripts/build_pulls.py && uv run python attempts/01_oline/scripts/build_drive.py
    uv run python attempts/01_oline/scripts/analyze_drive.py && uv run python attempts/01_oline/scripts/analyze_drive_ml.py
    uv run python attempts/01_oline/scripts/analyze_passpro.py
    uv run python attempts/01_oline/scripts/make_figures.py          # ~1 min

Also writes figures/numbers.json: every number quoted in the writeup that isn't already in a
results parquet, so the text can be checked against the code.
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from bdb27.data import PROCESSED, ROOT
from bdb27.oline import alignment, passpro, pulls
from bdb27.oline.combine_features import drill_frames

FIG = ROOT / "attempts" / "01_oline" / "figures"
DRIVE, PASS = PROCESSED / "drive", PROCESSED / "passpro"

# Reference palette (light mode) and chart chrome.
SURFACE, INK, INK2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
BLUE_LIGHT = "#cde2fb"
POS_COLOR = {"T": BLUE, "G": ORANGE, "C": AQUA}
POS_MARK = {"T": "o", "G": "s", "C": "^"}
POS_NAME = {"T": "Tackles", "G": "Guards", "C": "Centers"}

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.family": "sans-serif", "font.size": 10, "text.color": INK,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.linewidth": 0.8,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2,
    "ytick.labelcolor": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold",
    "axes.titlesize": 11, "axes.titlelocation": "left", "legend.frameon": False,
})
NUM: dict[str, float] = {}


def save(fig, name: str) -> None:
    fig.savefig(FIG / name, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    from scipy.stats import spearmanr
    ok = ~(np.isnan(a) | np.isnan(b))
    return float(spearmanr(a[ok], b[ok]).statistic)


# ---------------------------------------------------------------- Fig 1: same definition


def fig_same_definition() -> None:
    """Combine drop-drill set phase vs NFL pass sets, in the same set-line frame."""
    def set_frame(t, x, y, s):
        i0 = pulls.onset_index(s, passpro.ONSET_SPEED, passpro.ONSET_FRAMES)
        if i0 is None:
            return None
        j = max(i0 - 1, 0)
        t, x, y, s = t[j:] - t[i0], x[j:] - x[j], y[j:] - y[j], s[j:]
        d = np.hypot(x, y)
        far = np.flatnonzero(d >= 1.0)
        if not far.size:
            return None
        ex = np.array([x[far[0]], y[far[0]]]) / d[far[0]]
        prog = x * ex[0] + y * ex[1]
        keep = t <= passpro.SET_WINDOW + 1e-9
        return t[keep], prog[keep], s[keep]

    drill = drill_frames().filter(pl.col("drill") == "drop")
    dcurves = []
    for _, r in drill.group_by("rep_id"):
        out = set_frame(*(r[c].to_numpy() for c in ("t", "x", "y", "s")))
        if out:
            dcurves.append(out)
    plays = passpro.pass_block_plays().sample(1500, seed=0)
    gf = pulls.run_snap_frames(plays).filter(pl.col("t_snap") >= 0)
    gcurves = []
    for _, r in gf.group_by("game_id", "play_id", "nfl_id"):
        out = set_frame(*(r[c].to_numpy() for c in ("t_snap", "fx", "fy", "s")))
        if out:
            gcurves.append(out)

    grid_t = np.round(np.arange(0, passpro.SET_WINDOW + 1e-9, 0.1), 1)

    def band(curves, k):
        m = np.full((len(curves), len(grid_t)), np.nan)
        for i, c in enumerate(curves):
            ok = grid_t <= c[0][-1] + 1e-9
            m[i, ok] = np.interp(grid_t[ok], c[0], c[k])
        return np.nanpercentile(m, [25, 50, 75], axis=0)

    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, k, lab in ((axs[0], 1, "Progress along the set line (yd)"),
                       (axs[1], 2, "Speed (yd/s)")):
        for curves, color, name in ((dcurves, ORANGE, "Combine drop drill"),
                                    (gcurves, BLUE, "NFL pass sets")):
            lo, med, hi = band(curves, k)
            ax.fill_between(grid_t, lo, hi, color=color, alpha=0.15, lw=0)
            ax.plot(grid_t, med, color=color, lw=2, label=name)
        ax.set_xlabel("Seconds from movement onset")
        ax.set_ylabel(lab)
    axs[0].axhline(1.0, color=AXIS, lw=0.8)
    axs[0].text(0.02, 1.04, "1 yd", color=INK2, fontsize=9)
    axs[0].legend(loc="upper left")
    axs[0].set_title("Same movement, same yardstick")
    axs[1].set_title("Median and middle 50% of reps")
    save(fig, "fig1_same_definition.png")


# ---------------------------------------------------------------- Fig 2: side detection


def fig_side_detection() -> None:
    snaps = alignment.snap_positions(pulls.combine_ol_ids())
    k = ["game_id", "play_id", "team_abbr"]
    pairs = (snaps.join(snaps, on=k, suffix="_b").filter(pl.col("nfl_id") < pl.col("nfl_id_b"))
             .with_columns(gap=(pl.col("yl") - pl.col("yl_b")).abs()))
    gap = pairs["gap"].to_numpy()
    solved = alignment.solve_plays(snaps)
    NUM["side_pairs"] = len(gap)
    NUM["side_solved_share"] = float(solved["solved"].mean())
    NUM["side_rmse_median"] = float(solved["rmse"].median())

    fig, ax = plt.subplots(figsize=(10, 3.2))
    cnt, _, _ = ax.hist(np.clip(gap, 0, 8), bins=np.arange(0, 8.01, 0.1), color=BLUE, rwidth=0.85)
    ax.set_ylim(0, cnt.max() * 1.3)
    for n_slots in (1, 2, 3, 4):
        xv = alignment.SPACING * n_slots
        ax.axvline(xv, color=INK2, lw=0.8)
        ax.text(xv + 0.06, cnt.max() * 1.28, f"{n_slots} slot{'s' * (n_slots > 1)}"
                f"\n{xv:.2f} yd", color=INK2, fontsize=9, va="top")
    ax.set_xlabel("Lateral distance between two tracked rookie linemen at the snap (yd)")
    ax.set_ylabel("Pairs of linemen")
    ax.set_title("Linemen line up on a 1.55-yd grid, so their spots can be solved")
    save(fig, "fig2_side_detection.png")


# ---------------------------------------------------------------- Fig 3: reliability


def split_half(df: pl.DataFrame, metrics: list[str], min_n: int, seed: int = 0) -> dict:
    per = df.group_by("nfl_id").len().filter(pl.col("len") >= min_n).select("nfl_id")
    d = df.join(per, on="nfl_id")
    d = d.with_columns(half=pl.Series(np.random.default_rng(seed).integers(0, 2, d.height)))
    h = d.group_by("nfl_id", "half").agg([pl.col(m).cast(pl.Float64).mean() for m in metrics])
    h = h.pivot(on="half", index="nfl_id", values=metrics)
    out = {}
    for m in metrics:
        a = h.select(f"{m}_0", f"{m}_1").drop_nulls().to_numpy()
        r = np.corrcoef(a.T)[0, 1]
        out[m] = 2 * r / (1 + r)  # Spearman-Brown: reliability of the full-sample mean
    return out


def rep_to_rep(reps: pl.DataFrame, metrics: list[str]) -> dict:
    two = (reps.sort("rep_id").group_by("nfl_id").agg([pl.col(m).head(2) for m in metrics])
           .filter(pl.col(metrics[0]).list.len() == 2))
    out = {}
    for m in metrics:
        a = np.array(two[m].to_list(), dtype=float)
        a = a[~np.isnan(a).any(1)]
        out[m] = float(np.corrcoef(a.T)[0, 1])
    return out


def fig_reliability() -> None:
    dsn = pl.read_parquet(DRIVE / "drive_snaps.parquet")
    gs = pl.read_parquet(PASS / "game_snaps.parquet").with_columns(
        pressure=pl.col("pressure_allowed").cast(pl.Float64))
    dr = split_half(dsn, ["getoff_s", "first_step_speed", "fwd_10", "drive_after_contact"], 50)
    pr = split_half(gs, ["time_to_1yd", "set_peak_speed", "getoff_s",
                         "peak_pressure_probability_allowed", "pressure"], 100)
    forty = rep_to_rep(pl.read_parquet(DRIVE / "forty_reps.parquet"),
                       ["peak_accel_05", "speed_05"])
    drop = rep_to_rep(pl.read_parquet(PASS / "combine_reps.parquet")
                      .filter(pl.col("drill") == "drop"), ["time_to_1yd", "set_peak_speed"])
    rows = [
        ("NFL games", "Pass set: time to 1 yd", pr["time_to_1yd"]),
        ("NFL games", "Pass set: peak speed", pr["set_peak_speed"]),
        ("NFL games", "Pass set: get-off", pr["getoff_s"]),
        ("NFL games", "Drive block: first-step speed", dr["first_step_speed"]),
        ("NFL games", "Drive block: get-off", dr["getoff_s"]),
        ("NFL games", "Drive block: yd at 1.0 s", dr["fwd_10"]),
        ("NFL games", "Drive block: yd after contact", dr["drive_after_contact"]),
        ("Outcome", "Peak pressure probability allowed", pr["peak_pressure_probability_allowed"]),
        ("Outcome", "Pressure allowed rate", pr["pressure"]),
        ("Combine", "40 start: peak accel (rep 1 vs 2)", forty["peak_accel_05"]),
        ("Combine", "40 start: speed at 0.5 s (rep 1 vs 2)", forty["speed_05"]),
        ("Combine", "Drop drill: time to 1 yd (rep 1 vs 2)", drop["time_to_1yd"]),
        ("Combine", "Drop drill: peak speed (rep 1 vs 2)", drop["set_peak_speed"]),
    ]
    NUM.update({f"rel::{lab}": float(v) for _, lab, v in rows})
    color = {"NFL games": BLUE, "Outcome": INK2, "Combine": ORANGE}
    fig, ax = plt.subplots(figsize=(10, 4.6))
    ys = np.arange(len(rows))[::-1]
    for y, (grp, lab, v) in zip(ys, rows):
        ax.plot([0, v], [y, y], color=GRID, lw=2, zorder=1)
        ax.scatter([v], [y], s=60, color=color[grp], zorder=3, edgecolor=SURFACE, linewidth=2)
        ax.text(v + 0.02 if v >= 0 else 0.02, y, f"{v:.2f}", va="center", fontsize=9, color=INK)
    ax.set_yticks(ys, [lab for _, lab, _ in rows])
    ax.set_xlim(-0.2, 1.08)
    ax.axvline(0, color=AXIS, lw=0.8)
    ax.set_xlabel("Reliability (game: split-half, Spearman-Brown; Combine: rep-to-rep r)")
    ax.grid(axis="y", visible=False)
    for grp, c in color.items():
        ax.scatter([], [], s=60, color=c, label=grp)
    ax.legend(loc="lower right")
    ax.set_title("Game movement is a stable signature; Combine reps barely agree with themselves")
    save(fig, "fig3_reliability.png")


# ---------------------------------------------------------------- Fig 4: confound trap


def fig_confound() -> None:
    p = pl.read_parquet(DRIVE / "players.parquet").filter(pl.col("drive_snaps") >= 20)
    p = p.select("nfl_id", "nfl_position", "arm_length", "first_step_speed").drop_nulls()
    w = p.with_columns([(pl.col(c) - pl.col(c).mean().over("nfl_position")).alias(f"{c}_w")
                        for c in ("arm_length", "first_step_speed")])
    r_all = spearman(p["arm_length"].to_numpy(), p["first_step_speed"].to_numpy())
    r_w = spearman(w["arm_length_w"].to_numpy(), w["first_step_speed_w"].to_numpy())
    NUM["confound_r_all"], NUM["confound_r_within"], NUM["confound_n"] = r_all, r_w, p.height

    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, xc, yc, title in (
            (axs[0], "arm_length", "first_step_speed", f"Pooled: looks like a size effect (r = {r_all:.2f})"),
            (axs[1], "arm_length_w", "first_step_speed_w", f"Within position: gone (r = {r_w:.2f})")):
        for pos in ("T", "G", "C"):
            d = w.filter(pl.col("nfl_position") == pos)
            ax.scatter(d[xc], d[yc], s=46, color=POS_COLOR[pos], marker=POS_MARK[pos],
                       edgecolor=SURFACE, linewidth=1.5, label=POS_NAME[pos])
        ax.set_title(title)
    axs[0].set_xlabel("Arm length (in)")
    axs[0].set_ylabel("Game drive-block first-step speed (yd/s)")
    axs[1].set_xlabel("Arm length vs. position average (in)")
    axs[1].set_ylabel("First-step speed vs. position average")
    axs[0].legend(loc="lower right", fontsize=9)
    axs[1].legend(loc="upper left", fontsize=9)
    save(fig, "fig4_confound.png")


# ---------------------------------------------------------------- Fig 5: the null wall


def fig_null_wall() -> None:
    drive = pl.read_parquet(DRIVE / "player_correlations.parquet").select("r", "n").with_columns(
        family=pl.lit("Drive blocks\n13 Combine traits x 5 outcomes"))
    screen = pl.read_parquet(DRIVE / "feature_screen.parquet").select("r", "n").with_columns(
        family=pl.lit("Drive blocks\n149 engineered drill features x 5"))
    links = pl.read_parquet(PASS / "links.parquet")
    pp = links.select("r", "n").with_columns(
        family=pl.lit("Pass protection\ndrill -> game -> pressure (27)"))
    allr = pl.concat([drive, screen, pp]).drop_nulls()
    fams = allr["family"].unique(maintain_order=True).to_list()
    NUM["null_tests"] = allr.height
    NUM["null_outside_band"] = int((allr["r"].abs() > 1.96 / np.sqrt(allr["n"] - 3)).sum())
    NUM["null_expected_outside"] = 0.05 * allr.height

    fig, ax = plt.subplots(figsize=(10, 3.6))
    rng = np.random.default_rng(0)
    for i, fam in enumerate(fams):
        d = allr.filter(pl.col("family") == fam)
        band = 1.96 / np.sqrt(d["n"].median() - 3)
        ax.fill_between([-band, band], i - 0.38, i + 0.38, color=BLUE_LIGHT, lw=0, zorder=1)
        y = i + rng.uniform(-0.3, 0.3, d.height)
        out = (d["r"].abs() > 1.96 / np.sqrt(d["n"] - 3)).to_numpy()
        ax.scatter(d["r"].to_numpy()[~out], y[~out], s=14, color=BLUE, alpha=0.6, lw=0, zorder=2)
        ax.scatter(d["r"].to_numpy()[out], y[out], s=22, color=ORANGE, lw=0, zorder=3)
        ax.text(0.62, i, f"{out.sum()} of {d.height} outside\n(~{0.05 * d.height:.0f} expected)",
                va="center", fontsize=9, color=INK2)
    ax.set_yticks(range(len(fams)), fams)
    ax.set_xlim(-0.6, 0.85)
    ax.axvline(0, color=AXIS, lw=0.8)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Within-position Spearman r (each dot is one test)")
    ax.set_title("Every family of tests looks like noise: shaded = 95% range if there were no effect")
    save(fig, "fig5_null_wall.png")


# ---------------------------------------------------------------- Fig 6: power table


def power_table() -> None:
    ctrl = pl.read_parquet(DRIVE / "ml_controls.parquet")
    cv = pl.read_parquet(DRIVE / "ml_cv.parquet").filter(pl.col("features") == "all")
    best = cv.group_by("model").agg(pl.col("r2").max().alias("best_r2"))
    NUM.update({f"ctrl::{r['check']}": r["r2"] for r in ctrl.iter_rows(named=True)})
    NUM.update({f"cv_best::{r['model']}": r["best_r2"] for r in best.iter_rows(named=True)})


def main() -> None:
    FIG.mkdir(exist_ok=True)
    fig_same_definition()
    fig_side_detection()
    fig_reliability()
    fig_confound()
    fig_null_wall()
    power_table()
    (FIG / "numbers.json").write_text(json.dumps(NUM, indent=2))
    print(json.dumps(NUM, indent=2))


if __name__ == "__main__":
    main()
