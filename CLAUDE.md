# CLAUDE.md

NFL Big Data Bowl 2027 entry. The prompt: link 10 Hz Combine tracking data to future NFL
regular-season performance. See PLAN.md for rules, rubric, timeline and ideas.

## Commands
- `uv sync` · `./scripts/download_data.sh` · `uv run jupyter lab`
- `uv run pytest -q` · `uv run ruff check .`

## Layout
- `src/bdb27/data.py`: `load(name, lazy=False)` reads `data/raw/<name>.csv`, caching to
  `data/processed/<name>.parquet`; `game_tracking()` concatenates the three seasons lazily.
  Use Polars lazy frames for game tracking (multi-GB).
- `attempts/01_oline/` + `src/bdb27/oline/`: **parked** attempt 1 (offensive line, all null).
  Scripts, tests, figures, drafted writeup and NOTES.md live there; run its scripts from the repo
  root (`uv run python attempts/01_oline/scripts/<name>.py`). Reusable pieces: OL side detection
  (`oline.alignment`), shared drill/game metric pattern (`oline.pulls.rep_metrics`,
  `oline.pulls.onset_index`), Combine drill frames (`oline.combine_features.drill_frames`),
  generic game snap frames in a field frame (`oline.pulls.run_snap_frames`).
- Attempt 2: in planning (PLAN.md).
- Missing metrics are null, not NaN (`fill_nan(None)`), so flags derived from them stay null.
- `notebooks/`: numbered exploration notebooks.

## Constraints
- Never commit data (CC BY-NC 4.0). The final notebook must run on Kaggle, so keep the
  analysis reproducible from the raw CSVs.
- Writeup: ≤ 2,000 words, ≤ 9 figures/tables. Must use the tracking data.
- Data quirks: on BALL rows in `combine_tracking`, `nfl_id` is the athlete doing the drill;
  `lined_up_position = NA` in `player_play` means a play killed by a pre-snap penalty;
  13 of 510 players never played.
