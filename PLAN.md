# BDB 2027 Plan

## The competition (as of 2026-11-17)

- **Prompt:** build an analytical framework linking **10 Hz NFL Combine tracking data** to
  **future regular-season NFL performance**. Narrow focus is explicitly fine: one movement
  trait, one position group, or one drill.
- **Positions in the data:** WR, TE, DB, OL, DL. 510 rookies from the 2023–2025 Combines;
  6,310 tracked drill attempts; 1,002 games of in-game tracking (2023–2025).
- **Files (9 CSVs, ~2.3 GB, CC BY-NC 4.0):** `players`, `combine_results`, `combine_tracking`,
  `player_career_successes`, `player_play`, `games`, `game_tracking_{2023,2024,2025}`.
- **Hard rule:** a writeup that doesn't use the player tracking data is not scored.
- **Deadline:** **Wed 2027-01-06, 23:59 UTC** (3:59 PM Pacific). One submission per team; a draft
  is not judged; you must click Submit.
- **Deliverable:** one Kaggle Writeup (≤ 2,000 words, ≤ 9 figures/tables; appendix, captions and
  labels don't count) plus an attached **public** Kaggle Notebook. Optional video (no NFL/Combine
  film).
- **Scoring:** two pass/fail gates (explicit Combine→NFL linkage, null result OK; complete
  writeup with visuals + notebook), then Football 30% · Data Science 30% · Writeup 20% ·
  Data Viz 20%.
- **Prizes:** $100k pool. Open and student tracks each have 3 × $10k finalists and 3 × $5k
  runners-up; finalists present at the 2027 Combine in Indianapolis (in person) for a $10k
  Grand Prize.

### Open question: which track?
The NFL press release describes an "Undergraduate/Graduate Track" but the Kaggle page reportedly
calls it a University track limited to undergraduates, with grad students in Open. **Confirm on
the Kaggle Rules tab before submitting** (and never select the Grand Prize track).

## Timeline (~7 weeks)

| Week | Dates | Goal |
|---|---|---|
| 1 | Nov 17–23 | Data download, schema notes, EDA of every file, reproduce basic Combine times from tracking |
| 2 | Nov 24–30 | Feature library: per-drill movement metrics from combine tracking; in-game metrics per player from game tracking. Shortlist 2 ideas (Thanksgiving week, budget light) |
| 3 | Dec 1–7 | **Pick one idea.** First end-to-end result: Combine metric → in-game outcome, with baseline vs. stopwatch times |
| 4 | Dec 8–14 | Modeling rigor: hierarchical / position-adjusted models, uncertainty, out-of-sample check by draft class |
| 5 | Dec 15–21 | Figures (≤ 9), writeup draft 1, public notebook cleaned |
| 6 | Dec 22–28 | Holiday buffer; outside reader feedback |
| 7 | Dec 29–Jan 5 | Final edits, word count, links work logged-out, **submit by Jan 5** (a day early) |

## What wins (from past BDB finalists)

- A **new, named metric** that a coach or scout would actually use, grounded in what the
  tracking data can see that a stopwatch can't.
- Football first: the "so what" for evaluators and player development (the prompt calls out
  spotting hidden talent and position-specific development protocols).
- Honest validation: show the new metric adds signal **beyond** the official Combine times
  (40, shuttle, 3-cone), and how stable it is.
- Clean, few, annotated visuals; a short writeup that reads like a scouting report.

## Attempt 1: offensive line (parked 2026-11-18)
Combine drills/traits vs. game drive blocks and pass sets: null on every test (see
`attempts/01_oline/NOTES.md` and the drafted writeup there). Lessons that carry over:
- Always compare within position; pooling invents size effects.
- At n ~ 80-120 players, pre-specify a few metrics; ML over ~150 features has no power.
- Check drill rep-to-rep reliability first: two mirror-image reps are not repeats.
- Game tracking has only the Combine rookies (no ball, no opponents), so pick outcomes that are
  labeled in `player_play` or visible from one player's own path.
- Team/scheme explains a big share of game movement; consider team effects.

## Attempt 2: TBD (brainstorming 2026-11-18)
