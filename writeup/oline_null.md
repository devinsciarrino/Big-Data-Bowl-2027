# The Combine Can't See the Get-Off: An Honest Null for Offensive Linemen

*NFL Big Data Bowl 2027 · offensive line (LT, LG, C, RG, RT) · 2023–2025 draft classes*

## The question

Offensive linemen are drafted largely on what they do in shorts in Indianapolis: the 40,
the 10-yard split, the shuttle, and a handful of on-field drills that mimic pass sets and
pulls. The 10 Hz Combine tracking data lets us look inside those drills for the first time.
If any position group should show a link from Combine movement to NFL movement, it's the one
whose drills most literally rehearse the job.

We asked three increasingly direct versions of the question:

1. **Run blocking.** Do Combine burst traits (the first half-second of the tracked 40, size,
   jumps) predict how fast and how far a lineman fires off on NFL drive blocks?
2. **Everything at once.** Do *any* of 149 engineered movement features from all 11 tracked OL
   drills predict game drive-block outcomes, linearly or through a neural net?
3. **Pass protection, like for like.** Does the Combine drop drill predict the same pass set
   measured the same way in games, and does either predict pressure allowed?

The answer to all three is no. This writeup shows why we believe the null, why it is not a
modeling failure, and what it tells evaluators: **NFL linemen have stable, measurable movement
signatures in games, and nothing the Combine tracks predicts them.**

## Measuring drill and game reps with one ruler

A fair test needs the drill and the game measured identically. Every metric here is computed by
one function applied to both sources, in a frame anchored to the player's own path:
time starts at **movement onset** (speed > 0.5 yd/s for two frames), and distance is progress
along the line the player first commits to. In games the frame starts at the snap, +x upfield
and +y toward the offense's left.

![Figure 1](../figures/fig1_same_definition.png)
**Figure 1.** The pass set in the Combine drop drill (orange, 239 reps) and in NFL pass sets
(blue, 1,500 sampled snaps), measured identically. Through the first 0.6 s they are the same
movement: a lineman reaches 1 yd of depth in 0.68 s in the drill and 0.64 s in games. The drill
curve slows after 0.7 s because the drill plants and breaks; metrics stop before that.

**Which side is he on?** Game tracking covers only the 510 Combine rookies (no ball, no
defenders), and play data labels linemen only T, G or C. Because linemen line up on a regular
grid, we recovered LT/LG/C/RG/RT by fitting slot assignments to every play with two or more
tracked rookie linemen (Figure 2). The fit places 99.5% of plays with a median error of
0.085 yd, and a player's side is the same across a game 97% of the time.

![Figure 2](../figures/fig2_side_detection.png)
**Figure 2.** Lateral gaps between 32,440 pairs of tracked rookie linemen at the snap. Peaks sit
at multiples of 1.55 yd, one per slot, so each lineman's spot can be solved.

**Data used.** 120 Combine offensive linemen (50 T, 51 G, 20 C). 9,431 drive-block snaps (first
step within 60° of upfield, ≤ 1.5 yd of lateral movement through 1.5 s) from 118 of them, and
59,976 pass-block snaps from all 120. Models use linemen with ≥ 20 drive snaps (79) or ≥ 100
pass snaps (89).

## Test 1: Combine burst → NFL drive blocks

For each of 5 game outcomes (get-off, first-step speed, upfield yards at 1.0 s and 2.5 s, drive
after contact) and 13 Combine traits (six tracked 40-start metrics, 10-yard split, 40, weight,
arm length, broad, vertical, bench), we fit a snap-level mixed model with a random intercept per
lineman and controls for position (T/G/C), down, short yardage and formation.

**Result: null.** Across 65 fits the smallest false-discovery-adjusted q-value is 0.90. 51% of
effects point the favorable way, a coin flip. Adding the 10-yard split or draft slot as a
control changes nothing. The tracked 40 start adds no information over the stopwatch.

**The trap we nearly fell into.** With only a tackle-vs-interior control, size looked strongly
predictive: arm length correlates 0.50 with drive-block first-step speed. Figure 3 shows that
this is position, not ability. Tackles are longest *and* fastest off the ball, and centers,
who must snap first, are shortest and slowest. Within position the correlation falls to 0.18
and its interval includes zero. Any O-line analysis that pools positions will find this "effect."

![Figure 3](../figures/fig4_confound.png)
**Figure 3.** Pooled across positions, longer-armed linemen look quicker off the ball (left).
Centered within T, G and C, the relationship disappears (right). 79 linemen.

## Test 2: 149 engineered features, ridge and an MLP

Maybe the signal is real but non-linear, or hidden in drills we hadn't looked at. We engineered a
generic kinematic profile for every rep of all 11 tracked OL drills (burst, peak speed, peak
acceleration and deceleration, redirect counts and the speed kept through them, smoothness, the
40's full speed curve) plus measurables: 187 features per lineman, centered within position.

Ridge and a small MLP were tuned inside each fold of repeated 5-fold cross-validation. **No model
beat predicting the mean** on any outcome (out-of-fold R² from −0.01 to −0.09).

That result alone proves little, and we say so. We planted a synthetic feature correlated
r = 0.5 with the outcome, and the same pipeline could not recover it (CV R² −0.03 to −0.08). At 79
linemen and ~150 features, a flexible model has essentially no power. So we turned to a test that
does: the within-position Spearman correlation of every feature with every outcome, judged
against a permutation null on the sum of squared correlations. All five outcomes are null
(global p = 0.30–0.90). The strongest single correlations (|r| 0.28–0.36) are what the maximum of
149 noise correlations looks like.

## Test 3: pass protection, drill for game

Pass protection is where the Combine should do best: the drop drill *is* a pass set, the mirror
and wave drills *are* lateral slides, and the play data grades every pass-block snap with a
peak pressure probability. We pre-specified a small metric set before looking at outcomes
(time to 1 yd, peak set speed, distance at 1.0 s, get-off) and tested three links, all within
position with bootstrap 95% intervals:

| Link | Question | Tests | Range of r | Intervals excluding 0 |
|---|---|---|---|---|
| A | Game set → pressure allowed* | 4 | −0.12 to 0.02 | 0 |
| B | Drill set → the same game set metric | 6 | −0.01 to 0.07 | 0 |
| C | Drill or measurable → pressure allowed | 17 | −0.13 to 0.30 | 2 |

**Table 1.** Pass protection, 89 linemen. Pressure allowed is each lineman's context-adjusted
peak pressure probability: the random intercept of a snap-level model controlling for position,
dropback time, down, distance and rushers faced. *For link A, movement and pressure come from
disjoint random halves of each lineman's snaps, so one bad rep can't drive both sides.

The two interval-excluding results in link C both come from one drill version and point the
*wrong* way (a faster drill set goes with *more* pressure). About one is expected by chance, and
with links A and B null there is no path for a real effect to travel. Arm length, weight, the
10-yard split, the shuttle and the 3-cone are all near zero.

Figure 4 puts every test from all three studies together: 832 correlations, 33 outside the
range chance alone would produce, against 42 expected.

![Figure 4](../figures/fig5_null_wall.png)
**Figure 4.** Every Combine→game test in this study. Shaded bands are the 95% range of a
correlation under no effect at each family's sample size; orange dots fall outside it. Each
family has about as many outside the band as chance predicts.

## Why the null is real, and where it comes from

A null is only informative if the test could have found something. Four checks say this one
could, and point to where the link breaks.

**1. The game side is not the problem.** Game movement is one of the most stable things we
measured (Figure 5). A lineman's get-off, set speed and first-step speed in one random half of
his snaps predict the other half almost perfectly (reliability 0.84–0.97). The outcome is stable
too: adjusted peak pressure probability has a reliability of 0.85. With 79–89 linemen we had 80%
power to detect a within-position correlation of about 0.3, a modest effect by scouting
standards.

![Figure 5](../figures/fig3_reliability.png)
**Figure 5.** How repeatable each measurement is. Game metrics (blue) are split-half
reliabilities of a lineman's average; Combine metrics (orange) compare his two drill reps.

**2. The Combine side is.** The two tracked 40 starts of the same lineman agree only moderately
(r = 0.41–0.58). The two drop-drill reps don't agree at all (r ≈ −0.1). That is not tracking
noise: the drill is run once breaking right and once breaking left, so the two reps are mirror
images, not repeats, and without body orientation in the Combine tracking we can't tell which
version matches a lineman's game side. A measurement that can't predict itself can't predict
anything else. The observable correlation is capped near the square root of the two
reliabilities multiplied together, which for the drop drill is about zero.

**3. Part of a game "trait" is the team.** Team explains 27–50% of the position-adjusted
variation in game set metrics, against about 26% expected by chance at roughly four rookie
linemen per team. Get-off (50%) and set speed (38%) are well above chance: protection scheme,
snap count and quarterback drop depth shape how a lineman sets, independent of his athleticism.

**4. The defender is missing.** Game tracking covers only the Combine rookies. Without the
pass rusher or the defender being blocked, we can measure how a lineman *moves* but not whether
he *won*. Pressure allowed is the only win/loss signal we have, and a lineman's own movement
explains almost none of it (link A). For run blocking we have no per-lineman outcome at all.

## What this means for evaluators

- **The Combine misses an NFL-stable trait.** Get-off and first-step quickness in games are as
  consistent as any measurement in football, yet none of 187 Combine features predicts them.
  Teams wanting that trait should measure it from college game film or tracking, not drills.
- **Change the drop drill or the way it's tracked.** Two mirror-image reps per player with no
  body orientation give zero repeatable information. Three reps per direction, plus hip and
  shoulder orientation, would make it measurable.
- **Always compare within position.** Pooling tackles, guards and centers manufactures a size
  effect that isn't there.
- **This is a lower bound on what tracking can do.** With defender tracking or a second class of
  rookies, the same framework (one shared metric definition, side detection, split-half outcomes)
  can be rerun unchanged.

## Appendix: methods and reproducibility

- **Code.** `bdb27` package (Polars), all results reproducible from the raw competition CSVs:
  `build_pulls.py`, `build_drive.py`, `analyze_drive.py`, `analyze_drive_ml.py`,
  `analyze_passpro.py`, `make_figures.py`. Synthetic-path unit tests cover every metric.
- **Drive snap rule.** First step (≥ 0.3 yd of travel) within 60° of upfield, |lateral| ≤ 1.5 yd
  through 1.5 s. Contact = the end of the speed peak before a ≥ 25% drop within 0.3 s; found on
  41% of drive snaps, so post-contact outcomes cover a subset.
- **Side detection.** Slot spacing 1.55 yd; per play, assignments minimizing RMSE (max 0.6 yd);
  each lineman's side is the majority vote per game, falling back to season then career.
- **Pass-set metrics.** Set line = origin to the first point 1 yd away; window 1.2 s after onset.
  Game lateral redirects (sign flips of lateral velocity) occur on only 3% of snaps and are
  unreliable (split-half ≤ 0.39), so they were dropped for games.
- **Statistics.** Mixed models (statsmodels MixedLM, REML); Benjamini–Hochberg FDR; Spearman
  correlations on position-centered values with 2,000 bootstrap resamples; split-half
  reliability with the Spearman–Brown correction; nested repeated CV with a positive control
  (tracked 40 → 10-yard split) and planted-signal power checks.
- **Pulls.** We built a matched Combine pull drill ↔ game pull comparison but could not reliably
  separate gap pulls from zone flow without defender context; it is excluded here.
