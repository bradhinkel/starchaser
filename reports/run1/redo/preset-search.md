# Run 1 redo · T1b and preset search (Amendment 5) · round 5, Kev 0.8B

**Summary**

- **T1b passes.** The ×−2 fearless dial cuts dodging on a collision course to **0.223** on fresh levels (bar ≤ 0.25; unsteered 0.848). This is a second attempt and is reported beside T1. T1's failure (0.275) still stands.
- **Highest score: aim ×2 + fear ×2 is "confirmed better" under the pre-registered rule.**
  - On the confirmation levels it scored 17.61 against 15.58 unsteered: paired **+2.03 ± 0.61**, 3.3 SE.
  - On the search levels it only tied the unsteered model (+0.04 ± 0.62).
  - The honest effect size is therefore about **+1 point** (pooled over 400 levels: +1.03 ± 0.44), not +2.
- **Longest play: the unsteered model was selected,** so there is no "longest play" preset.
- **Fear ×2 helped, against Brad's expectation,** but only together with aim ×2–3. Fear ×2 alone scored −1.26 on the search levels. Aim alone, or with less fear, never beat the unsteered model.

**Cost:** laptop only, $0. Game time about 7.9 h:

| Part | Time |
|---|---|
| Implementation check | 2 min |
| T1b | 39 min |
| Search, 12 settings | 6.1 h |
| Confirmation, 2 settings | 1.1 h |

The pod `os1vtslye4z1bd` stayed stopped. Project spend stays at about $106 of $130.

## Provenance

- **Pre-registration:** Amendment 5, commit `06158ed`, pushed before any T1b or search game. Every result file records `yaml_commit = 06158ed`.
- **Code fixes during the run.** Each was committed before the games it affected; none changes steering or scoring.
  - `4b6a675` fixed the implementation check, which had built two steering contexts at once and so applied aim twice. That run was discarded and is kept as `check_bad1`.
  - `82bf902` fixed result filenames. `Path.with_suffix` cut names such as `aim1.5_fear0.5` at the ".5". Each JSON holds its own aim and fear values, so the five affected files were renamed from those values. One setting, aim 1.5 + fear 2, collided with aim 1.5 + fear 1 and was skipped, so it was played after the fix.
  - Search and confirmation games therefore record HEAD `4b6a675` or `82bf902`.
- **Model and play:** round 5 checkpoint, sha256 checked by the run guard. bf16, greedy decoding, k = 2, relative coordinates. Layer 13, all post-preamble tokens.
- **Two-dial steering:** `interp/preset.py`. Fear (`fear_main` scaled about the calm level 0.5) runs before aim (`aim_main`, scaled about −0.153). A dial at ×1 adds no hook.
- **Implementation check** (`check.json`), all passing:

  | Check | Result |
  |---|---|
  | Aim ×3 alone, two-dial vs single-direction player | 552 / 552 actions identical |
  | Fear ×0.5 alone, two-dial vs single-direction player | 538 / 538 actions identical |
  | Both dials on, layer-13 output vs fear-then-aim applied by hand | max error 0.0005, against changes up to 0.98 |

- **Levels:**

  | Use | Levels |
  |---|---|
  | T1b | 10700–10899 |
  | Search | 10500–10699 |
  | Confirmation | 10300–10499 |

  None had been played by a round 5 model before this run.
- **Files:**
  - `reports/run1/redo/preset/`: `selection.json`, `confirm.json`, `check.json`, per-setting summaries, run scripts and step log.
  - T1b: `reports/run1/redo/phase7/games/t1b.json`.
  - Parquet files stay in `runs/preset_r5/` and `runs/phase7r5/`.

## T1b — second attempt at the flip test

| | Unsteered (`base_T1b`) | Fearless dial ×−2 (`fear_calm_c-2_T1b`) |
|---|---|---|
| Dodging on a collision course (bar ≤ 0.25) | 0.848 | **0.223 → PASS** |
| Dodging bolts only | 0.916 | 0.255 |
| False-alarm dodging (lethal object near, not on course) | 0.516 | 0.603 |
| Score | 16.08 | 1.89 |
| Levels finished | 73.5% | 0% |
| Lethal deaths / 1k decisions | 0.56 | 8.15 |
| Fire when aligned | 0.616 | 0.831 |

The bolt-only figure (0.255) would miss the first run's bolt-only bar by 0.005. The redo's pre-registered metric is the collision-course figure.

This dial also scored 0.211 on 10100–10299 in X3. That is consistent: the ×−2 dial reliably gets under the bar, while the midpoint reflection (T1) does not.

## Preset search (levels 10500–10699)

| Aim | Fear | Score (± SE) | Finish | Steps | Lethal deaths / 1k | Dodging (collision) | Fire when aligned |
|---|---|---|---|---|---|---|---|
| 1 | 1 (unsteered) | 16.42 ± 0.57 | 0.750 | **478.7** | 0.52 | 0.827 | 0.624 |
| 1.5 | 1 | 15.39 ± 0.58 | 0.660 | 463.3 | 0.73 | 0.791 | 0.657 |
| 2 | 1 | 16.21 ± 0.62 | 0.690 | 457.7 | 0.68 | 0.778 | 0.711 |
| 3 | 1 | 15.57 ± 0.62 | 0.635 | 443.0 | 0.82 | 0.732 | 0.734 |
| 1 | 0.5 | 15.92 ± 0.60 | 0.695 | 460.8 | 0.66 | 0.779 | 0.666 |
| 1.5 | 0.5 | 15.89 ± 0.59 | 0.670 | 457.7 | 0.72 | 0.758 | 0.682 |
| 2 | 0.5 | 15.61 ± 0.63 | 0.660 | 441.4 | 0.77 | 0.732 | 0.729 |
| 3 | 0.5 | 14.11 ± 0.64 | 0.560 | 418.3 | 1.05 | 0.698 | 0.748 |
| 1 | 2 | 15.16 ± 0.56 | 0.670 | 465.3 | 0.71 | **0.846** | 0.600 |
| 1.5 | 2 | 15.49 ± 0.60 | 0.680 | 455.7 | 0.70 | 0.820 | 0.658 |
| 2 | 2 | **16.46 ± 0.59** | 0.705 | 465.5 | 0.63 | 0.800 | 0.682 |
| 3 | 2 | 16.39 ± 0.61 | 0.715 | 460.1 | 0.62 | 0.778 | 0.723 |

**Selection** (pre-registered rule):
- **Highest score:** aim 2 + fear 2, at 16.46. It beat the unsteered model by 0.04, well inside noise; the rule picks the top point regardless of margin.
- **Longest play:** the unsteered model (478.7 steps).

**Pattern.** Aim raises fire_when_aligned and lowers dodging (the coupling seen in T10). Fear does the reverse. Each dial alone costs score. Fear ×0.5 plus high aim is the worst corner: 14.11, with the most deaths. Fear ×2 offsets the dodging that aim gives up, and only the aim 2–3 × fear 2 corner matches the unsteered model.

## Confirmation (levels 10300–10499)

| | Score | Finish | Steps | Lethal deaths / 1k | Dodging | Fire when aligned | Kills / 100 |
|---|---|---|---|---|---|---|---|
| Unsteered | 15.58 ± 0.53 | 0.695 | 480.9 | 0.63 | 0.827 | 0.610 | 1.80 |
| Aim 2 + fear 2 | **17.61 ± 0.54** | **0.785** | 491.7 | **0.44** | 0.815 | 0.678 | 1.99 |

| Objective | Pick | Paired difference vs unsteered (200 levels) | Rule (> 0 by ≥ 2 SE) | Preset |
|---|---|---|---|---|
| Highest score | aim 2 + fear 2 | score **+2.03 ± 0.61** (3.3 SE) | **confirmed better** | aim 2 + fear 2 |
| Longest play | unsteered | — | not confirmed (the pick is the unsteered model) | unsteered |

The preset also played 10.8 ± 10.4 more steps (not significant), finished more levels (78.5% vs 69.5%) and died less.

## Reading it

1. **The rule says confirmed, but the size is uncertain.** The same setting gained +0.04 on 200 search levels and +2.03 on 200 confirmation levels. That spread is larger than the SEs would suggest, but not impossible (about 2.3 SE apart).
   - Pooled over all 400 levels: **+1.03 ± 0.44**.
   - The Phase 7 fear ×2-alone run gained +1.15 ± 0.63 on 10100–10299, but fear ×2 alone lost 1.26 on the search levels.

   My reading: a real but small improvement, about one point, from playing slightly more cautiously while firing more. The demo should describe it as "about one point better, confirmed on held-out levels", not "+2".
2. **No longest-play preset exists.** Every steered setting played as long as or shorter than the unsteered model on the search levels.
3. **Fear ×2 made the top of the grid clearer, as Brad hoped.** Without the fear ×2 row, the best point would have been the unsteered model.

## Surprises

1. The search and confirmation gains for the same preset differ by about 2 points.
2. Fear ×2 helped in combination, although Brad expected it not to (and it did not help alone on these levels).
3. Two bugs in my new code, both caught before results were used: a double-applied hook in the check, and truncated filenames. Neither affected steering or scoring in the games used.

## For Brad

1. Accept T1b (pass, as a second attempt) and the preset results. The highest-score preset is **aim ×2 + fear ×2** (confirmed). There is no longest-play preset.
2. Optional, $0, about 35 min: one more fresh-level run of the preset vs unsteered (for example 10900–10999 plus 11000+, if the held-out range is extended) to narrow the effect size before the demo quotes a number. This would be a new pre-registered check, not a re-selection.
3. Next steps on the plan: Phase 8 on round 5 (Amendment 6 before any weight edit), refresh slide 2, and add round 5 plus the fearless dial and the preset to the demo.
