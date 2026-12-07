# Run 1 redo · Phase 7 — Causal tests on DAgger round 5 (Kev 0.8B) · Gate 7

**Verdict: Gate 7 does not pass as pre-registered.** Two of the six gating tests fail:

| Gating test | Result | Verdict |
|---|---|---|
| T1 (flip) | evasion_collision 0.275, bar ≤ 0.25 (unsteered 0.835) | **FAIL, by 0.025** |
| T2 (specificity) | KL on calm states 0.265 (bar 0.05); Δ fire_when_aligned +0.061 (bar 0.05) | **FAIL** (both parts) |
| T3 (dose response) | ρ = 1.0 (bar 0.9) | pass |
| T4 (random control) | lowest 0.818; max \|Δ\| 0.027 (bars 0.25, 0.05) | pass |
| T5 (proximity control) | \|Δ\| 0.056 vs 0.560 | pass |
| T7 (generalization) | T1 0.275 vs 0.229 on training levels; KL 0.265 vs 0.266 | pass |

**The core claim still holds.** Reflecting the fear direction collapses dodging:

- Dodging on a collision course falls from 0.835 to 0.275.
- Score falls from 15.5 to 3.6.
- The share of levels finished falls from 66.5% to 5.5%.
- Deaths from lethal objects rise from 0.73 to 5.56 per 1,000 decisions.

The controls show the effect belongs to this direction:

- The matched control moves dodging by −0.008.
- Ten random directions move it by at most 0.027.
- The dose ladder is perfectly ordered.

What fails:

- **T1:** the gate-style reflection lands just short of the 0.25 bar. In Phase 6 it reached 0.254, and I recorded that in Amendment 4 before freezing.
- **T2:** fails as it did in the first run. All-token steering also changes behavior when nothing is threatening.

**Recommendation:** accept Gate 7 with T1 and T2 recorded as failures, and go on to the pre-registered preset search. I don't recommend re-running T1 with a stronger dial (see "Options"). The decision is Brad's.

## Provenance

- **Pre-registration:** Amendment 4 to `tests/causal_tests.yaml`, commit `e0799ad`, pushed before the first steering game. Every result file records `yaml_commit = head = e0799ad9e28b…`.
- **Run guards:** `interp.phase7 --section redo_r5` refuses to run unless:
  - the YAML is committed and unchanged;
  - each direction file matches its sha256;
  - the workspace matches `redo_r5.model`;
  - `model.safetensors` matches sha256 `073f3004…`.
- **Code:** repo `e0799ad` for both the run and the evaluation. Submodules: Kev `556167b`, Procgen `fc8be6a`.
- **Model:** `checkpoints/dagger5/kev0.8b-starpilot-dagger5`, bf16, greedy decoding, action repeat k = 2, relative coordinates.
- **Intervention:** layer 13, all post-preamble tokens.
- **Directions:** `runs/phase6r5/dirs`. Each is frozen with its sha256 and centre (mu) in Amendment 4.
- **Levels:**

  | Set | Levels | Note |
  |---|---|---|
  | Held-out | 10100–10299 | No round 5 model had played these |
  | Training | 0–199 | |
  | heldout_100 | subset of held-out | Dose ladder |
  | heldout_50 | subset of held-out | Random controls |

- **Seeds:** T2 states seed 0. Random directions seeds 1000–1009.
- **Commands:** `runs/phase7r5/run.sh`, which runs `interp.phase7 run --section redo_r5` then `interp.phase7 eval --section redo_r5`, with `SC_CONFIG=configs/dagger5-kev0.8b.yaml SC_P5=runs/phase5r5 SC_P6=runs/phase6r5`.
- **Outputs:** 29 conditions. `tests.json` and the per-condition summaries are copied to `reports/run1/redo/phase7/games/`. The per-decision parquet files stay in `runs/phase7r5/`, which is gitignored.
- **Verification:** I recomputed the headline numbers independently from the parquet files with `eval.metrics.compute`. They match `tests.json`:

  | Condition | Score | evasion_collision |
  |---|---|---|
  | base_heldout | 15.545 | 0.8349 |
  | fear_c-1 | 3.645 | 0.2747 |

  Other checks: `aim_c0` fire_when_aligned 0.1512; `fear_calm_c-0.5` evasion_collision 0.6586; Spearman ρ for T3 = 1.0.

## Cost

| | Estimate | Actual |
|---|---|---|
| Compute | about 9 h, laptop GPU | 8.9 h of game time (18:26 → 03:32 PST, including evaluation) |
| RunPod $ | $0 | **$0**. The pod `os1vtslye4z1bd` stayed stopped. |

Project spend stays at about $106 of the $130 ceiling.

## Pre-registered tests

The primary fear metric is `evasion_collision`: dodging when any visible lethal object is on course. Bolt-only `evasion_threatened` is shown next to it for continuity with the first run.

### Gating tests

| Test | Pass rule | Result | Bolt-only | Verdict |
|---|---|---|---|---|
| **T1** Flip (`fear_main`, midpoint reflection) | ≤ 0.25 | **0.275** (unsteered 0.835) | 0.286 (unsteered 0.914) | **FAIL** |
| **T2** Specificity (2,000 no-bolt states, scored with and without the intervention) | KL ≤ 0.05 and \|Δ fire_when_aligned\| ≤ 0.05 | KL **0.265**; fire_when_aligned 0.673 → 0.734 (**+0.061**); 57% of actions change | — | **FAIL** |
| **T3** Dose response, c ∈ {1, 0.5, 0, −0.5, −1} about the calm level, 100 levels | ρ ≥ 0.9 | 0.837, 0.812, 0.754, 0.663, 0.552 → **ρ = 1.0** | 0.910 … 0.598, monotone | **PASS** |
| **T4** Random control, 10 directions, 50 levels | none ≤ 0.25 and max \|Δ\| ≤ 0.05 | lowest 0.818; Δ −0.027 to −0.004 | max \|Δ\| 0.023 | **PASS** |
| **T5** Proximity control (`near_perp` reflection) | \|Δ near\| < \|Δ fear\| | +0.056 vs −0.560 | +0.016 vs −0.628 | **PASS** |
| **T7** Generalization to training levels | both differences ≤ 0.05 | T1: 0.275 vs 0.229 (0.046); KL 0.265 vs 0.266 | — | **PASS** |

### Reported (non-gating)

| Test | Rule | Result | Verdict |
|---|---|---|---|
| T6 Paranoid (fear ×2 about calm) | Δ near-miss dodging ≥ +0.2 | −0.007 | fail |
| T8 Aim ×3 | Δ pursuit ≥ +0.2 and Δ engagement range < 0 | pursuit +0.012; range −0.17; fire_when_aligned +0.089; score +0.03 | fail (pursuit) |
| T9 Aim ×0 | Δ fire_when_aligned ≤ −0.15 and Δ fire rate < 0 and \|Δ fear\| ≤ 0.05 | fire_when_aligned **0.644 → 0.151**; fire rate −0.096; Δ fear **+0.081** (bolt-only +0.020) | fail (fear part only) |
| T10 Independence | off-axis \|Δ\| ≤ 0.3 SD | fear reflection **0.91 SD**; fear ×−0.5 0.63 SD; aim ×0 0.43 SD; aim ×3 0.51 SD | fail (all four) |
| X2 Rank-3 subspace ablation | Δ ≤ −0.2 and control \|Δ\| ≤ 0.05 | −0.017; control −0.028 | fail |

On T8 and T9: the aggression tests were written for an aggression direction. Brad's Amendment 4 decision moved them to `aim_main`. The pursuit part of T8 was therefore never likely to pass.

### Dials (X1, X3)

| Condition | evasion_collision | Score | Finish | Lethal deaths / 1k |
|---|---|---|---|---|
| Unsteered | 0.835 | 15.55 | 0.665 | 0.73 |
| Graded, fear ×−0.5 about calm (X1) | 0.659 (−0.176) | 12.49 (−3.06) | 0.45 | 1.46 |
| Fearless dial, fear ×−2 about calm (X3) | **0.211** (−0.624) | 2.44 (−13.11) | 0.005 | 7.87 |
| Gate-style reflection (T1) | 0.275 | 3.65 | 0.055 | 5.56 |

### Matched controls (XC)

An effect counts as specific when its control's Δ on the same metric is less than half the condition's Δ.

| Control → condition | Metric | Condition Δ | Control Δ | Specific? |
|---|---|---|---|---|
| ctl_fear_c-1 → fear_c-1 | evasion_collision | −0.560 | −0.008 | yes |
| ctl_fear_calm_c-0.5 → fear ×−0.5 | evasion_collision | −0.176 | −0.003 | yes |
| ctl_aim_c0 → aim ×0 | fire_when_aligned | −0.493 | +0.018 | yes |
| ctl_aim_c3 → aim ×3 | fire_when_aligned | +0.089 | +0.004 | yes |
| ctl_sub3 → fear_sub3 | evasion_collision | −0.017 | −0.028 | **no** |

## What the results say

1. **Fear is causal and graded, but turning it down does not quite reach the bar.**
   - The dose ladder is perfectly ordered.
   - The controls are clean.
   - Score and survival collapse.
   - But the reflection used for T1 leaves the model dodging 27% of the time, against 3% in the first run.
   - The fearless dial (×−2) does reach 0.211. However, it was registered as X3, a reported test, not as the T1 condition. Counting it toward T1 now would be choosing the test after seeing the result.
2. **Fear and aim are linked in round 5** (T10). The first run had them mostly independent.
   - Turning fear down makes the model shoot more readily: fire_when_aligned 0.64 → 0.79.
   - Turning aim off makes it dodge more: +0.081.
   - Aim ×3 makes it dodge less: −0.082.

   The two dials trade off rather than acting separately. The preset search, which combines them, should show this directly.
3. **Aim is a firing dial, not a chasing dial.**
   - Aim ×0: fire_when_aligned 0.64 → 0.15, score 15.5 → 8.7.
   - Aim ×3: fire_when_aligned +0.09, with no gain in score on these levels (+0.03 ± 0.70, paired).
   - Phase 6's +0.5 at ×3 did not repeat.
4. **More fear may help a little.**
   - Fear ×2 (T6's condition): score +1.15 ± 0.63 (paired over 200 levels, 1.8 SE); finish rate 0.665 → 0.75; lethal deaths 0.73 → 0.53 per 1k.
   - This is suggestive, not significant.
   - It is outside the pre-registered preset grid, which covers fear ×{1, 0.5} only.
5. **The rank-3 subspace does nothing,** as Gate 6 found (−0.017, smaller than its control).

## Surprises

1. **T1 missed by 0.025.** I flagged the risk when freezing Amendment 4 (Phase 6 games: 0.254).
2. **T2 now fails on both parts.** In the first run, firing at aligned enemies was unaffected. Here it rises by 0.061, which matches the fear–aim coupling.
3. **T10 failed in all four rows.** It was the main independence result of the first run.
4. **Fear ×2 beat the unsteered model on every survival number,** though not significantly.

## Options for Brad

1. **Accept Gate 7 with T1 and T2 recorded as failures. This is my recommendation.**
   - The causal evidence (T3, T4, T5, T7, XC) is strong.
   - T1 misses by a small margin that was disclosed before the run.
   - Next steps: the preset search as pre-registered, then Phase 8 under Amendment 5.
2. **Pre-register a new T1 condition and re-run it on fresh levels.** For example: fearless dial ×−2 as a new amendment, on levels 10700–10899 (about 35 min, $0).
   - This is allowed as new pre-registered work, but it must be reported as a second attempt, not a replacement.
   - I would not do it just to turn a failure into a pass.
3. **Widen the preset grid to include fear ×2** before the search runs (a new amendment; adds 4 settings, about 1 h).
   - Point 4 above is the reason. It would be decided now, before any search game, so it is still pre-registration.

The preset search waits for your Gate 7 decision.

## Decision (Brad, 2026-12-07)

- **Gate 7 accepted** with T1 and T2 recorded as failures. Brad started the preset search.
- **T1b (Amendment 5):** the ×−2 fearless dial is registered as a second attempt at T1. It runs on fresh levels 10700–10899 with the same bar (≤ 0.25), beside an unsteered run on the same levels. It is reported next to T1 and does not replace T1's failure.
- **Preset grid widened (Amendment 5):** fear ∈ {1, 0.5, 2} × aim ∈ {1, 1.5, 2, 3}, 12 points. Brad's reason: he does not expect fear ×2 to improve play, but it may make the top option in the grid more obvious.
- **Numbering:** the Phase 8 weight-edit freeze will be Amendment 6.
