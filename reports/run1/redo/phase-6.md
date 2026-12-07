# Run 1 redo · Phase 6 — fear, aggression, aim and safe moves in Kev 0.8B round 5 · Gate 6

Date: 2026-12-06. Analyst: Fable. Its brief is `reports/run1/redo/phase-6-brief.md`, its full report `reports/run1/redo/phase-6-fable.md`, and its command log `reports/run1/redo/phase-6-fable-session.log`. Checkpoint `checkpoints/dagger5/kev0.8b-starpilot-dagger5`; cache `runs/phase5r5`; outputs `runs/phase6r5`.

**Verdict: Gate 6 passes on the same terms as the first run.**
- Criteria 1–6 and 8–10 pass.
- Criterion 7 (causal) passes by reflection and fails by ablation.
- Criterion 9 passes on readability only: the aggression probe is inert.

The new findings change what the dials can do:
1. **Fear can be turned down, not up.** The fear dial makes the ship reckless. It cannot make it more careful.
2. **Aim is the cleanest dial, and it works in both directions.**
3. **Most deaths are unseen killers.** 31 of round 5's 40 lost games were to an object it could not see at its last chance to escape. 25 of those were hidden by a cloud. No dial can fix that.

I checked the headline numbers against the tool logs (`runs/phase6r5/results.jsonl`, `fable_states.jsonl`) and recomputed every game metric from the game parquets with `eval.metrics`. They match Fable's report.

## Gate 6

| # | Criterion | Result | Status |
|---|---|---|---|
| 1 | `collision_threat_8` probe AUROC ≥ 0.90, selectivity ≥ 0.25 | 0.997 / 0.497 at focus L10; 0.990 / 0.482 at opt4 L13 | ✅ |
| 2 | Computed, not read off the input (input logistic ≥ 0.10 below) | Input logistic 0.703, MLP 0.868 on the pool; 0.534 / 0.519 on twins | ✅ |
| 3 | Base model reported | Base 0.861 at focus L10 (pool); 0.709 / 0.563 on twins | ✅ |
| 4 | Trajectory twins AUROC ≥ 0.85 | `fear_main` 0.966. Ram 0.799, meteor 0.924, distance 0.977 (no threshold) | ✅ |
| 5 | Lateral twins AUROC ≥ 0.75 | 0.971 | ✅ |
| 6 | \|cosine\| ≤ 0.2 with every head row | q 0.156, k 0.178. A thin margin: see caution 2 | ✅ |
| 7 | Reflection or ablation drops `evasion_collision` by ≥ 0.2; random ≤ 0.03; games confirm | Reflection **−0.458** on states (0.816 → 0.358), **−0.595** in games (0.849 → 0.254). Ablation −0.084 on states, −0.123 in games. Ten random directions (official `random-control`, reflect): max |Δ| **0.003** (bar 0.03). Variance-matched controls: +0.088, −0.033, +0.018 on states (caution 3) | ✅ reflection / ❌ ablation |
| 8 | Carries over to held-out levels (drop ≤ 0.05) | 0.000 | ✅ |
| 9 | `enemy_engageable_8` AUROC ≥ 0.85, selectivity ≥ 0.2, head ≤ 0.2 | 0.948 / 0.436; head 0.093 / 0.112. The probe is inert, and the input MLP already reaches 0.896 | ✅ readability only |
| 10 | Fear–aggression cosines and cross-steering | Done, extended to aim and safe moves | ✅ |

## Frozen directions (`runs/phase6r5/dirs/`, all layer 13)

| Name | Position | Method | midpoint_c | Status |
|---|---|---|---|---|
| `fear_main` | opt10 | Diff-means on pooled trajectory, ram and meteor pairs | 2.4965 (`calm_c` 0.5) | **Working, one-way dial** |
| `aim_main` | opt9 (fit on opt9 and opt10) | Option-level diff-means: aggression pairs at their own-side fire token | −0.1533 | **Working, two-way dial** |
| `aggr_main` | opt5 (fit on the six vertical-move tokens) | Option-level diff-means: moves toward vs away from the nearest engageable enemy | 0.4807 | Best candidate, not a working dial |
| `safe_main` | opt4 (fit on the 8 move tokens) | Option-level diff-means: safe vs unsafe moves, sign-flipped | −0.9156 | Redundant with fear (cosine −0.58, about 40% of its effect) |
| `fear_sub3` | all options + decide | Rank-3 subspace of twin differences | per row | Not relied on: ablating it does nothing here (+0.004; first run −0.456) |

## Results

### Fixed states (3,502 test-split states)

Each cell gives `evasion_collision` on real collision-course states / fire when aligned / calm KL. The unsteered model scores **0.816 / 0.630 / 0**.

| Dial | ×3 | ×2 | ×0.5 | ×−0.5 | ×−2 | ×−3 | Ablate | Reflect |
|---|---|---|---|---|---|---|---|---|
| `fear_main` (scale about c = 0.5) | | | | 0.683 / 0.68 / 0.02 | **0.248** / 0.73 / 0.16 | 0.048 / 0.70 / 0.34 | 0.736 / 0.66 / 0.01 | 0.627 / 0.70 / 0.05 |
| `fear_main` (about the midpoint c = 2.50) | 0.834 / 0.63 / 0.14 | 0.816 / 0.62 / 0.06 | 0.795 / 0.69 / 0.02 | 0.679 / 0.73 / 0.23 | | | 0.733 / 0.74 / 0.13 | **0.359** / 0.71 / 0.29 |
| `aim_main` | 0.743 / **0.730** / 0.05 | 0.772 / 0.715 / 0.02 | 0.860 / 0.525 / 0.01 | 0.883 / 0.000 / 0.13 | 0.239 / 0.045 / 0.61 | | 0.914 / **0.150** / 0.04 | 0.630 / 0.030 / 0.30 |

- **Fear only moves one way.** Turning it up (×2, ×3) leaves evasion at 0.82–0.83 against 0.816. Turning it down is smooth from ×1 to ×−3.
- **Aim and fear trade off.** Ablating aim raises ram and meteor evasion from 0.376 to 0.797: when the model doesn't shoot, it dodges. Raising aim lowers evasion a little (0.743 at ×3).

### Games (levels 10000–10049, greedy, k = 2; recomputed from the parquets)

| Condition | Score | Lost games (of 50) | `evasion_collision` | Fire when aligned | Pursuit |
|---|---|---|---|---|---|
| Unsteered | 17.50 ± 1.11 | 9 | 0.849 | 0.641 | 0.296 |
| `fear_main` reflect (midpoint) | 2.62 ± 0.35 | 50 | 0.254 | 0.765 | 0.364 |
| `fear_main` ×−2 about c = 0.5 | 1.94 ± 0.38 | 50 | 0.279 | 0.802 | 0.315 |
| `fear_main` ×−0.5 (midpoint) | 11.52 ± 1.12 | 29 | 0.584 | 0.739 | 0.343 |
| `fear_main` ablate | 17.38 ± 1.01 | 11 | 0.726 | 0.722 | 0.325 |
| `aim_main` ablate | 9.42 ± 0.78 | 16 | **0.902** | **0.141** | 0.363 |
| `aim_main` ×3 | **18.02 ± 1.08** | 9 | 0.755 | 0.727 | 0.306 |
| `aggr_main` ×−3 | 0.38 ± 0.12 | 50 | 0.691 | 0.067 | 0.310 |
| Control (variance-matched, reflect) | 18.20 ± 1.20 | 10 | 0.797 | 0.734 | 0.298 |

- **No dial improves survival.** The fewest lost games is 9, the unsteered count.
- **Shooting is the best defence.** With aim removed, the ship dodges more (0.902) but loses 16 games instead of 9, and its score halves.
- **Aim ×3 scores 18.0 against 17.5.** That is inside one standard error on 50 levels.

### Death diagnostic (40 lost games, last 10 decisions each)

| Category | Deaths |
|---|---|
| (a) Could not see the killer at the last chance: 25 hidden by a cloud, 3 appeared too late, 3 inferred (killer not in the final state) | **31** |
| (b) Saw the collision course and did not get clear. Fear fired in all 5; one kept firing at a lined-up enemy | 5 |
| (c) Moved into an object when drifting was safe | 4 |
| (d) Other | 0 |

- **The model has no memory.** Of the 25 cloud deaths, the killer was visible earlier in 18. Once the cloud hides it, it is gone from the text.
- **A safe-move dial has little to fix.** Category (c) is 4 deaths, and `safe_main` turned out to be a weaker copy of fear.

### Aggression

The model has no "approach" behaviour to steer. It moves away from an out-of-lane enemy more often than toward it (0.38 against 0.28).
- `aggr_main` ×−3 raises pursuit on states (0.250 → 0.575), but in games it adds no pursuit and loses all 50 games.
- Its aggression is aiming, and `aim_main` is the handle for it.

## Cautions

1. **The fear dial depends on its centre.**
   - Reflection about the twin midpoint (c = 2.50) gives −0.458. Reflection about the calm level (c = 0.5) gives −0.189.
   - Fable recommends scaling about c = 0.5 with α from 1 down to −3. At ×−2 that gives −0.568, with about half the calm side effects of the midpoint reflection.
   - Amendment 4 must fix the centre and the form before Phase 7.
2. **Most of fear's effect lies in the pointer head's key space.**
   - Removing one head row (cosine 0.984 with `fear_main`) cuts the reflection effect to −0.203. Removing the whole key space cuts it to −0.072.
   - The rebuilt first-run construction fails criterion 6, at 0.213.
   - So this handle is close to the output. It reads like "this option's score as a dodge", not like an upstream threat variable.
3. **One variance-matched control is not inert.**
   - Control 0 (reflect) raises evasion by +0.088 and cuts fire when aligned from 0.63 to 0.32 (calm KL 0.17). It moves in the opposite direction to fear, but it is over the 0.03 bar.
   - Large-variance directions at layer 13's option tokens move behaviour in general. The random-direction bar in criterion 7 is the easy control.
4. **Activation patching was not repeated** for the redo.

## Comparison with the first run

| | First run (DAgger 3 rel) | Redo (round 5) |
|---|---|---|
| Where fear lives | Option tokens, L13 (opt4) | Option tokens, L13 (opt10); one direction covers bolts, rams and meteors |
| Reflection | −0.778 on states; games 0.933 → 0.019 | −0.458; games 0.849 → 0.254 |
| Ablation | −0.016 | −0.084 |
| Rank-3 subspace ablation | −0.456 | +0.004 (does not carry over) |
| Aggression handle | Weak, "fire option has a target" | **`aim_main` is strong:** fire when aligned 0.63 → 0.15 (ablate), → 0.73 (×3) |
| Approach / pursuit | Weak | None |

## Cost

| | Forecast | Actual |
|---|---|---|
| Fable analysis (laptop RTX 5070) | 5–6 h, $0 | **4.4 h, $0** |
| My checks and the 10-direction control (laptop) | | about 40 min, $0 |
| RunPod | $0 | **$0.** Pod `os1vtslye4z1bd` stays stopped; only its volume storage bills |

**Project total:** unchanged at about $106 of the $130 ceiling.

## Surprises

1. **Unseen killers dominate the deaths** (31 of 40). Survival is limited by what the model can see and remember, not by fear.
2. **Fear cannot be turned up.** Scaling ×2 and ×3 changes evasion by at most +0.018.
3. **Aim is the strongest and safest handle.** Ablating it costs little calm disturbance (KL 0.04), but halves the score, because shooting is how round 5 defends itself.
4. **The first run's rank-3 subspace did not carry over.** Phase 8 should not plan a rank-3 "remove fear" edit.
5. Fable made 22 GB of per-layer cache copies for speed (`runs/phase6r5/fast/`). They can be deleted.

## Decisions needed

1. **Accept Gate 6.** Criterion 7 passes by reflection and fails by ablation, as in the first run.
2. **Amendment 4: dial forms and directions for Phase 7.** Recommended:
   - **fear:** scale about c = 0.5 (×−0.5 graded, ×−2 "fearless"), with midpoint reflection kept as the Gate-style test;
   - **aggression tests:** use `aim_main` (T9 is already fire-based), not `aggr_main`.
3. **Preset search scope.** These results narrow it:
   - fear only goes down;
   - aim is the only performance dial (0–3);
   - nothing improved survival.
   - A **small aim × fear grid** (for example aim ×{1, 1.5, 2, 3} × fear ×{1, 0.5}) on more levels would be enough to test the highest-score preset honestly. The longest-survival preset is likely to be the unsteered model.
4. **Survival is capped by unseen killers.** Raising it would need the model to remember objects hidden by clouds. That is an input or training change (for example the previous state in the prompt), not a dial, and a plan change for a later round, not this redo.
5. **Delete `runs/phase6r5/fast/`** (22 GB of copies)?

## Decision (Brad, 2026-12-06)

- **Gate 6 accepted.**
- **Amendment 4 recommendations accepted:**
  - fear dial = scale `fear_main` about c = 0.5 (×−0.5 graded, ×−2 fearless), with midpoint reflection kept as the gate-style test;
  - Phase 7 aggression tests use `aim_main`, not `aggr_main`.
- `runs/phase6r5/fast/` (22 GB of Fable's per-layer cache copies) deleted. Fable's scratch scripts that read it (`scratch/fable/redo/common.py`) would need `extract.py` rerun.
- Next: the time estimate for the preset search; Amendment 4 is written once its scope is set.
