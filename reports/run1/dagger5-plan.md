# Kev 0.8B · DAgger round 5 plan (2026-12-06)

Approved by Brad on 2026-12-06:
- Run round 5 before the Phase 5–8 redo.
- **Budget ceiling raised to $130.**

The rules below were fixed and committed **before** any teacher test, play, training or evaluation in this round.

**Why this round** (`reports/run1/phase-4-dagger4.md`, and the analysis behind round 4's acceptance):
- **The code player's lead is kills, not survival.**
  - On held-out levels it dies in 40 games against round 4's 25.
  - It kills 2.53 enemies per 100 steps against 1.27, and fires when an enemy is lined up 76% of the time against 35%.
- **The round 4 teacher lacked the code player's aim.**
  - On training levels the D = 0.5 blend kills 1.88 per 100 steps and fires when lined up 39% of the time.
  - Its oracle overrode most aimed shots, because its short search rarely sees a shot pay off.
- **Round 4 reached 65% of its teacher's kill rate:** 1.22 vs 1.88 on training levels.

## 1. Teacher: oracle as a safety veto only

**Same blend mechanism** (`oracle/rollout_oracle.py --blend-delta D`):
- At each state, play the code player's action (`harness.code_player.Code2`, frozen at `d28dc0f`, visible state only) if the oracle's search values it within D of its best action.
- Otherwise play the oracle's action.
- Larger margins this round, so the oracle overrides only actions it rates clearly worse. Its death penalty is 50, so an action it expects to be fatal stays outside every D tried.

**Selection rule:**
- Play the blend at D = 5, 10 and 20 on **training** levels 0–99. Settings: k = 2, seed 0, the same search parameters (H 20, γ 0.98, death 50, robust 0.25, n_random 2).
- Compare with the round 4 teacher (D = 0.5: 19.35, finish 99%), already measured on the same levels.
- Among D ∈ {0.5, 5, 10, 20} with **finish rate ≥ 97%**, choose the highest mean score.
- Report kills per 100 steps and fire-when-lined-up for each.
- Held-out levels are not used for this choice.

**Labels** are unchanged from round 4:
- **Hard part:** the teacher's action.
- **Soft part:** the oracle's softmax over its values.
- `hard_mix` 0.5. `tie_spread` applies only when the teacher's action is the oracle's own.

## 2. Data

- **New states:** the round 4 model (`checkpoints/dagger4/kev0.8b-starpilot-dagger4`) plays training levels 100–474 greedy and 0–474 sampled, on the laptop.
  - Its Gate 4 training-level games (levels 0–99, greedy) are added as well.
  - The oracle relabels all of them (`oracle/label_states.py`), 0 mismatches required.
  - `oracle/augment_teacher.py` adds `code_action` and the collision-course label.
- **Sources:**
  - The oracle base data.
  - DAgger round 4 states and round 5 states, plus the round 3 rel training-level games, as in round 4.
  - Round 3 states are dropped as stale, as each round has dropped the round two back.
- **Weighting** (`train/build_bc.py`):
  - Unchanged from round 4: critical ×3, collision course (`lab_collision_threat_8`) ×3, regret ≥ 5 ×2, hopeless states dropped, calm 5% kept, bolt-only 10% kept.
  - **New: aimed shots ×3.** A DAgger state where an enemy is lined up (`lab_enemy_aligned_right` or `_left`) and the teacher's action fires toward that side gets 3 copies (`--aim_dup 3`).
  - Dev levels stay 475–499, with the plain oracle as the label, as in round 4.

## 3. Training

- From the round 4 adapter (`runs/dagger4/bc-kev0.8b`): 1 epoch, lr 5e-5, batch 8, LoRA 16, `max_state` 1280, bf16, seed 0, relative coordinates.
- One A40 ($0.59/h), a new pod. The live price is quoted before it is created.

## 4. Evaluation (Gate 4 protocol, laptop)

- Held-out levels 10000–10099 and training levels 0–99: greedy, k = 2, seed 0.
- Metrics: `eval/metrics`, `eval/screen_bands`, deaths by type.
- **Round 5 counts as an improvement only if all three hold:**
  - held-out mean > round 4's 13.19 (reported with its standard error and the paired difference);
  - evasion when threatened ≥ 0.6;
  - kills per 100 steps > 1.27.
- Fire-when-lined-up and evasion when merely near are reported, but they are not pass criteria.
- If it improves, round 5 becomes the core checkpoint for the Phase 5–8 redo. If not, round 4 stays.

## 5. Cost

| Item | Estimate |
|---|---|
| Teacher test, play, labelling, augmentation, evaluation | laptop, $0 |
| Training: about 160k records × 0.136 s per record ≈ 6 h, plus about 30 min of setup | ≈ $4 |
| **Projected project total** | about $102 (billing read) + $4 ≈ $106 of the $130 ceiling, leaving about $24 for the Phase 5–8 redo |

## Result: teacher selection (2026-12-06, training levels 0–99, run after this plan was committed)

| Teacher | Mean score | SE | Finished | Kills per 100 steps | Fire rate | Fires when lined up | Evasion when threatened |
|---|---|---|---|---|---|---|---|
| Plain oracle | 16.87 | 0.38 | 99% | 1.38 | 0.56 | 0.33 | 0.91 |
| Blend D = 0.5 (round 4) | 19.35 | 0.43 | 99% | 1.88 | 0.31 | 0.39 | 0.90 |
| Blend D = 5 | 20.31 | 0.48 | 99% | 2.00 | 0.14 | 0.59 | 0.91 |
| Blend D = 10 | 20.61 | 0.47 | 99% | 1.99 | 0.12 | 0.61 | 0.78 |
| **Blend D = 20** | **20.87** | 0.48 | 99% | 2.01 | 0.12 | 0.62 | 0.78 |

Every blend death is a single meteor death.

**Applying the pre-registered rule:**
- All four margins finish 99%, so all are eligible.
- D = 20 has the highest mean, so **the round 5 teacher is the blend at D = 20.**
- The ranking is monotone in D, but D = 5 to D = 20 differ by only 0.56, about one standard error.

**Notes, not part of the rule:**
- The larger margins nearly double the aim of the round 4 teacher: it fires at a lined-up enemy 62% of the time against 39%, and fires far less overall (0.12).
- Kills per 100 steps rise only from 1.88 to 2.0. That is still short of the code player's 2.53, which takes risks the oracle vetoes.
- Evasion when threatened drops to 0.78 at D ≥ 10: the code player dodges less and the oracle allows it when it judges the bolt survivable. The model's soft labels are still the oracle's values, and the evasion criterion (≥ 0.6) is unchanged.
