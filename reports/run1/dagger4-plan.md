# Kev 0.8B · DAgger round 4 plan (2026-12-05)

Approved by Brad on 2026-12-05:
- **Budget ceiling raised to $115.** Project spend is about $100 before this round.
- Plan, in order:
  1. Nimble 9B eval.
  2. 0.8B round 4.
  3. If round 4 improves the score, redo Phases 5–8 on the new checkpoint.
  4. A 9B round only if Nimble surprises us.

The rules below were fixed and committed **before** any teacher test, training or evaluation in this round.

**Why this round.** Findings from `reports/run1/diag-0.8b.md` and `reports/codeplayer.md`:
- 5.2 of the 5.4-point gap to the oracle comes from deaths.
- Rams (a third of deaths) were invisible to the bolt-only threat labels.
- 77% of fatal choices are in states no current label flags.
- The tier 2 code player gets twice the oracle's kills from a quarter of the shots.

## 1. Teacher

**Blended teacher** (`oracle/rollout_oracle.py --blend-delta D`):
- At each state, take the code player's action (`harness.code_player.Code2`, frozen at `d28dc0f`, visible state only) if the oracle's own search values it within D of the best action.
- Otherwise take the oracle's action.
- The oracle keeps its veto on anything risky: its death penalty is 50, so an unsafe action is far outside any D tried.
- Among near-equal actions, the code player's home pull also stands in for the agreed screen-position preference. No separate change is made to the oracle.

**Selection rule:**
- Play the plain oracle and the blend at D = 0.5, 1 and 2 as players on **training** levels 0–99. Settings: k = 2, seed 0, the same search parameters (H 20, γ 0.98, death 50, robust 0.25).
- Choose the D with the highest mean score.
- **Use the blend only if that mean is ≥ the plain oracle's mean on the same levels.** Otherwise round 4 uses the plain oracle as teacher.
- Held-out levels are not used for this choice.

**Labels.** For each state:
- **Hard part:** the teacher's action.
- **Soft part:** the oracle's softmax over its values, unchanged, so the model still learns which actions are deadly.
- `hard_mix` 0.5, as before. `tie_spread` applies only when the teacher's action is the oracle's own.

## 2. Data

- **States:**
  - The DAgger 3 rel model played training levels 100–474 greedy and 0–474 sampled, on the laptop (`runs/dagger4/play_*.parquet`).
  - The oracle relabels those states with `oracle/label_states.py`, 0 mismatches required.
- **Sources:**
  - The oracle base data, as in rounds 1–3.
  - DAgger rounds 3 and 4. Round 2 states are dropped as stale, as round 3 dropped round 1.
  - The model's own Gate 4 training-level games (0–99).
- **Augmentation** (`oracle/augment_teacher.py`): every state gets
  - `code_action`;
  - `lab_collision_threat_8`: any visible lethal object (bolt, enemy ship or meteor) on course to hit the drifting ship within 8 steps. This is the fear scope Brad set on 2026-12-04.
- **Weighting** (`train/build_bc.py`). Regret = the oracle's best value minus its value for the model's action.

  | State | Copies |
  |---|---|
  | Critical: the model's action is deadly (value < −20) and an escape existed | ×3, as round 3 |
  | Regret ≥ 5, not critical | **×2 (new)** |
  | `lab_collision_threat_8` (replaces the bolt-only threat flag) | ×3 |
  | Hopeless states (best < −20) | dropped |
  | Calm | 5% kept |
  | Bolt-only | 10% kept |

  The dev levels stay 475–499.

## 3. Training

- From the DAgger 3 rel adapter: 1 epoch, lr 5e-5, batch 8, LoRA 16, `max_state` 1280, bf16, seed 0, relative coordinates.
- Hardware: one A40 ($0.59/h). The migrated Nimble pod is reused after its eval.

## 4. Evaluation (Gate 4 protocol, laptop)

- Held-out levels 10000–10099 and training levels 0–99: greedy, k = 2, seed 0.
- Metrics: `eval/metrics` as for every gate, plus:
  - a **screen-band metric**: share of time and of deaths in each quarter of the screen, by x and by y;
  - deaths by type, including rams.
- **Round 4 counts as an improvement if** the held-out mean is above DAgger 3 rel's 11.39 (reported with its standard error) **and** evasion when threatened stays ≥ 0.6.
- If it improves:
  - Phases 5–8 are redone on the new checkpoint.
  - `tests/causal_tests.yaml` is amended (fear scope = collision course) and committed before any steering run.
  - The talk demo keeps the DAgger 3 rel checkpoint and its fear edit until then.

## 5. Cost

| Item | Estimate |
|---|---|
| Play, labelling, teacher test, augmentation, evaluation | laptop, $0 |
| Training: about 150k records × 0.156 s/record ≈ 6.5 h | ≈ $4 |
| Nimble eval (before this) | ≈ $2 |
| **Projected total** | about $106 of the $115 ceiling, before any Phase 5–8 redo |

## Result: teacher selection (2026-12-05, training levels 0–99, run after this plan was committed)

| Teacher | Mean score | SE | Finished | Deaths |
|---|---|---|---|---|
| Plain oracle | 16.87 | 0.38 | 99% | 1 (meteor) |
| **Blend D = 0.5** | **19.35** | 0.43 | 99% | 1 (meteor) |
| Blend D = 1 | 18.75 | 0.44 | 98% | 2 (meteors) |
| Blend D = 2 | 19.33 | 0.38 | 100% | 0 |

**Applying the pre-registered rule:**
- D = 0.5 has the highest mean, ahead of D = 2 by 0.02, which is well inside the noise.
- 19.35 ≥ 16.87, so the blend is used.

**Round 4 teacher: blend with D = 0.5.** It scores 2.5 points above the oracle and still finishes 99% of levels. Outputs are in `runs/dagger4/teacher/`.
