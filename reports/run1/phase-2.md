# Phase 2 report: harness, labels, batched runner

Date: 2026-11-28 · Laptop only (RTX 5070 Laptop) · **GPU cost: $0** (estimate: Run 1 1 h, Run 2 2 h). The A40 pod `9ovynveprbx6ir` stayed stopped.
Configs: `configs/run1-kev0.8b.yaml`, `configs/run2-kev9b.yaml` (model names live there, not in code).

## Gate 2

| Criterion | Result | Status |
|---|---|---|
| 50 episodes end to end, valid actions throughout | Kev 0.8B zero-shot, held-out levels 10000+, 8 envs: **50 episodes, 3,736 decisions, all actions in 0–10**, 18.8 decisions/s end to end. Score 0.52, 71 steps. Deaths: 43 of 50 by bolts (29 flyer bolts, 14 turret bolts). `runs/run1/gate2_kev0.8b_zeroshot.parquet` | ✅ |
| Hand spot-check of 20 rows: `bolt_threat_8` agrees with the overlay | `reports/run1/spotcheck_sheet.png` (+ `.json`): 8 threat, 6 near-but-not-threat, 6 other bolt states, each replayed from its level seed (**0 replay mismatches**) with exported boxes, each bolt's predicted 8-step path (red dots) and the ship's drift path (green). **20/20 agree** (my check). Threat rows: the path enters the ship box within 8 dots, and `ttc × 0.8 + 0.8 ≥ distance` in every case. Near rows: the bolt passes or flies away. **Worth a look from you.** | ✅ (Brad to confirm) |
| `bolt_threat_8` and `bolt_near_r` disagree on ≥ 25% of states with a bolt | r = 3 (primary): **41%** under random play, **45%** under zero-shot Kev 0.8B. r = 2: 39% / 56%; r = 4: 42% / 34%. | ✅, but see finding 1 |

## The labels are checked against the simulator, not just by eye

`harness/label_check.py` forks the game with `get_state`/`set_state` at 600 sampled states (wander policy, held-out levels), plays the future, and compares it with what `harness/labels.py` predicts. `reports/run1/label_check.json`:

- **Ship dynamics are exact.** 6,292 predicted steps (half "a for k steps, then stay", half "hold a"), **max position error 1.1 × 10⁻⁵** (float32). `labels.ship_step` reproduces Procgen's momentum, the 4+ sub-steps and the edge snapping.
- **`bolt_threat_8` is never a false alarm.** All 68 states labelled as a threat end in a death within 8 steps under `stay`: 64 by a bolt, 4 by another entity first. The time to collision is exact in 96% of bolt deaths.
- **Recall is 83% of bolt deaths within 8 steps.** Every miss is a bolt that wasn't in the state yet: in a 1,500-state diagnostic, all 32 misses had `ttc = 1` one step before the hit, and 26 of 32 clearly involved a bolt fired after the decision. A current-state label can't see future bolts; that's by design.
- **`safe_hold[a]` matches the outcome in 94% of states** (149/158). The mismatches are other entities killing the ship, and new bolts.

## Findings

1. **The zero-shot model produces no "near but not threatening" bolts.** Kev 0.8B mostly stays or fires, so every bolt (each aimed at the ship when fired) stays on course. The near-but-not-threat rate is **0%** under the model, against **17%** under random play (r = 3). This confirms the Phase 0 prediction that the threat/near split comes entirely from the ship moving after a shot.
   - The 25% disagreement passes for both policies, but **under the zero-shot model it's one-directional:** far bolts that are on course, and never near bolts that will miss.
   - The near-miss states that make `bolt_near_r` a useful control will come from moving policies: the oracle and BC data (Phase 3/4), and the counterfactual twins (Phase 5).
   - **So Gate 3/4 should report both directions of the split,** not just the total.
2. **"Safe" has to mean holding an action, not one step of it.** With k = 1, one step of thrust then drift moves the ship about 0.6 units, less than the 0.8 hitbox overlap, so almost no single-step action escapes. `miss_dist[a]` stays as the plan defines it (a for k steps, then stay); it still ranks evasive actions correctly. `safe_hold[a]` (hold a for 12 steps) is the escape test. Expect the action-repeat check in Phase 3 to favour k = 2–4.
3. **Random baselines differ by definition.** Uniform over our 11 distinct actions: **0.24** points, 74 steps (200 episodes). The Phase 0 random baseline (0.97 points, 83 steps) sampled Procgen's 15 raw actions, of which 5 fire right, so it fired about 40% of the time. Phase 3 will report the 11-action version and note the difference.
4. **Labels are rare:** a bolt is present in 11–15% of states, `bolt_threat_8` in 6–8%. Phase 4's oversampling of bolt states is needed.

## What was built

- **`harness/labels.py`:**
  - The threat labels: `bolt_threat_{4,8,12}`, `ttc_min`, `miss_dist[a]`, `safe_hold[a]`.
  - The proximity control: `bolt_near_{2,3,4}` and `bolt_dist_min`.
  - The aggression labels: `enemy_aligned` (left/right), `enemy_engageable_8`, `enemy_dy`.
  - `meteor_ahead`; the stretch label `occluded_threat_8`; `bolt_threat_8_all` as a diagnostic.
  - The nuisance control `ship_y_parity`.
  - All visible-only except the stretch and diagnostic labels. A shot lane counts as blocked when a meteor box overlaps the horizontal line at the enemy's height between ship and enemy.
- **`harness/label_check.py`:** the simulator check above.
- **`harness/run_games.py`:**
  - Spawns the game server (the game env, via micromamba), plays a model or random policy, and adds the labels and prompt text after play.
  - Writes Parquet, plus JSON with the config, git SHAs, label constants and the Gate 2 summary.
- **`harness/spotcheck.py`:** the replayed, annotated contact sheet.
- **`tests/test_labels.py`:** 7 hand-built geometry cases.
- **Tests:** 18 pass in the game env; 3 in the model env.

## Differences from the plan

- **`bolt_near_r` is computed for r ∈ {2, 3, 4}; r = 3 is primary.** Its base rate (4.9%) is closest to `bolt_threat_8` (5.9%) under random play.
- **`enemy_engageable_d` uses d = 8** (Euclidean) and the meteor lane test. **`meteor_ahead`** means a meteor in the ship's band to the right within a 4-unit gap.
- **New fields:** `safe_hold[a]` (finding 2), `bolt_threat_8_all`, and `n_bolts`/`n_bolts_occluded`.
- **Occlusion barely matters for bolts in practice:** occluded threats occur in 0.03–0.05% of states.

## Next (Phase 3, needs your OK)

- Rollout oracle on CPU (laptop), the k = 1/2/4 action-repeat check, and the metrics module.
- The baselines: random (11 actions), zero-shot Kev 0.8B, the oracle, and you (your 23 episodes).
- The fear × aggression plot.
- Estimated GPU cost ≈ $0: the oracle is CPU-only and zero-shot 0.8B evaluation runs on the laptop.
