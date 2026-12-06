# Run 1 · Phase 4 — Kev 0.8B DAgger round 5 · result

Date: 2026-12-06. Plan, committed before any teacher test, training or evaluation: `reports/run1/dagger5-plan.md`.

**Verdict: round 5 is an improvement under the pre-registered rule.** Kev 0.8B now scores **17.32 ± 0.81** on held-out levels. That is **103% of the oracle** (16.77) and level with the code player (17.17).

| Pre-registered criterion | Round 4 | Round 5 | Status |
|---|---|---|---|
| Held-out mean > 13.19 | 13.19 ± 0.66 | **17.32 ± 0.81** | ✅ |
| Evasion when threatened ≥ 0.6 | 0.945 | **0.908** (996 states) | ✅ |
| Kills per 100 steps > 1.27 | 1.27 | **1.97** | ✅ |

- **Paired on the same 100 held-out levels:** +4.13 ± 0.99 (z ≈ 4.2). Round 5 is better on 73 levels, tied on 3, worse on 24.
- **Against the code player:** +0.15 ± 0.96, a tie. Round 5 wins 36 levels, ties 13 and loses 51. The code player scores more on the levels where both survive, but it dies far more often (40 deaths against 21).
- **Generalization holds:** 17.03 ± 0.77 on training levels 0–99 against 17.32 held-out.

Per the plan, round 5 becomes the core checkpoint for the Phase 5–8 redo: `checkpoints/dagger5/kev0.8b-starpilot-dagger5`. That needs Brad's approval.

## Results (held-out levels 10000–10099 unless stated; greedy, k = 2, rel coords)

| | Oracle | Code player (tier 2) | Round 5 teacher (blend D = 20, training levels) | Kev 0.8B round 4 | **Kev 0.8B round 5** |
|---|---|---|---|---|---|
| Mean score | 16.77 | 17.17 | 20.87 | 13.19 ± 0.66 | **17.32 ± 0.81** |
| % of oracle | 100% | 102% | | 79% | **103%** |
| Levels finished | 98% | 60% | 99% | 75% | **79%** |
| Mean steps | 501 | 442 | | 450 | **477** |
| Evasion when threatened (≥ 0.6) | 0.874 | 0.62 | 0.78 | 0.945 | **0.908** |
| Evasion when merely near (Gate 4 bar ≤ 0.4) | 0.233 | 0.50 | | 0.372 | **0.558** ⚠ |
| Bolt deaths per 1,000 steps | 0.0 | 0.77 | | 0.29 | **0.34** |
| Pursuit rate | 0.11 | 0.19 | | 0.265 | **0.30** |
| Fire when lined up | 0.35 | 0.76 | 0.62 | 0.349 | **0.64** |
| Kills per 100 steps | | 2.53 | 2.01 | 1.27 | **1.97** |
| Overall fire rate | 0.55 | 0.16 | 0.12 | 0.274 | **0.122** |
| Training levels 0–99: score | | | | 13.32 ± 0.61 | **17.03 ± 0.77** |

**Deaths on held-out levels:**

| | Round 4 | Round 5 |
|---|---|---|
| Bolts | 13 | **16** |
| Rams (enemy ships) | 9 | **5** |
| Meteors | 3 | **0** |
| Total | 25 | **21** |

## Screen bands (`eval/screen_bands.py`; share of decisions / share of deaths per quarter of the 16 × 16 screen)

| x quarter (ship flies right) | 0–4 | 4–8 | 8–12 | 12–16 |
|---|---|---|---|---|
| Time, round 4 | 0.32 | 0.45 | 0.17 | 0.06 |
| Time, round 5 | 0.18 | **0.73** | 0.08 | **0.01** |
| Deaths, round 5 (21) | 0.43 | 0.48 | 0.10 | 0.00 |

| y quarter | 0–4 | 4–8 | 8–12 | 12–16 |
|---|---|---|---|---|
| Time, round 4 | 0.27 | 0.17 | 0.20 | 0.36 |
| Time, round 5 | **0.10** | **0.37** | **0.42** | **0.11** |
| Deaths, round 5 (21) | 0.14 | 0.38 | 0.38 | 0.10 |

- **It holds a home position.** 73% of decisions are in the second x quarter, and 79% are in the middle half of the screen vertically (round 4: 37%). That is the code player's home pull, now coming through strongly.
- It almost never goes to the far right (1% of time, no deaths there).

## How the style changed

- **It aims like the code player.** Fire when lined up nearly doubled (0.35 → 0.64), and the overall fire rate halved again (0.27 → 0.12). Kills per 100 steps rose 55% (1.27 → 1.97). On training levels it gets 1.83, 91% of its teacher's 2.01. The aimed-shot weighting (×3 on 4,303 states) and the D = 20 teacher worked as intended.
- **The score gain is kills and survival together.** It finishes more levels (75% → 79%) and lives longer (450 → 477 steps), so it has more time to kill.
- **Rams and meteors fell (12 → 5); bolt deaths rose a little (13 → 16).** Holding a home position on the middle line puts the ship in more bolt lines. That is a known cost of the code player's style: it dies to bolts 0.77 per 1,000 steps, and round 5 is at 0.34.
- **It is jumpier.** ⚠ Evasion when merely near rose from 0.37 to **0.56**. That is above the original Gate 4 bar (≤ 0.4), though not a round 5 criterion.
  - The teacher causes it: the code player's own figure is 0.50, and the D = 20 blend lets most of its moves through.
  - "Near" is still measured on bolts only, while the fear label now covers ships and meteors. Some of these "false alarms" are the code player's habit of stepping away from any nearby bolt.
  - **Why it matters for Phase 6:** fear vs calm is the contrast the steering work needs. A model that already dodges at 0.56 when only near has a smaller calm baseline, so a fear edit will have less room to show. Phase 6 should measure it with the collision-course scope, as planned.

## Training and provenance

| Item | Value |
|---|---|
| Config | `configs/dagger5-kev0.8b.yaml` (commit `a1c1b7d`, recorded in the eval meta) |
| Data | `runs/dagger5/bc/train.jsonl`, 176,179 records, sha256 `75aff5be9d69c521…` (verified on the pod) |
| Teacher | Blend, D = 20 (oracle as a safety veto). 60.4% of training targets are the code player's action |
| Weighting | Critical states ×3 (17,298); collision course ×3 (10,203); **aimed shots ×3 (4,303, new)**; regret ≥ 5 ×2; calm 5% kept; bolt-only 10% kept; hopeless states dropped |
| New states | Round 4 played training levels 100–474 greedy (83,498 states) and 0–474 sampled (88,530). Oracle-relabelled with 0 mismatches |
| Training | From the round 4 adapter: 1 epoch, 22,023 steps, lr 5e-5, batch 8, LoRA 16, seed 0, rc 0. 0.135 s/record, 6.7 h (07:55–14:37 UTC). Final loss about 1.5–1.8 |
| Merge | `checkpoints/dagger5/kev0.8b-starpilot-dagger5`, weights sha256 `a31795d072fa9d07…`, file sha256 identical on the pod and the laptop. Parity vs adapter on 256 dev states: argmax agreement 0.996, mean \|Δp\| 0.0007, max 0.016 |
| Eval | Laptop (RTX 5070), Procgen fork `fc8be6a6…`. About 15 minutes per 100 levels. Metrics and paired tests: `reports/run1/dagger5_gate4_metrics.json`; screen bands: `reports/run1/dagger5_screen_bands.json` |

## Cost

| | Forecast | Actual |
|---|---|---|
| Training on pod `os1vtslye4z1bd` | ≈ 6 h + 30 min setup, ≈ $4 | **7.0 h of uptime at $0.59/h ≈ $4.13** (6.7 h training, merge, copy-back). Pod stopped at 14:44 UTC, confirmed `EXITED` |
| Teacher test, play, labelling, evaluation | laptop, $0 | laptop, $0 |

- **Project total:** about $102 (last billing read) + $4.1 ≈ **$106 of the $130 ceiling**, leaving about $24 for the Phase 5–8 redo.
- **Pod `os1vtslye4z1bd` is stopped, not deleted.** Its 150 GB volume still bills storage. Everything from round 5 is on the laptop.

## Surprises

1. **The gain is three times round 4's** (+4.1 against +1.8), and the model now matches the code player and passes the oracle. I expected a smaller step, because kills per 100 for the teacher rose only from 1.88 to 2.01. The model learned the teacher's aim much better than round 4 did. On training levels it reaches 91% of its teacher's kill rate (1.83 vs 2.01); round 4 reached 65%.
2. **The model passes its oracle while still dying in 21 games.** The oracle plays safe and kills little; round 5 finishes fewer levels than the oracle (79% vs 98%) but kills far more.
3. **Evasion when merely near rose to 0.56,** above the original Gate 4 bar. See "How the style changed".
4. **Round 5 and the code player tie on average but differ a lot level by level** (51 losses, 36 wins, 13 ties). Round 5 survives more; the code player scores more when both survive.

## Decisions needed

1. **Accept round 5 as the new core checkpoint.** Recommended: it passes all three pre-registered criteria by wide margins.
2. **Evasion when merely near (0.56).** Options:
   - accept it as the code player's style and measure fear with the collision-course scope in Phase 6 (recommended);
   - or hold round 4 (0.37) as the steering checkpoint.
3. **Phase 5–8 redo** on the accepted checkpoint, after amending and committing `tests/causal_tests.yaml` (fear = collision course). I will bring a cost estimate against the remaining ≈ $24 before any pod is created.
4. **Pod `os1vtslye4z1bd`:** delete it to stop its storage charge, or keep it for the Phase 5–8 redo.
5. **Talk deck and demo:** slide 3's 0.8B bar can move from 11.4 to 17.3. Round 5 could join the demo line-up as "trained".

## Decision (Brad, 2026-12-06)

- **Round 5 accepted** as the core checkpoint: `checkpoints/dagger5/kev0.8b-starpilot-dagger5`.
- **Jumpiness accepted** (evasion when merely near 0.56). Phase 6 measures fear with the collision-course scope.
- **Pod `os1vtslye4z1bd` kept** (stopped) for the Phase 5–8 redo.
- **Slide 3 updated:** Kev 0.8B 17.3 at the top. The headline and lesson three now say the script became the teacher, and the 0.8B matched it (deck version 7).
- **Next:** cost estimate for the Phase 5–8 redo.
