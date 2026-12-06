# Run 1 · Phase 4 — Kev 0.8B DAgger round 4 · result

Date: 2026-12-06. Plan, committed before any training: `reports/run1/dagger4-plan.md`.

**Verdict: round 4 is an improvement under the pre-registered rule.** Kev 0.8B now scores **13.19 ± 0.66** on held-out levels, **79% of the oracle**. Round 3 scored 11.39 ± 0.71.
- The rule: held-out mean above 11.39 and evasion when threatened ≥ 0.6. Both hold, at 13.19 and 0.945.
- **Paired on the same 100 levels:** +1.80 ± 0.93 (z = 1.9). Round 4 is better on 52 levels, tied on 9, worse on 39.
- **Deaths fell by 39%,** from 41 to 25. Bolt deaths fell from 23 to 13 and rams from 14 to 9.
- Round 4 also clears the original 70% Gate 4 bar (11.74), which round 3 missed.

Per the plan, the next steps are:
1. Amend `tests/causal_tests.yaml` (fear scope = collision course) and commit it.
2. Redo Phases 5–8 on this checkpoint.

Both wait for Brad's go.

## Results (held-out levels 10000–10099 unless stated; greedy, k = 2, rel coords)

| | Oracle | Code player (tier 2) | Kev 0.8B round 3 | **Kev 0.8B round 4** | Nimble 9B |
|---|---|---|---|---|---|
| Mean score | 16.77 | 17.17 | 11.39 ± 0.71 | **13.19 ± 0.66** | 9.78 ± 0.75 |
| % of oracle | 100% | 102% | 68% | **79%** | 58% |
| Levels finished | 98% | | 59% | **75%** | 56% |
| Mean steps | 501 | | 425 | **450** | 411 |
| Evasion when threatened (≥ 0.6) | 0.874 | | 0.918 | **0.945** | 0.928 |
| Evasion when merely near (≤ 0.4) | 0.233 | | 0.218 | **0.372** | 0.246 |
| Bolt deaths per 1,000 steps | 0.0 | | 0.54 | **0.29** | 0.58 |
| Pursuit rate | 0.11 | | 0.158 | **0.265** | 0.157 |
| Fire when aligned | 0.35 | | 0.403 | **0.349** | 0.307 |
| Kills per 100 steps | | | 1.29 | **1.27** | 1.02 |
| Overall fire rate | 0.55 | 0.31 (blend teacher) | 0.531 | **0.274** | 0.469 |
| Training levels 0–99: score | | | 11.54 | **13.32 ± 0.61** | 10.24 |

**Deaths on held-out levels:**

| | Round 3 | Round 4 |
|---|---|---|
| Bolts | 23 | **13** |
| Rams (enemy ships) | 14 | **9** |
| Meteors | 4 | **3** |
| Total | 41 | **25** |

**Against the code player:** round 4 beats it on 34 of 100 held-out levels. The code player still leads on average, 17.17 vs 13.19.

## Screen bands (`eval/screen_bands.py`; share of decisions / share of deaths per quarter of the 16 × 16 screen)

| x quarter (ship flies right) | 0–4 | 4–8 | 8–12 | 12–16 |
|---|---|---|---|---|
| Time, round 3 | 0.34 | 0.29 | 0.25 | 0.12 |
| Time, round 4 | 0.32 | **0.45** | 0.17 | **0.06** |
| Deaths, round 3 | 0.49 | 0.10 | 0.15 | 0.27 |
| Deaths, round 4 | 0.36 | 0.48 | 0.04 | 0.12 |

| y quarter | 0–4 | 4–8 | 8–12 | 12–16 |
|---|---|---|---|---|
| Time, round 3 | 0.41 | 0.12 | 0.10 | 0.37 |
| Time, round 4 | **0.27** | **0.17** | **0.20** | 0.36 |
| Deaths, round 3 | 0.37 | 0.10 | 0.05 | 0.49 |
| Deaths, round 4 | 0.36 | 0.16 | 0.08 | 0.40 |

Death shares are over 41 deaths (round 3) and 25 deaths (round 4). Each 4% is one death.

- **Less edge-hugging.** Time in the middle two y bands rose from 22% to 37%.
- **Fewer trips to the far right.** Time in the right quarter fell from 12% to 6%, where round 3 lost 11 of its 41 games.
- These are the code player's habits, coming through the blended teacher: a pull toward home and staying out of the right edge.

## How the style changed

- **It picked up the code player's economy of fire.** The fire rate halved (0.53 → 0.27), yet kills per 100 steps held (1.29 → 1.27). Most of round 3's shots were wasted.
- **It hunts more.** Pursuit rate rose from 0.16 to 0.27: it steers toward engageable enemies more often.
- **It is jumpier.** Evasion when merely near rose from 0.22 to 0.37. That still passes the ≤ 0.4 bar on held-out levels, but it is close; training levels show 0.40. This is the expected cost of the new collision label:
  - fear now covers enemy ships and meteors, not only bolts;
  - "near" is still measured on bolts only;
  - so some of these "false alarms" are dodges of a ship or meteor on a collision course.
  - Phase 6 should measure fear with the collision-course scope.
- **Generalization holds:** 13.32 on training levels vs 13.19 held-out.

## Training and provenance

| Item | Value |
|---|---|
| Config | `configs/dagger4-kev0.8b.yaml` (commit `c9bdfb5`) |
| Data | `runs/dagger4/bc/train.jsonl`, 155,984 records, sha256 `6ddf7dd0…` (verified on the pod); dev `fc62624a…` |
| Teacher | Blend, D = 0.5. 22.7% of training targets are the code player's action |
| Weighting | Critical states ×3 (18,040); collision course ×3 (8,947); regret ≥ 5 ×2 (+1,915); calm states 5% kept; bolt-only states 10% kept; hopeless states dropped (1,800) |
| New states | DAgger 3 rel played training levels 100–474 (greedy) and 0–474 (sampled): 76,874 + 79,027 states. Oracle-relabelled with 0 mismatches |
| Training | From the DAgger 3 rel adapter: 1 epoch, 19,498 steps, lr 5e-5, batch 8, LoRA 16, seed 0, rc 0. 0.136 s/record, 5.9 h. Final loss about 1.6–1.9 |
| Merge | `checkpoints/dagger4/kev0.8b-starpilot-dagger4`, weights sha256 `161c877f…`, identical on the pod and the laptop. Parity vs adapter on 256 dev states: argmax agreement 0.992, mean \|Δp\| 0.0008, max 0.016 |
| Eval | On the laptop (RTX 5070), Procgen fork `fc8be6a6…`. Metrics in `reports/run1/dagger4_gate4_metrics.json`; screen bands in `reports/run1/dagger4_screen_bands.json` |

## Cost

| | Forecast | Actual |
|---|---|---|
| Training on pod `os1vtslye4z1bd` | ≈ 6.5 h, ≈ $4 | **≈ 6.1 h, ≈ $3.60.** The pod was up 11.0 h (≈ $6.50) in all, and about 4.9 h of that was the Nimble eval |
| Play, labelling, teacher test, evaluation | laptop, $0 | laptop, $0 |

- **Account billing (RunPod billing read, last 12 days):** $102.12. This includes days before StarChaser started and storage from other volumes, so the project's own share is somewhat lower.
- **Ceiling:** $115. That leaves about $13 for the Phase 5–8 redo before the ceiling needs to be raised.
- **Pod `os1vtslye4z1bd` is stopped, not deleted.** Its 150 GB volume still bills. Everything needed is on the laptop, including the Nimble adapter.

## Surprises

1. **The blend teacher's style transferred almost exactly.** The model's fire rate (0.27) is right at the teacher's (0.31), with kills unchanged.
2. **Ram deaths fell less than bolt deaths:** 36% fewer rams against 43% fewer bolt deaths. The collision label is new, and rams were a minority of training states (8,947 collision-course rows).
3. **Training was faster than forecast** (0.136 vs 0.156 s per record), so the round cost less.

## Decisions needed

1. **Accept round 4 as the new core checkpoint.**
2. **Delete pod `os1vtslye4z1bd`** to stop its storage charge. Recommended: nothing on it is needed now.
3. **Phase 5–8 redo on round 4.**
   - Order: amend and commit `tests/causal_tests.yaml` (fear = collision course) first, then Phases 5–8.
   - The 0.8B phases ran on the laptop and an A40 before. With about $13 left under the ceiling, the redo should be budgeted before it starts. I will bring a cost estimate before any pod is created.
4. **Talk demo.** The demo still uses the DAgger 3 rel checkpoint and its fear edit. Switching to round 4 needs the Phase 5–8 redo first (the fear edit is built per checkpoint). The plain round 4 model could join the line-up now as "trained".
5. **Another round?** Round 4 added 1.8 points.
   - A round 5 (the round 4 model plays, the oracle relabels, train again) would cost another ≈ $4.
   - The remaining gap to the code player (17.17) is mostly survival: 25 deaths against the oracle's 2.

## Decision (Brad, 2026-12-06)

- **Round 4 accepted** as the core checkpoint: `checkpoints/dagger4/kev0.8b-starpilot-dagger4`.
