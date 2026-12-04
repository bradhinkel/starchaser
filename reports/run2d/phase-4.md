# Run 2 · Phase 4 — Kev 9B on the DAgger route · Gate 4

Date: 2026-12-04. A40 secure, CA-MTL-1, $0.59/hr, pod `4df8udrzei6m03`. The pod has been **stopped** (status EXITED); only its 120 GB volume still bills.

**Verdict: Gate 4 misses its score bar by about half a standard error.** Kev 9B plays competently: it finishes 39% of held-out levels and dodges 89% of threatening bolts. But it scores **7.99 ± 0.69** on held-out levels, which is **48% of the oracle** against a bar of 50% (8.4). Both evasion criteria pass, though the near-miss one only narrowly (0.38 against ≤ 0.4).

**Kev 9B plays worse than Kev 0.8B** (11.39 ± 0.71, 68% of the oracle). The difference is 3.4 points, about 3.4 standard errors of the difference. The two models were not trained the same way (see "Why the 9B trails"), so this is not a clean comparison of size.

## Gate 4

| Criterion | Result | Status |
|---|---|---|
| Held-out score ≥ 50% of the oracle (≥ 8.4; oracle 16.77) | **7.99 ± 0.69 (47.6%)** | ❌ by 0.41, within one standard error |
| Evasion when threatened ≥ 0.6 | **0.892** (418 states) | ✅ |
| Evasion when merely near ≤ 0.4 | **0.382** (560 states) | ✅ (narrowly) |
| Generalisation reported | Training levels 0–99: 8.25 ± 0.67; held-out: 7.99. No gap | ✅ reported |

## Kev 9B vs Kev 0.8B (same evaluation: 100 levels each, greedy, k = 2, rel coords)

| Held-out | Oracle | Kev 0.8B DAgger 3 rel | **Kev 9B (Run 2d)** |
|---|---|---|---|
| Mean score | 16.77 | 11.39 ± 0.71 | **7.99 ± 0.69** |
| % of oracle | 100% | 68% | **48%** |
| Levels finished | 98% | 59% | **39%** |
| Mean steps | 501 | 425 | **372** |
| Evasion when threatened | 0.874 | 0.918 | **0.892** |
| Evasion when merely near | 0.233 | 0.218 | **0.382** |
| Bolt deaths per 1,000 steps | 0.0 | 0.54 | **0.99** |
| Pursuit rate | 0.11 | 0.158 | **0.155** |
| Fire when aligned | 0.35 | 0.403 | **0.311** |
| Kills per 100 steps | | 1.29 | **1.10** |
| Overall fire rate | 0.55 | 0.531 | **0.458** |
| Training levels 0–99: score | | 11.54 ± 0.70 | **8.25 ± 0.67** |

Playing style:
- **The 9B is jumpier.** It evades near misses that wouldn't hit it 38% of the time, against 22% for the 0.8B and 23% for the oracle. It still dies to bolts nearly twice as often, so the extra dodging is not making it safer.
- **The 9B is less trigger-happy.** It fires less overall (0.46 vs 0.53) and when a target is lined up (0.31 vs 0.40), and it pursues at the same rate.
- **Fear and aggression should still show up in the 9B.** Both axes are present, and threat evasion of 0.89 gives Phase 6 a fear signal to find.
- **Near-miss sample size differs.** The 9B met 560 near-miss states against the 0.8B's 1,457. Shorter games and a different path through the level change which states it meets.

## Why the 9B trails (interpretation)

The plan chose a lean recipe, and these differences come from that choice, not from model size:

1. **Half the data and no earlier rounds.**
   - The 9B saw 64k records once, starting from plain Kev 9B.
   - The 0.8B saw all 126,746 records, starting from its DAgger 2 adapter, which had already been through two rounds of training.
2. **The data shows the 0.8B's mistakes, not the 9B's.**
   - The DAgger 3 states are states the 0.8B visited, relabelled by the oracle.
   - A 9B DAgger round would teach the 9B to recover from the states *it* gets into.
   - This was the step that took the 0.8B from 41% to 68%.
3. **Still learning when training stopped.** Training loss (mean over the first / middle / last 10% of steps) was 2.27 / 2.05 / 1.93, still falling at the end. One epoch over 64k was not enough to converge.

None of these was tested separately. Run 1's Phase 4 showed that size is not the bottleneck on the plain-BC data (9B = 0.8B to within 0.01). This run doesn't contradict that.

## Provenance

| Item | Value |
|---|---|
| Config | `configs/run2d-kev9b.yaml` (commit `c2ef0ed`) |
| Base | `Qwen/Qwen3.5-9B-Base` revision `68c46c4b…`, init from `jaredpalmer/kev-9b` |
| Data | `runs/run2d/bc/train64k.jsonl`, sha256 `f6a1fe6c1edd40ef…` (verified on the pod) |
| Training | 8,000 steps, 1 epoch, seed 0, rc 0, 0.873 s/record, 15.6 h wall clock |
| Merge | `checkpoints/run2d/kev9b-starpilot` (on the pod volume only), weights sha256 `4c8d0d45…`. Parity vs adapter on 256 dev states: argmax agreement 0.980, mean \|Δp\| 0.0008, max 0.012 |
| Eval | held-out 10000–10099, training levels 0–99, greedy, k = 2, Procgen fork `fc8be6a6…`. The meta JSON shows `git: unknown`, because the pod had no `.git`. The code was at our commit `c2ef0ed`, written to `/workspace/starchaser/GIT_SHA` |
| On the laptop | adapter `runs/run2d/bc-kev9b/` (193 MB), parquets, logs. Small files are in `reports/run2d/` |

The fatal-choice rate (oracle-checked) was not computed for this report. It needs an oracle rollout on CPU; I can add it if wanted.

## Cost

| | Forecast (`run2-plan.md`) | Actual |
|---|---|---|
| GPU hours | 15 h | **17.3 h** (pod up 13:02 Dec 3 → stopped ≈ 06:19 Dec 4) |
| Spend | $8.90 | **≈ $10.20** plus volume storage while stopped |

What took longer:
- **Training was 19% slower than forecast** (0.873 vs 0.736 s per record), because rel states are longer.
- **Play ran at 4.3–4.4 decisions per second** per game runner, about 8.8 per second for the two in parallel, against the 12.7 forecast.
  - The log shows `causal_conv1d` falling back to its slow reference PyTorch implementation. Installing the compiled kernel on the pod is the likely fix.
  - If play speed stays at 8.8 per second, Phase 7 grows from about 25 h to about 36 h (≈ +$6.50).

**Spend to date:** StarChaser ≈ $26 before Run 2, plus $10.20 now, ≈ **$36**.

## Surprises

1. **The 9B with the DAgger data is a competent player** (48%, up from 6% with plain BC in the first Run 2). The DAgger data, not the model size, made the difference.
2. **A bigger model is jumpier, not calmer.** The near-miss false-alarm rate is 0.38, against 0.22 for the 0.8B.
3. **Play is slower than forecast** (see Cost). The likely cause is the missing `causal_conv1d` kernel.
4. **Intermittent SSH.** A few connection attempts returned "Network is unreachable" from the laptop. Retrying worked; no data was lost.

## Decisions needed

1. **Accept Gate 4 at 48% (within one standard error of 50%) and start Phase 5 on this 9B.**
   - It plays well enough to show fear, and evasion passes.
   - The demo would show a 9B that plays worse than the 0.8B. That is an honest story about data and recipe, but a weaker "bigger is better" pitch.
2. **One 9B DAgger round first** (recommended if the 0.8B vs 9B comparison matters for the demo).
   - The 9B plays the training levels; the oracle relabels those states; training continues from this adapter on the new states plus a replay sample.
   - Estimate: about 15–20 A40 hours, ≈ **$9–12**. Train on about 60k records, about 15 h at 0.873 s; add play and relabelling, plus the `causal_conv1d` fix.
   - Revised Run 2 forecast with that round: ≈ $55, project ≈ $91. That is close to the $100 limit, so Phase 7 would keep its lean shape.
3. **Pod volume.** Keep the stopped pod's 120 GB volume (it holds the merged 9B, the environments and the HF cache, and saves about 20 minutes of setup) or terminate it and re-create. I recommend keeping it while Run 2 continues.
