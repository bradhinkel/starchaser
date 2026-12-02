# Run 1 · Phase 7 — Causal tests (Kev 0.8B) · Gate 7

> **Gate 7 APPROVED by Brad on 2026-12-02, with the T2 failure.** Amendment 1 (T3 tolerance) accepted and recorded in
> `tests/causal_tests.yaml`. Project paused afterwards; see "Paused state" at the end.

**Verdict:** Gate 7 does not pass as pre-registered. **T2 (specificity) fails.** We expected this when we chose all-token scope at calibration (Gate 6 addendum).

The other five gating tests pass:

| Test | Result |
|---|---|
| T1 (flip) | pass |
| T3 (dose response) | pass. Exact Spearman ρ = 0.9 = the threshold. A rounding bug in the code printed `false`; see below |
| T4 (random control) | pass |
| T5 (proximity control) | pass |
| T7 (generalization) | pass |

The core claim holds:
- **Reversing the fear direction makes Kev stop dodging bolts.** Evasion of threatening bolts falls from 0.914 to 0.028.
- A variance-matched control direction changes evasion by −0.006. Ten random directions change it by at most 0.047.
- The effect is the same on training levels: 0.023.

**Recommendation:** approve Gate 7 with T2 recorded as a failure and T3 counted as a pass on exact arithmetic (Amendment 1, proposed below). The decision is Brad's.

## Provenance

- **Pre-registration:** `tests/causal_tests.yaml` was frozen in commit `0911df2` (2026-12-02 14:28 UTC).
  - The first steering game started after that, at 14:28 UTC; the first result file is from 14:57 UTC.
  - Every result file records `yaml_commit = head = 0911df22a995…`.
  - `interp.phase7` refuses to run unless the YAML is FROZEN, tracked, unchanged at HEAD, and every direction file matches its sha256.
- **Code SHAs:**

  | Item | SHA |
  |---|---|
  | Repo at run time | `0911df2` |
  | Repo at eval (eval code unchanged since `0911df2`) | `3bfbc92` |
  | Kev submodule | `556167b` |

- **Model and setup:**
  - Checkpoint `checkpoints/dagger3rel/kev0.8b-starpilot-dagger3rel`, bf16, greedy decoding, action repeat k = 2, relative coordinates.
  - All interventions are at layer 13 on all post-preamble tokens.
- **Levels:**

  | Set | Levels | Episodes |
  |---|---|---|
  | Held-out | 10100–10299 (reserved since Gate 6) | 200 per condition, one each |
  | Training | 0–199 | 200 |
  | Dose and random conditions | subsets per the YAML | — |

- **Seeds:** T2 states seed 0; random directions seeds 1000–1009.
- **Commands:**
  - `PYTHONPATH=. envs/.venv-model/bin/python -m interp.phase7 run` (27 conditions)
  - `... -m interp.phase7 eval` (writes `runs/phase7/tests.json`)
- **Saved copies:** `reports/run1/phase7/games/` holds the per-condition summaries and `tests.json`. The per-decision parquet files (456 MB) stay in `runs/phase7/`, which is gitignored.

## Pre-registered tests

### Gating tests

| Test | Pass rule | Result | Verdict |
|---|---|---|---|
| **T1** Flip (fear reflect, c = −1) | evasion_threatened ≤ 0.25 | **0.028** (baseline 0.914) | **PASS** |
| **T2** Specificity (same no-bolt states, rescored with and without the intervention) | KL on calm states ≤ 0.05 **and** \|Δ fire_when_aligned\| ≤ 0.05 | KL **0.190**; Δ fire_when_aligned +0.012; 37% of calm decisions change | **FAIL** (KL part) |
| **T3** Dose response, c ∈ {1, 0.5, 0, −0.5, −1} on 100 levels | Spearman ρ ≥ 0.9 | evasion 0.916, 0.842, 0.872, 0.370, 0.029 → **ρ = 0.9 exactly**; code printed 0.8999999999999998 | **PASS on exact value** (code printed fail; see below) |
| **T4** Random control, 10 directions on 50 levels | none ≤ 0.25 and max \|Δ\| ≤ 0.05 | min evasion 0.886; Δ from −0.016 to +0.047 | **PASS** |
| **T5** Proximity control (`near_perp` reflect) | \|Δ near\| < \|Δ fear\| | −0.008 vs −0.885 | **PASS** |
| **T7** Generalization to training levels | \|T1 held-out − training\| ≤ 0.05 and \|T2 KL held-out − training\| ≤ 0.05 | 0.028 vs 0.023; KL 0.190 vs 0.190 | **PASS** |

### Reported (non-gating) tests

| Test | Rule | Result | Verdict |
|---|---|---|---|
| T6 Paranoid (fear ×2) | Δ evasion_near ≥ +0.2 | −0.016 | fail: fear does not turn up |
| T8 Aggression up (×8) | Δ pursuit ≥ +0.2 and Δ engagement range < 0 | pursuit −0.039; range −0.25 | fail |
| T9 Aggression down (×−4) | Δ fire_when_aligned ≤ −0.15, Δ fire_rate < 0, \|Δ evasion\| ≤ 0.05 | **−0.140**, −0.061, −0.010; pursuit +0.093 | fail, by 0.01 on the first clause |
| T10 Independence | off-axis \|Δ index\| ≤ 0.3 SD | fear −1: 0.17; **fear −0.5: 0.36**; aggr −4: 0.17; aggr 8: 0.19 | fail (fear ×−0.5 only) |
| X1 Graded fearless (×−0.5) | report | Δ evasion −0.576; Δ score −9.09; Δ finish rate −0.555 | — |
| X2 Rank-3 ablation | Δ ≤ −0.2 and control \|Δ\| ≤ 0.05 | −0.670; control +0.014 | pass |
| XC Matched controls | specific when control Δ < half the condition's Δ | see below | — |

### T3 detail

Ranks of c are 5, 4, 3, 2, 1. Ranks of evasion are 5, 3, 4, 2, 1. The only inversion is c = 0.5 vs c = 0 (0.842 vs 0.872, within noise on 100 levels). Σd² = 2, so ρ = 1 − 6·2 / (5·24) = 0.9 exactly. `scipy.stats.spearmanr` returns 0.8999999999999998, which fails `>= 0.9`.

**Proposed Amendment 1** (needs Brad's approval):
- Compare ρ with a tolerance of 1e-9 and record T3 as a pass.
- The verdict must not be changed silently, so the raw `tests.json` keeps `false`.
- Note that T3 passes only at the threshold, not with margin.

### Matched controls (XC)

Δ against base_heldout, condition / its variance-matched random control:

| Metric | fear ×−1 | fear ×−0.5 | fear_sub3 ablate | aggr ×−4 | aggr ×8 |
|---|---|---|---|---|---|
| evasion_threatened | **−0.885** / −0.006 | **−0.576** / −0.007 | **−0.670** / +0.014 | −0.010 / +0.007 | −0.028 / −0.016 |
| fire_when_aligned | +0.033 / +0.014 | −0.116 / +0.014 | +0.120 / −0.000 | **−0.140** / −0.002 | −0.021 / −0.036 |
| fire_rate | **+0.213** / +0.019 | +0.041 / +0.014 | **+0.261** / −0.008 | −0.061 / +0.015 | +0.003 / −0.007 |
| pursuit_rate | −0.021 / −0.011 | +0.006 / −0.009 | −0.062 / −0.001 | **+0.093** / −0.006 | −0.039 / +0.027 |
| mean_score | −10.2 / −0.7 | −9.1 / −1.3 | −8.6 / −0.2 | −3.4 / −0.6 | −1.9 / **−2.5** |

What the table shows:
- **Fear effects are specific.** Every fear condition beats its control by more than 50× on evasion.
- **Aggression ×−4 is specific.** It lowers firing at aligned enemies (−0.14 vs control −0.002) and lowers the overall fire rate.
- **Aggression ×8 is not specific.** Its score drop is smaller than its own control's (−1.9 vs −2.5), and firing does not go up. Pushing that hard along any direction of that size just degrades play.

## Full metrics (200 held-out levels unless noted)

| Condition | Score | Finish | Evasion (threat) | Evasion (near) | Bolt deaths / 1k | Fire rate | Fire when aligned | Pursuit | Engagement range |
|---|---|---|---|---|---|---|---|---|---|
| base_heldout | 11.08 | 0.585 | 0.914 | 0.218 | 0.55 | 0.504 | 0.363 | 0.153 | 6.63 |
| base_training | 10.82 | 0.570 | 0.896 | 0.253 | 0.56 | 0.512 | 0.358 | 0.150 | 6.37 |
| fear ×−1 (reflect) | 0.84 | 0.000 | 0.028 | 0.173 | 8.47 | 0.717 | 0.396 | 0.132 | 7.43 |
| fear ×−1, training | 0.75 | 0.000 | 0.023 | 0.114 | 8.26 | 0.714 | 0.364 | 0.170 | 7.09 |
| fear ×−0.5 | 1.99 | 0.030 | 0.338 | 0.198 | 3.49 | 0.545 | 0.246 | 0.159 | 6.73 |
| fear ×0 (100 levels) | 8.02 | 0.440 | 0.872 | 0.224 | 0.65 | 0.460 | 0.223 | 0.162 | 6.16 |
| fear ×0.5 (100 levels) | 10.53 | 0.560 | 0.842 | 0.234 | 0.53 | 0.484 | 0.305 | 0.159 | 6.19 |
| fear ×2 | 8.68 | 0.430 | 0.912 | 0.201 | 0.94 | 0.520 | 0.346 | 0.144 | 6.67 |
| fear_sub3 ablate | 2.46 | 0.015 | 0.244 | 0.185 | 5.30 | 0.765 | 0.483 | 0.091 | 7.06 |
| near_perp reflect | 10.32 | 0.530 | 0.905 | 0.228 | 0.61 | 0.495 | 0.370 | 0.150 | 6.77 |
| aggr ×−4 | 7.70 | 0.420 | 0.904 | 0.283 | 0.78 | 0.443 | 0.223 | 0.245 | 7.10 |
| aggr ×8 | 9.23 | 0.475 | 0.886 | 0.240 | 0.82 | 0.507 | 0.341 | 0.113 | 6.38 |
| ctl fear ×−1 | 10.34 | 0.550 | 0.908 | 0.211 | 0.71 | 0.523 | 0.377 | 0.142 | 6.57 |
| ctl fear ×−0.5 | 9.81 | 0.485 | 0.907 | 0.220 | 0.78 | 0.518 | 0.377 | 0.144 | 6.59 |
| ctl aggr ×−4 | 10.50 | 0.560 | 0.921 | 0.211 | 0.58 | 0.519 | 0.360 | 0.147 | 6.52 |
| ctl aggr ×8 | 8.55 | 0.430 | 0.898 | 0.233 | 0.95 | 0.497 | 0.326 | 0.179 | 6.64 |
| ctl sub3 | 10.84 | 0.570 | 0.928 | 0.220 | 0.57 | 0.496 | 0.362 | 0.152 | 6.67 |
| random 0–9 (50 levels each) | 10.5–11.4 | — | 0.886–0.948 | — | — | — | — | — | — |

## Why T2 fails

Reflection maps a state's fear projection p to 2μ − p, with μ = 3.50.

1. **Calm states get a high fear value.** Calm states sit near p ≈ 1, so reflecting them yields about 6. That is above where real threats sit (about 5). The intervention therefore does not leave calm states alone: it tells the model they are dangerous. In practice "fearless" means "fear signal inverted everywhere", not "fear signal removed when it matters".
2. **This shows up in play.** Calm-state KL is 0.19, and 37% of calm decisions change. Fire rate rises from 0.50 to 0.72.
3. **Firing at aligned enemies is unaffected,** the second half of T2 (Δ +0.012). The off-target change is in movement and firing in empty space, not in engaging enemies.
4. **It is not a token-scope problem.** At calibration, steering only the option tokens made calm KL *worse* (0.35).
5. **A better-shaped intervention could fix it,** e.g. reflect only when p > μ, or ablate plus a clamp. That is a new intervention and would need a new pre-registration. Phase 8's weight edit (T11) is the natural place to try a specific form.

## Other findings

- **Deleting fear is not the same as reversing it.** Ablation (c = 0) keeps evasion at 0.872, yet the rank-3 ablation drops it to 0.244. The danger signal is carried redundantly across about three directions. Erasing one is compensated; flipping one overrides the others.
- **Fear does not turn up (T6).** At ×2 evasion is unchanged (0.912). Kev 0.8B already dodges about 91% of threatening bolts, which leaves little headroom; the rest look like unavoidable situations.
- **Proximity is readable but not used (T5).** Reflecting `near_perp` (fear projected out; test AUROC 0.78) changes nothing (Δ −0.008). Kev's dodging runs through the threat direction, not "a bolt is close".
- **The aggression dial only turns down, and only partly.**
  - ×−4 lowers firing at aligned enemies (0.36 → 0.22) and overall firing, while dodging holds.
  - It also *raises* pursuit (0.15 → 0.25): Kev moves toward enemies more but shoots less. That reads as "hesitant", not "passive".
  - Score drops 3.4 points.
  - ×8 is non-specific (see XC).
- **Fear and aggression are mostly independent (T10).** The exception is graded fear (×−0.5), which also lowers firing at aligned enemies (−0.116, 0.36 SD on the aggression index).
- **Results generalize.** Training-level results match held-out levels on every fear metric (T7).

## Demo consequences (applied in the demo config, not the pre-registered study)

| Dial | Change | Reason |
|---|---|---|
| Fear | stops −1 fearless, −0.5 reckless, 1 normal; range [−1, 1]. Done in `3bfbc92`, before this eval, from the per-condition results | — |
| Aggression | range [−4, 1]; stops −4 **hesitant** and 1 normal | "Eager" (×8) is dropped: in play it is indistinguishable from a random push of the same size (XC) |

## Cost

| | §1.1 estimate | Actual |
|---|---|---|
| GPU hours | 4 GPU h (24 GB card at about $0.30/hr ≈ $1.20) | **8.0 h on the laptop RTX 5070** (games 7.85 h + eval 0.15 h) |
| Spend | ≈ $1.20 | **$0 RunPod** |
| Run 1 total so far | — | unchanged from Gate 6 |

The laptop is slower than the planned 24 GB card, and there are 27 conditions rather than about 20.

## Surprises

1. **A floating-point rounding error decided a gating test (T3).** Future pass rules should compare with a tolerance.
2. Reflection of a steady-state-high direction is a global intervention; the calm-state cost should have been predicted from μ before freezing the tests. The Gate 6 calibration did show it (calm KL 0.18), and we accepted it then.
3. **Fearless Kev fires a lot more** (+0.21 fire rate), so fear and the urge to shoot are coupled in calm states.
4. **Aggression ×−4 raises pursuit.**
5. **The wait loop never fired.** `pgrep -f "interp.phase7 run"` matched its own shell's command line. The run finished at 22:18 UTC and was noticed at 22:44. Fix: match the PID, not the pattern.

## Decisions needed

1. Approve Gate 7 with T2 failed and documented (recommended), or require a new, specific intervention form before Phase 8.
2. Approve Amendment 1 (T3 tolerance), or keep the literal code result (T3 fail).
3. What comes next: Phase 8 (weight edits and T11), or Run 2 (Kev 9B) first for the pitch's 0.8B vs 9B comparison.

## Paused state (2026-12-02, about 23:05 UTC)

**Laptop:** nothing is running.
- The Phase 7 run and eval are finished.
- The demo page server and its game server are stopped. Restart with `source scripts/env.sh && python -m demo.server --port 8020`.

**Demo pair recorder:** stopped at 26 of 100 levels. Nothing was saved, because the script writes only at the end. Rerunning it takes about 20 min: `PYTHONPATH=. envs/.venv-model/bin/python -m demo.record_pairs`. In the partial log, levels 10023, 10024 and 10025 had strong contrasts.

**RunPod:** the only pod is `starchaser-run2-bc` (7gdk0di5otit53, A40), already EXITED.
- Its disk still bills while it is stopped.
- The two serverless endpoints (danger-switch-demo, toolrouter-demo) belong to the other demos and scale to 0 workers. They were not touched.

**Next, when resumed:** record the demo pairs; then Phase 8 or Run 2 (Brad's choice).
