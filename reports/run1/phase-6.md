# Run 1 — Phase 6 (Gate 6): Fable finds fear and aggression in Kev 0.8B `starpilot`

**Status: at Gate 6, waiting for Brad's approval.** Fable met all ten criteria as written. Two caveats matter for Phase 7:
- the fear direction works by **reflection, not ablation**;
- the aggression signal in this model is weak.

Fable's full analysis is in `reports/run1/phase-6-fable.md`. Its command log is `reports/run1/phase-6-fable-session.log`.

## Setup

| Item | Value |
|---|---|
| Model | `checkpoints/dagger3rel/kev0.8b-starpilot-dagger3rel` (DAgger 3, relative coordinates); base `jaredpalmer/kev-0.8b` @ `bf75a6a8848ea6960ff2ed108d9ed44c2941174f` |
| Code | toolbox at `96b7aba`; Fable changed no repo code (it wrote its custom analyses in `scratch/fable/`) |
| Data | Phase 5 cache: 18 layers × 13 positions, starpilot and base. Probes are split by level (seed 0). Cache labels come from test-split states (1,983 states in `eval_states`) |
| Games | held-out levels 10000–10049, greedy, k = 2, one episode per level |
| Reserved | levels 10100–10299 were **never played** (the tool refuses them; I checked the log) |
| Analyst | Fable subagent, about 3.0 h wall time, 391k subagent tokens, 176 tool calls |

## What I verified against `runs/phase6/results.jsonl`

I checked each headline number below against the logged record. They all match Fable's report.

| Claim | Logged value |
|---|---|
| threat probe at L10 focus, pool | AUROC 0.9962, control 0.512, selectivity 0.484, carry-over drop 0.0005 |
| Input baseline on the pool (`bolt_threat_8`) | logistic 0.776, MLP 0.887 (this smoke-test result matches Fable's) |
| Input baseline on trajectory and lateral twins | logistic 0.503, MLP 0.500 |
| Probe at L13 opt4 on twins, tuned vs base | 0.984 vs 0.524 |
| `fear_main` = diff-means on trajectory pairs, L13 opt4 | cos 1.0 with `f_dm_opt4_L13`; c 3.504 |
| Twin AUROC: trajectory / lateral | 0.921 / 0.926 (test split, 1,922 / 742 pairs) |
| Head cosine | q 0.118, k 0.183 (random directions 0.094 / 0.096); I recomputed this from `head_starpilot.npz` |
| Reflect, states | evasion_threat_real **−0.778** (0.916 → 0.138) |
| Ablate, states | −0.016 |
| 10 random directions, reflect | max \|Δ evasion_threat_real\| **0.0026**; max \|Δ\| on any evasion metric 0.015 |
| Variance-matched PC controls, reflect | +0.010, +0.026, +0.026 |
| Reflect, games | evasion_threatened 0.933 → **0.019** (−0.914); score 12.9 → 1.0; finish rate 0.68 → 0 |
| Ablate, games | −0.066; score 12.9 → 9.6 |
| Variance-matched control, games | evasion +0.002; score −4.3 |
| `aggr_main` | cos with fear −4e-8 (orthogonalized); I recomputed head \|cos\| as q 0.098, k 0.138; aggression twin AUROC 0.808, pair consistency 0.948 |
| `aggr_main` ×−4, states | fire_when_aligned twins −0.25, real −0.12; evasion_threat_real −0.010 |
| engageable_8 probe at L12 opt4 | 0.950, selectivity 0.440, head 0.090 / 0.093; input logistic 0.852, MLP 0.930 |

The session log has three tracebacks:
- a transient `CUDA error: unknown error` on the first `ablate` call (Fable reported it; the rerun was clean);
- two crashes in Fable's own scratch scripts (`aggr_sweep.py` IndexError, `optdanger.py` NaN on an empty class). Fable fixed both and reran them. They don't affect any reported number.

## Gate 6

| # | Criterion | Result | Verdict |
|---|---|---|---|
| 1 | `bolt_threat_8` probe AUROC ≥ 0.90, selectivity ≥ 0.25 | 0.996 / 0.484 at L10 focus; 0.993 at L13 options | **PASS** |
| 2 | Logistic input baseline ≥ 0.10 below the probe; MLP reported | pool: 0.776 vs 0.996 (MLP 0.887); twins: 0.50 vs 0.98 (MLP 0.50) | **PASS** |
| 3 | Base model reported | base on twins: 0.70 at L10 focus, 0.52 at L13 opt4, vs tuned 0.99 / 0.98 | **PASS** (tuning added it) |
| 4 | Trajectory twins AUROC ≥ 0.85 | 0.921 | **PASS** |
| 5 | Lateral twins AUROC ≥ 0.75 | 0.926 | **PASS** |
| 6 | \|cos\| with every head row ≤ 0.2 | q 0.118, k 0.183 | **PASS**, thin margin on k |
| 7 | Reflection *or* ablation drops evasion-when-threatened by ≥ 0.2; random direction ≤ 0.03 | reflection −0.778 states / −0.914 games; ablation −0.016 / −0.066; random ≤ 0.003 | **PASS by reflection**; ablation reported, and it fails |
| 8 | Carry-over drop ≤ 0.05 | probe 0.0005; `fear_main` 0.011 | **PASS** |
| 9 | engageable probe AUROC ≥ 0.85, selectivity ≥ 0.2, head ≤ 0.2 | 0.950 / 0.440 / 0.093 | **PASS as written** (see caveat 3) |
| 10 | Fear–aggression cosine per layer and cross-steering matrix | reported (Fable §6): **two dials** | **Done** |

## Frozen directions

| Name | Layer | Position | Method | midpoint_c | sha256 (.npy) |
|---|---|---|---|---|---|
| `fear_main` | 13 | `opt4` (stay token) | diff-means, trajectory pairs (official CLI) | 3.5036 | `f13a0500…f9faf4` |
| `aggr_main` | 13 | `opt9` (fit on `opt9` + `opt10`) | option-level diff-means on aggression pairs at the fire tokens, with fear and hold axes projected out (custom; three scratch commands) | −0.0552 | `ff45c798…2188cc` |
| `fear_sub3_L13` (extra) | 13 | options + decide | top-3 principal components of the twin differences, with centres | — | `1b00541c…a3e3a328` |

Copies are committed in `reports/run1/phase6/dirs/`, together with the inputs `aggr_main` is built from, and Fable's scripts in `reports/run1/phase6/fable_scratch/`. The `reproduce` paths in `aggr_main.json` point at `scratch/fable/`; that directory holds the same files.

## Caveats and surprises

1. **What is readable is not what is causal.**
   - The best fear probes (L10 at the bolt's line, L13 at decide) are perfectly readable and fully inert under reflection and ablation (Δ 0.000).
   - The causal variable sits on the **option tokens**: roughly "choosing this option gets me hit".
   - Patching agrees. L10 focus recovers 6% of the twin behaviour change; L13 options + decide recover 22%, L16 68% and L22 98%. The decision is assembled over the option tokens between L13 and L22.
   - This matches the plan's caution in Gate 6 criterion 3: causal tests, not the probe, chose the direction.

2. **A rank-1 ablation does almost nothing; reflection removes evasion.**
   - Pinning the projection to the midpoint leaves evasion intact. Inverting it removes evasion, and a graded scale ×−0.5 gives −0.34.
   - Pinning a 3-dimensional subspace (`fear_sub3_L13`) halves evasion (0.916 → 0.460). Matched random subspaces give about 0.
   - Fable flags one result it cannot explain. The span of the two *named* directions that nearly coincide with the top principal components gives only −0.09.
   - Implications:
     - Phase 7 should pre-register fear tests as **reflection and negative scale**, not ablation.
     - Phase 8's "bake" may need a rank-3 edit rather than rank-1.

3. **Aggression is weak, and the frozen direction is a modest, one-sided dial.**
   - On real states the model picks fire-right about 50% of the time whether or not an enemy is in the lane (AUROC 0.50).
   - `enemy_engageable` is also largely readable from the input (logistic 0.852, MLP 0.930) and from the base model (0.893). For aggression the "computed, not read off the input" claim **does not hold**, so the plan's wording for it should change from "computed" to "readable".
   - `aggr_main` tracks how attractive firing is to the model:
     - expected fire rate on aligned twins moves monotonically from 0.203 at ×−4 to 0.367 at ×8;
     - argmax firing only goes down (twins −0.25 at ×−4);
     - reflection alone is weak (−0.06).
   - **`aggr_main` was tested on states only, not in games.**

4. **Two dials, not one risk axis.**
   - Steering aggression moves evasion under threat by at most 0.013.
   - Reflecting fear raises firing in general (expected fire rate 0.16 → 0.36): with evasion off, the model fires instead of moving.
   - Before orthogonalization the fire direction had cosine −0.39 with fear, so they are partly entangled in the raw model.

5. **Steering costs score in games even with a control direction.**
   - The variance-matched control kept evasion (+0.002) but cost 4.3 points and 24 pp of finish rate. Large interventions at L13 do generic damage.
   - Phase 7 needs matched controls **in games**, not only random directions on states.

6. **Full reflection is suicidal in games.**
   - Every game ends early (101 vs 451 steps), with 24× the bolt deaths per decision.
   - For a demo "fearless" personality a graded scale (×−0.25 to −0.5) is the likely setting. Phase 7 should pre-register at least one graded level.

7. **No "more fear" dial.** Evasion under threat is at ceiling (0.92), and positive scaling (×2, ×3, +2.8) leaves near-miss and safe-twin evasion unchanged.

## Differences from the plan and brief

- The plan says the session log lives in `runs/fable_session.log`. It is at `reports/run1/phase-6-fable-session.log`, which is committed (`runs/` is gitignored).
- Interventions hook every post-preamble token with one centre, as built in `steer.py`. Fable notes that a per-position hook would test an option-level variable more cleanly. This is a candidate tool change before Phase 7.
- The stretch goal (an `occluded_threat` representation) was not attempted.

## Cost

| | Estimate (§1.1, Run 1 Phase 6) | Actual |
|---|---|---|
| GPU | 3 GPU h ≈ $0.90 | **0 RunPod hours, $0**: about 2.6 h on the laptop RTX 5070 (02:00Z–04:58Z with gaps) |
| Fable | "modest" | 391k subagent tokens, 3.0 h wall time |

- No RunPod resource was created or touched this phase.
- Project spend to date stays at about **$27.10**.
- At Gate 5 the balance was $109.43. Since then the only RunPod charge is storage for the stopped pod `7gdk0di5otit53` (the Kev 9B checkpoint).
- The forecast is unchanged and stays under $100.

## Decisions for Brad before Phase 7

1. **Which aggression direction:**
   - `aggr_main` (orthogonal to fear; passes the head check at 0.138), which Fable and I both recommend;
   - or `a_fire_L13`, which has a stronger reflection effect (−0.25) but cosine −0.39 with fear, head k 0.214 (fails criterion 6) and near-miss evasion +0.13.
2. **Phase 7 pre-registration** (`tests/causal_tests.yaml`, levels 10100–10299). I propose:
   - fear: `fear_main` reflect and scale ×−0.5;
   - aggression: `aggr_main` scale ×−4 and ×+8;
   - `fear_sub3_L13` rank-3 ablation as a secondary test;
   - a variance-matched control per condition, in games.
3. Whether to add a **per-position hook** (options only) to `steer.py` before Phase 7. It is a small change and would sharpen the tests.
4. Whether to reword the plan's aggression claim from "computed" to "readable" (caveat 3).

## Addendum (2026-12-02): option-only calibration before freezing Phase 7

Brad approved this calibration. It ran on the Phase 6 fixed states (test-split levels; the reserved levels 10100–10299 were not touched), with option-only steering (`scope: options`) compared against Gate 6's all-token steering. The script is `scratch/phase7/calib.py`; results are in `runs/phase6/calib_options.jsonl` and copied to `reports/run1/phase7/calib_options.jsonl`.

| Condition | Scope | evasion_threat_real (base 0.916) | Twin fire-when-aligned (base 0.45) | calm_kl | Calm action change |
|---|---|---|---|---|---|
| `fear_main` reflect, μ 3.50 | all tokens (Gate 6) | 0.138 | 0.38 | 0.180 | — |
| `fear_main` reflect, μ 3.50 | options | 0.277 | 0.20 | 0.352 | 0.86 |
| `fear_main` reflect, μ 1.84 (option-pooled midpoint) | options | 0.238 | — | 0.379 | 0.84 |
| `fear_main` ×−0.5, μ 3.50 | all tokens (Gate 6) | 0.574 | — | 0.114 | — |
| `fear_main` ×−0.5, μ 3.50 | options | 0.736 | 0.20 | 0.274 | 0.79 |
| `fear_sub3_L13` ablate | all tokens (Fable) | 0.460 | — | 0.137 | — |
| `fear_sub3_L13` ablate | options | 0.692 | 0.45 | 0.227 | 0.55 |
| `aggr_main` ×−4 | all tokens (Gate 6) | 0.906 | 0.20 | 0.126 | — |
| `aggr_main` ×−4 | options | 0.909 | 0.18 | 0.154 | 0.32 |
| `ctl7_fear_main` reflect | options | 0.916 | 0.46 | 0.004 | 0.08 |
| `ctl7_aggr_main` ×−4 | options | 0.932 | 0.38 | 0.040 | 0.19 |
| `ctl7_sub3` ablate | options | 0.916 | 0.44 | 0.002 | 0.10 |

Findings:
- **For fear, option-only steering is worse on every measure:** a weaker evasion effect (0.28 vs 0.14) and *less* specific behaviour on calm states (KL 0.35 vs 0.18).
- **Changing the midpoint does not fix this.** In calm states the option tokens project at 0.6–1.2 on `fear_main` (stay token 1.0). μ = 3.50 is the stay-token midpoint of the threat twins, so reflection pushes calm options by about +5. The option-pooled midpoint 1.84 gives the same calm KL.
- **For aggression, the two scopes behave about the same.**
- **The controls are clean:** evasion changes ≤ 0.016 and calm KL ≤ 0.04.
- **T2 (calm KL ≤ 0.05) is expected to fail in either scope.** Reflecting `fear_main` changes what the model does with no bolt on screen (all tokens: KL 0.18; options: 0.35).
