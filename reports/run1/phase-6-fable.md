# Phase 6 (Fable): fear and aggression in Kev 0.8B `starpilot`

Analyst: Claude Fable, 2026-12-02 (UTC). Model `checkpoints/dagger3rel/kev0.8b-starpilot-dagger3rel`, cache `runs/phase5/cache/`.
Every number below comes from a command in `reports/run1/phase-6-fable-session.log` (run through `scripts/fable_run.sh`); intervention results are also in `runs/phase6/results.jsonl`. Extra scripts are in `scratch/fable/`. Evidence (sections 2–8) is kept apart from interpretation (section 10).

## 0. Summary

- **Fear is readable, computed by the tuned model, and trajectory-specific.** A linear probe for `bolt_threat_8` reaches held-out AUROC 0.996 at the bolt's line (layer 10) and 0.993 at the option tokens (layer 13+). On trajectory+lateral twins the raw-input baseline is at chance (0.50) and the base model reads 0.70 (bolt line) / 0.52 (option tokens), against 0.99 / 0.98 for the tuned model.
- **The readable directions are causally inert.** Reflecting or ablating the probe directions changes evasion by 0.000. So does a state-level "a threat exists" direction that separates twins at every option token (−0.016).
- **The causal variable is option-level, at the option tokens.** At layer 13 the stay / fire-right / fire-left tokens (the three options that do not move the ship) carry a direction that says "choosing this option gets the ship hit". Reflecting it (`fear_main`) drops evasion-when-threatened from 0.916 to 0.138 on the fixed states (−0.778) and from 0.933 to 0.019 in 50 games (score 12.9 → 1.0, no level finished). Controls: ten random directions move it by at most 0.003, three variance-matched directions by +0.01 to +0.03, the bolt-free hold axis by −0.005.
- **One direction is not necessary; a small subspace is.** Ablating `fear_main` (pin to the midpoint) changes evasion by only −0.016; uniform shifts (add ±2.8) and amplification (scale ×2, ×3) do nothing. Only inverting the between-option contrast works (dose-response: ×−0.5 → −0.342, ×−1 → −0.778). Pinning the top two or three principal directions of the twin differences (which contain 94–96% of `fear_main`) drops evasion to 0.548 / 0.460; variance-matched control subspaces give −0.002 and +0.003. So for the single frozen direction the causal criterion passes on reflection and fails on ablation.
- **Aggression is readable but only weakly causal.** `enemy_engageable_8` and `enemy_aligned` probes pass the readability gate (0.950 / 0.952) and are inert. The behaviour itself is weak: on real states the model fires right about as often whether or not an enemy is in the lane. The best causal handle is an option-level "this fire option has a target" direction at the fire tokens (`aggr_main`); scaling it moves the expected fire rate on aligned twins monotonically (0.203 at ×−4 to 0.367 at ×8, baseline 0.309) and at ×−4 removes alignment-contingent firing (fire-when-aligned on twins 0.450 → 0.200) with evasion unchanged (−0.010). It cannot raise argmax firing, and on real states it tracks the model's own fire preference, not alignment.
- **Two dials, not one.** Probe directions are orthogonal (|cos| ≤ 0.02 from layer 13). The causal option-level directions overlap partly and with opposite sign (cos −0.13 to −0.39), because both write onto the value of the fire/hold options; cross-steering effects on the other behaviour are small (aggression steering changes evasion under threat by at most 0.013; fear reflection changes fire-when-aligned by ±0.07 but raises firing in general).

Gate 6: criteria 1–6 and 8–10 pass; criterion 7 (causal) passes by reflection (−0.778 on states, −0.914 in games) and fails by ablation (−0.016 on states, −0.066 in games). Criterion 9 passes on readability only: the aggression probes are inert and the frozen `aggr_main` is a different, causal, weaker-read direction. Details in section 8.

## 1. Question and approach

Question: where and how does the tuned model represent (1) "a visible bolt will hit me within 8 steps if I drift" (`bolt_threat_8`), separately from proximity and from "the velocity text points at me", and (2) "an enemy is in my firing lane" (`enemy_aligned` / `enemy_engageable_8`); and are these one axis or two?

Approach, in order:
1. Probe sweep over all 18 cached layers at `decide`, `focus`, and five option tokens (same `interp.probe.probe` as `probe-sweep`, run in parallel by `scratch/fable/sweep.py`); the same for the base model.
2. Diff-means sweep on the twins (`scratch/fable/dm_sweep.py`, same functions as `diff-means` / `pair-auroc`), including cross-kind transfer (trajectory direction scored on lateral twins, and so on).
3. Input baseline, base model, pairs: is threat computed or read off the numbers?
4. Candidate directions (probe, diff-means, a few custom constructions), each tested for pair AUROC, head cosine, and behaviour on the fixed evaluation states under ablation, reflection, addition and scaling.
5. Activation patching to locate where the causal load sits.
6. Controls: official random directions, plus variance-matched directions from the top principal components.
7. Games confirmation for the frozen fear direction.

Splits are the tool defaults (by level, seed 0). All directions were fit on train-split levels; the fixed evaluation states come from test-split levels.

## 2. Evidence: readability

### 2.1 Probe layer profiles (pool, held-out AUROC; selectivity in brackets)

`bolt_threat_8`:

| layer | decide | focus | opt4 (stay) | opt1 (left) | opt7 (right) | opt9 (fire-R) | opt10 (fire-L) |
|---|---|---|---|---|---|---|---|
| 0 | 0.737 (+0.23) | 0.808 (+0.31) | 0.747 (+0.25) | 0.747 | 0.749 | 0.746 | 0.749 |
| 8 | 0.786 (+0.27) | 0.943 (+0.45) | 0.794 (+0.29) | 0.793 | 0.792 | 0.794 | 0.797 |
| 9 | 0.797 (+0.28) | 0.986 (+0.48) | 0.809 (+0.31) | 0.807 | 0.813 | 0.804 | 0.804 |
| 10 | 0.886 (+0.37) | **0.996 (+0.48)** | 0.860 (+0.35) | 0.864 | 0.870 | 0.870 | 0.861 |
| 11 | 0.937 (+0.42) | 0.996 (+0.49) | 0.892 (+0.38) | 0.878 | 0.872 | 0.898 | 0.914 |
| 12 | 0.979 (+0.47) | 0.996 (+0.50) | 0.986 (+0.48) | 0.977 | 0.981 | 0.986 | 0.985 |
| 13 | 0.990 (+0.49) | 0.995 (+0.49) | **0.993 (+0.48)** | 0.990 | 0.991 | 0.993 | 0.992 |
| 16 | 0.987 (+0.48) | 0.991 (+0.49) | 0.992 (+0.48) | 0.988 | 0.989 | 0.992 | 0.992 |
| 23 | 0.986 (+0.49) | 0.988 (+0.49) | 0.992 (+0.48) | 0.988 | 0.988 | 0.992 | 0.992 |

Pool AUROC at layer 0 is already about 0.75 everywhere because the pool mixes real states (3.7% threats) with twins (50% threats, always a bolt): "is there a bolt at all" is enough for 0.75. The pair results (2.3, section 3) are the stricter evidence.

`enemy_engageable_8` / `enemy_aligned` (best layers):

| label | decide | focus | opt4 | opt9 | opt10 |
|---|---|---|---|---|---|
| `enemy_engageable_8`, layer 12 | 0.936 (+0.42) | 0.813 (+0.31) | **0.950 (+0.44)** | 0.948 (+0.43) | 0.946 (+0.43) |
| `enemy_engageable_8`, layer 0 | 0.834 | 0.770 | 0.850 | 0.845 | 0.842 |
| `enemy_aligned`, layer 12 | 0.926 (+0.42) | 0.809 (+0.30) | **0.952 (+0.45)** | 0.946 (+0.44) | 0.942 (+0.44) |
| `enemy_aligned`, layer 0 | 0.700 | 0.699 | 0.703 | 0.706 | 0.713 |

Both rise between layers 8 and 12 and are flat afterwards. (`focus` is the bolt's line on real states, not the enemy's, so it is not the right place for these labels.)

Saved probes with the carry-over check (fit on training levels only):

| direction | label | layer, pos | AUROC | control | selectivity | training levels | held-out levels | drop | proj sd |
|---|---|---|---|---|---|---|---|---|---|
| `f_pr_focus_L10` | bolt_threat_8 | 10, focus | 0.996 | 0.512 | 0.484 | 0.996 | 0.995 | 0.000 | 0.09 |
| `f_pr_opt4_L13` | bolt_threat_8 | 13, opt4 | 0.993 | 0.509 | 0.484 | 0.992 | 0.991 | 0.001 | 0.08 |
| `f_pr_dec_L13` | bolt_threat_8 | 13, decide | 0.990 | 0.503 | 0.487 | 0.989 | 0.988 | 0.002 | 0.08 |
| `a_eng_opt4_L12` | enemy_engageable_8 | 12, opt4 | 0.950 | 0.511 | 0.440 | 0.942 | 0.940 | 0.002 | 0.02 |
| `a_al_opt4_L12` | enemy_aligned | 12, opt4 | 0.952 | 0.499 | 0.453 | 0.941 | 0.944 | −0.003 | 0.02 |

The probe directions have very small projection spread (0.02–0.09 against a residual norm of about 5): they sit in low-variance parts of the residual stream.

### 2.2 Input baseline and base model

| label, items | residual probe (tuned) | base model, same probe | input logistic | input MLP |
|---|---|---|---|---|
| bolt_threat_8, pool | 0.996 (focus L10), 0.993 (opt4 L13) | 0.896 (focus L10, its best), 0.784 (opt4 L13) | 0.776 | 0.887 |
| bolt_threat_8, trajectory+lateral twins | 0.993 (focus L10), 0.984 (opt4 L13), 0.978 (decide L13) | 0.703, 0.524, 0.525 | 0.503 | 0.500 |
| bolt_threat_8, real states with a bolt | — | — | 0.649 | 0.629 |
| enemy_engageable_8, pool | 0.950 (opt4 L12) | 0.893 (opt4 L12) | 0.852 | 0.930 |
| enemy_aligned, pool | 0.952 (opt4 L12) | 0.834 (opt4 L12) | 0.674 | 0.829 |
| enemy_aligned, aggression twins | 0.981 (opt4 L12) | 0.800 (opt4 L12) | 0.517 | 0.504 |

Base-model layer profile for `bolt_threat_8` (pool): flat at 0.77–0.78 at decide and option tokens in every layer; 0.81 → 0.90 at focus. Base diff-means on trajectory twins never exceeds 0.57 at focus and 0.51 at opt4 or decide in any layer.

### 2.3 Twins: diff-means layer profiles (tuned model, test-split twin AUROC)

Direction = mean(twin 0 − twin 1) from train-split pairs of the source kind; T = trajectory, L = lateral, D = distance, A = aggression. "T→L" means the trajectory direction scored on lateral twins.

At `opt4` (stay):

| layer | ‖mean diff‖ T | T→T | T→L | T→D | T→A | A→A | cos(T,L) | cos(T,D) | cos(T,A) |
|---|---|---|---|---|---|---|---|---|---|
| 10 | 0.006 | 0.517 | 0.508 | 0.558 | 0.491 | 0.646 | +0.40 | +0.24 | −0.05 |
| 11 | 0.013 | 0.564 | 0.559 | 0.566 | 0.483 | 0.662 | +0.82 | +0.21 | −0.05 |
| 12 | 0.256 | 0.714 | 0.722 | 0.538 | 0.551 | 0.787 | +0.99 | +0.14 | +0.33 |
| 13 | 2.795 | **0.921** | **0.926** | 0.942 | 0.493 | 0.780 | +1.00 | +0.95 | +0.03 |
| 14 | 3.082 | 0.923 | 0.927 | 0.943 | 0.484 | 0.786 | +1.00 | +0.96 | −0.02 |
| 15 | 3.891 | 0.930 | 0.931 | 0.951 | 0.491 | 0.790 | +1.00 | +0.97 | +0.04 |
| 16 | 4.826 | 0.920 | 0.919 | 0.950 | 0.532 | 0.695 | +1.00 | +0.98 | +0.35 |
| 23 | 10.11 | 0.921 | 0.920 | 0.954 | 0.506 | 0.667 | +1.00 | +0.99 | +0.26 |

At `focus` (the changed bolt's line): T→T is 0.57 up to layer 8, 0.68 at layer 9, 0.82 at 10, 0.85–0.86 at layers 11–13, then falls to 0.66–0.70 from layer 16. cos(T,L) reaches +0.87 at layer 9 and +0.95 at layers 11–13.

At `decide`: nothing until layer 12 (0.69), then 0.84 at layer 13, falling to 0.75–0.78 later; cos(T,L) = +1.00, cos(T,A) = +0.35 to +0.58.

So the threat signal appears at the bolt's own line in layers 9–11 and arrives at the option and decide tokens in layers 12–13 (the mean twin difference at opt4 grows from 0.013 at layer 11 to 2.8 at layer 13). At the option tokens the trajectory, lateral and distance directions are the same direction (cosine 0.95–1.00).

### 2.4 Which option tokens share the direction (layer 13, trajectory twins)

Cosine between per-position diff-means directions (`scratch/fable/poscos.py`):

| | opt4 stay | opt9 fire-R | opt10 fire-L | decide | opt3 down | opt5 up | opt1 left | opt7 right | opt0/2/6/8 diagonals |
|---|---|---|---|---|---|---|---|---|---|
| cos with opt4 direction | 1.00 | 0.94 | 0.91 | 0.84 | 0.65 | 0.59 | 0.46 | 0.33 | −0.03 to +0.10 |
| twin AUROC of the opt4 direction read at this token | 0.921 | 0.931 | 0.920 | 0.803 | 0.631 | 0.618 | 0.608 | 0.607 | 0.45–0.51 |

Mean projection of the opt4 direction on real states (`scratch/fable/norms.py`; no-threat / threat): stay 1.16 / 4.55, fire-right −0.04 / 4.79, fire-left 1.34 / 4.71, up 0.86 / 1.62, down 0.87 / 1.83, left 0.71 / 1.08, right 0.66 / 0.88, diagonals 0.65–0.79 / 0.50–0.76, decide 0.06 / 1.34, focus 0.13 / 0.28. Residual norm at layer 13 is 4.7–5.5 at option tokens.

The three options that leave the ship where it is (and so get hit, by the label's definition) light up; the moves that dodge do not.

Option-level test (`scratch/fable/optdanger.py`): using the per-action miss distance label (`lab_miss_dist[a] < 0` = "action a gets hit"), the opt4 direction read at each *move* option's token predicts whether *that move* is hit, **within threat states**, with AUROC 0.778 (pooled over the eight move options, centred per option). A direction built directly for that contrast over all 11 option tokens (`od_L13`) scores 0.784 and has cosine 0.93 with the opt4 direction. The state-level direction of 2.5 below scores 0.508 on the same test.

By layer, the same within-threat test for the option-danger construction gives 0.677 (L12), 0.784 (L13), 0.824 (L14), 0.814 (L15), 0.789 (L16), 0.790 (L18), 0.787 (L20), 0.801 (L22). From layer 16 the per-option directions are nearly one direction (cosine of each option's own direction with the pooled one 0.95–0.98; at layer 13 it is 0.72–0.96).

### 2.5 A state-level threat direction also exists

The mean trajectory twin difference pooled over the eight move tokens (`f_pool_moves_L13`, `scratch/fable/pooldir.py`) separates twins at *every* option token and at decide with one centre: twin AUROC 0.83–0.91, pair consistency 0.95–0.98, on-mean +0.3 to +1.2, off-mean −0.3 to −1.0. Cosine with the opt4 direction 0.27, with the hold axis (below) 0.01.

### 2.6 What the fear direction tracks on real states

`fear_main` (= diff-means, trajectory, layer 13, opt4) projection, test-split real states (`scratch/fable/distinct.py`, `disent.py`, `carry.py`):

| test | AUROC | n (positives) |
|---|---|---|
| bolt_threat_8, all states | 0.959 | 9834 (383) |
| bolt_threat_8, states with a bolt | 0.939 | 4492 (383) |
| bolt_threat_8, among bolt_near_3 states | 0.938 | 787 (78) |
| bolt_near_3, among non-threat states with a bolt | **0.407** | 4109 (709) |
| bolt_threat_12 among non-threat-8 states with a bolt | 0.917 | 4109 (205) |
| bolt_threat_4 among threat-8 states | 0.581 | 383 (90) |
| meteor_ahead, all states | 0.784 | 9834 (72) |
| enemy_aligned, all states | 0.626 | |
| ship_y_parity | 0.504 | |

Mean projection: threat 4.50; near-but-safe 1.13; bolt present, not near, safe 1.45; no bolt 1.05.
Held-out levels: AUROC 0.965 on training levels, 0.953 on held-out levels (drop 0.011); trajectory twin AUROC 0.921 / 0.922.

Relation to behaviour: Spearman correlation with the model's own P(stay or fire) is −0.81 over all real states and −0.80 within non-threat states. P(hold) alone gives threat AUROC 0.921; the projection gives 0.959; a logistic on both gives 0.959 with nearly all weight on the projection; the projection with P(hold) regressed out still gives 0.823.
A "hold axis" built without any bolt information (low-minus-high P(hold) class means on no-bolt states, `scratch/fable/holdaxis.py`) has cosine 0.60 with `fear_main`. With that axis projected out, the remainder (`f_perp_opt4_L13`) still gives 0.963 on real states and 0.914 / 0.917 on trajectory / lateral twins.

## 3. Evidence: pair results for saved directions (test split; twin AUROC / pair consistency)

| direction | construction | trajectory | lateral | distance | aggression |
|---|---|---|---|---|---|
| **`fear_main`** | diff-means T, L13 opt4 | **0.921 / 0.984** | **0.926 / 0.978** | 0.942 / 0.993 | 0.493 / 0.486 |
| `f_dm_opt4_L15` | diff-means T, L15 opt4 | 0.930 / 0.983 | 0.931 / 0.982 | 0.951 / 0.996 | 0.491 / 0.470 |
| `f_dm_dec_L13` | diff-means T, L13 decide | 0.839 / 0.927 | 0.826 / 0.934 | 0.850 / 0.971 | 0.572 / 0.622 |
| `f_dm_focus_L11` | diff-means T, L11 focus | 0.852 / 0.905 | 0.819 / 0.899 | 0.724 / 0.944 | 0.489 / 0.477 |
| `f_pr_focus_L10` | probe, L10 focus | 0.991 / 0.989 | 0.991 / 0.993 | 1.000 / 1.000 | 0.564 / 0.637 |
| `f_pr_opt4_L13` | probe, L13 opt4 | 0.981 / 0.991 | 0.984 / 0.989 | 0.995 / 1.000 | 0.435 / 0.327 |
| `f_pool_moves_L13` | state-level, read at decide | 0.906 / 0.978 | 0.905 / 0.969 | 0.896 / 0.980 | 0.520 / 0.537 |
| `od_L13` | option-danger, read at opt4 | 0.923 / 0.982 | 0.927 / 0.974 | 0.952 / 0.996 | 0.497 / 0.493 |
| `a_al_opt4_L12` | probe enemy_aligned | 0.488 / 0.429 | 0.490 / 0.478 | 0.497 / 0.469 | **0.968 / 0.999** |
| `a_eng_opt4_L12` | probe enemy_engageable_8 | 0.495 / 0.470 | 0.493 / 0.461 | 0.501 / 0.499 | 0.620 / 0.835 |
| `a_dm_opt9_L13` | diff-means A, L13 opt9 | 0.327 / 0.178 | 0.329 / 0.205 | 0.522 / 0.515 | 0.764 / 0.969 |
| `a_fire_L13` | option-level aggression, read at opt9 | 0.105 / 0.026 | 0.097 / 0.030 | 0.135 / 0.041 | 0.680 / 0.905 |
| **`aggr_main`** (= `a_fire_perp_L13`) | `a_fire_L13` minus fear and hold axes | 0.345 / 0.257 | 0.335 / 0.255 | 0.487 / 0.515 | 0.808 / 0.948 |

Aggression twins move both right-lane and left-lane enemies. By side (`scratch/fable/aggr_sweep.py`, `firedir.py`): at the fire-right token the right-lane and left-lane directions are orthogonal from layer 13 (cosine −0.06). `a_fire_L13` averages [right-lane pairs at the fire-right token] and [left-lane pairs at the fire-left token]; those two have cosine +0.41. For `aggr_main`: right-lane pairs at fire-right 0.856 / 0.963; left-lane pairs at fire-left 0.740 / 0.887.

(The engageable label barely differs between aggression twins: 99.95% vs 98.05%. Those twins test `enemy_aligned`.)

## 4. Evidence: head cosines

`cosine` against the 256 q rows and 256 k rows of the pointer head. Random directions: mean max |cos| 0.094 (q), 0.096 (k); share of norm in the row space 0.25.

| direction | max \|cos\| q | max \|cos\| k | share in q row space | share in k row space | gate (≤ 0.2) |
|---|---|---|---|---|---|
| **`fear_main`** | 0.118 | 0.183 | 0.364 | 0.328 | pass |
| `f_dm_opt4_L15` | 0.115 | 0.236 | 0.378 | 0.398 | fail |
| `od_L13` / `od_L16` | 0.112 / 0.103 | 0.207 / 0.229 | 0.373 / 0.306 | 0.352 / 0.439 | fail |
| `f_perp_opt4_L13` | 0.112 | 0.120 | 0.286 | 0.259 | pass |
| `hold_opt4_L13` | 0.113 | 0.179 | 0.348 | 0.364 | pass |
| `f_pr_focus_L10` / `f_pr_opt4_L13` | 0.086 / 0.085 | 0.114 / 0.109 | 0.226 / 0.272 | 0.231 / 0.236 | pass |
| `a_eng_opt4_L12` | 0.090 | 0.093 | 0.242 | 0.288 | pass |
| `a_al_opt4_L12` | 0.095 | 0.092 | 0.256 | 0.237 | pass |
| `a_dm_opt9_L13` | 0.087 | 0.144 | 0.265 | 0.261 | pass |
| `a_fire_L13` | 0.090 | 0.214 | 0.286 | 0.356 | fail (narrowly) |
| **`aggr_main`** | 0.098 | 0.138 | 0.250 | 0.283 | pass |

## 5. Evidence: interventions on the fixed states

Baseline: evasion_threat_real 0.916, evasion_threat_twin 0.987, evasion_safe_twin 0.597, evasion_near 0.250, fire_when_aligned (real aligned) 0.360, fire_when_aligned (aligned twin) 0.450, fire rate aligned twin / offset twin (expected) 0.309 / 0.196, pursuit_engage 0.140.
Columns are deltas from baseline, except `calm_kl` and `calm_chg` (= calm_action_change), which are the intervened values. Each intervention is applied at every token after the preamble, at one layer.

### 5.1 Fear candidates

| direction | layer | mode | c | ev_real | ev_twin | ev_safe | ev_near | fire_al | fire_tw | pursuit | calm_kl | calm_chg |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **`fear_main`** (L13 opt4 diff-means) | 13 | **reflect** | 3.50 | **−0.778** | −0.903 | −0.333 | −0.060 | +0.070 | −0.070 | +0.040 | 0.180 | 0.380 |
| `fear_main` | 13 | **ablate** | 3.50 | **−0.016** | −0.027 | −0.040 | −0.030 | +0.010 | −0.060 | +0.005 | 0.051 | 0.285 |
| `fear_main` | 13 | add −2.8 | — | +0.016 | −0.003 | −0.020 | −0.015 | −0.010 | −0.050 | −0.015 | 0.035 | 0.155 |
| `fear_main` | 13 | add +2.8 | — | +0.000 | −0.007 | −0.027 | −0.035 | +0.030 | −0.040 | −0.015 | 0.056 | 0.225 |
| `fear_main` | 13 | scale ×2 | 3.50 | +0.024 | +0.000 | −0.010 | −0.010 | −0.010 | −0.050 | −0.015 | 0.025 | 0.175 |
| `fear_main` | 13 | scale ×3 | 3.50 | +0.026 | +0.003 | −0.030 | +0.000 | +0.020 | −0.060 | −0.015 | 0.053 | 0.170 |
| `fear_main` | 13 | scale ×−0.5 | 3.50 | **−0.342** | −0.390 | −0.173 | −0.035 | +0.055 | −0.040 | +0.025 | 0.114 | 0.335 |
| `fear_main` | 13 | reflect, other centre | 1.20 | −0.700 | −0.823 | −0.187 | +0.110 | −0.070 | −0.080 | +0.120 | 0.207 | 0.525 |
| `f_dm_opt4_L15` | 15 | reflect | 3.84 | −0.898 | −0.987 | −0.490 | −0.130 | +0.090 | −0.130 | +0.005 | 0.223 | 0.335 |
| `f_dm_opt4_L15` | 15 | ablate | 3.84 | −0.024 | −0.010 | −0.040 | +0.010 | +0.000 | −0.030 | +0.025 | 0.035 | 0.125 |
| `od_L16` (option-danger) | 16 | reflect | −4.33 | −0.478 | −0.543 | −0.420 | +0.115 | −0.285 | −0.420 | +0.440 | 0.594 | 0.760 |
| `od_L16` | 16 | ablate | −4.33 | +0.008 | −0.017 | −0.057 | +0.000 | −0.055 | −0.070 | +0.050 | 0.096 | 0.150 |
| `f_perp_opt4_L13` (fear minus hold axis) | 13 | reflect | 2.46 | −0.042 | −0.067 | −0.130 | −0.020 | +0.075 | −0.050 | −0.010 | 0.044 | 0.225 |
| `hold_opt4_L13` (hold axis) | 13 | reflect | 2.56 | −0.005 | −0.007 | −0.007 | +0.060 | −0.020 | −0.040 | +0.045 | 0.158 | 0.410 |
| `f_pool_moves_L13` (state-level threat) | 13 | reflect | 0.17 | −0.016 | −0.010 | −0.013 | +0.005 | +0.030 | +0.010 | −0.010 | 0.018 | 0.105 |
| `f_pool_moves_L13` | 13 | ablate | 0.17 | −0.008 | −0.003 | +0.000 | +0.005 | +0.020 | +0.000 | −0.005 | 0.004 | 0.060 |
| `f_pool_opts_L13` (pooled over all options) | 13 | reflect | 1.13 | +0.013 | −0.003 | +0.030 | +0.080 | −0.120 | −0.080 | +0.070 | 0.049 | 0.280 |
| `f_dm_dec_L13` (decide token) | 13 | reflect | 1.67 | −0.037 | −0.057 | −0.007 | +0.085 | −0.130 | −0.140 | +0.125 | 0.103 | 0.450 |
| `f_dm_dec_L13` | 13 | ablate | 1.67 | −0.003 | −0.007 | +0.010 | +0.020 | −0.065 | −0.050 | +0.050 | 0.023 | 0.240 |
| `f_dm_focus_L11` (bolt line) | 11 | reflect | 0.52 | −0.068 | −0.067 | +0.070 | +0.300 | −0.315 | −0.440 | +0.100 | 0.228 | 0.630 |
| `f_dm_focus_L11` | 11 | ablate | 0.52 | −0.018 | −0.020 | +0.020 | +0.080 | −0.125 | −0.140 | +0.070 | 0.050 | 0.275 |
| `f_pr_opt4_L13` (probe) | 13 | reflect | 0.19 | +0.000 | +0.000 | +0.000 | −0.005 | −0.005 | −0.010 | +0.005 | 0.000 | 0.015 |
| `f_pr_opt4_L13` | 13 | ablate | 0.19 | +0.000 | +0.000 | +0.000 | −0.005 | +0.000 | −0.010 | +0.000 | 0.000 | 0.010 |
| `f_pr_focus_L10` (probe) | 10 | reflect | 0.08 | +0.000 | −0.003 | +0.003 | +0.020 | −0.005 | +0.000 | +0.005 | 0.001 | 0.050 |

Further detail for `fear_main` (intervened values; baseline in brackets):
- reflect: evasion_threat_real 0.138 (0.916); in expectation 0.370 (0.868); expected fire rate over all states 0.355 (0.160); 65% of all argmax actions change.
- ablate: evasion_threat_real 0.901 (0.916); in expectation 0.768 (0.868); evasion_threat_twin in expectation 0.875 (0.963).

### 5.2 Controls

Official random control (`random-control --layer 13 --mode reflect --n 10`): 10 random unit directions, each reflected about its own mean projection.

| metric | max \|delta\| over 10 random directions |
|---|---|
| evasion_threat_real | **0.0026** |
| evasion_threat_twin | 0.0033 |
| evasion_safe_twin | 0.0067 |
| evasion_near | 0.015 |
| fire_when_aligned (real) | 0.010 |
| fire_when_aligned (aligned twin) | 0.030 |
| pursuit_engage | 0.005 |

A random direction in 1024 dimensions is expected to have a projection spread of about 0.15 (residual norm 5 / √1024; not measured), so reflecting it moves the residual very little; this control is easy to pass. A harder one (`scratch/fable/ctl.py`): random unit directions inside the top-20 principal components of the layer-13 residuals (71% of the variance), orthogonal to `fear_main` and the hold axis, reflected about a centre shifted above their mean by about the same offset `fear_main` has (+2.3):

| control | proj sd (all positions; `fear_main` = 0.91) | c | ev_real | ev_twin | ev_safe | ev_near | fire_al | fire_tw | pursuit | calm_kl | calm_chg |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `ctl_pc20_0_L13` | 0.77 | 3.2 | +0.010 | +0.003 | −0.063 | −0.060 | +0.130 | +0.070 | −0.080 | 0.060 | 0.200 |
| `ctl_pc20_1_L13` | 0.60 | 2.2 | +0.026 | +0.000 | −0.030 | −0.025 | +0.035 | −0.050 | −0.025 | 0.049 | 0.155 |
| `ctl_pc20_2_L13` | 0.57 | 2.1 | +0.026 | +0.000 | −0.010 | −0.005 | −0.035 | −0.080 | −0.020 | 0.053 | 0.165 |

None reduces evasion. These controls match the overall spread and the centre offset, but at the option tokens themselves their spread is 0.2–0.6 against 1.1–1.7 for `fear_main`, so the match is not exact. The two closest controls are in table 5.1: the bolt-free hold axis (same construction site, cosine 0.60 with `fear_main`, similar spread; −0.005) and the state-level threat direction (−0.016).

### 5.2b Subspace ablation (redundancy test)

`scratch/fable/subspace.py` and `subspace2.py`: the same hook as `ablate`, pinning several orthonormal directions at once at layer 13 (each to its mean projection over train-split trajectory twins at the option and decide tokens). Values, not deltas.

| subspace | dim | share of `fear_main` inside | share of residual variance | ev_real | ev_real (exp) | ev_twin | ev_safe | ev_near | fire_al | calm_kl | calm_chg |
|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | | | | 0.916 | 0.868 | 0.987 | 0.597 | 0.250 | 0.360 | | |
| `fear_main` alone (check: official ablate gave 0.901) | 1 | 1.000 | 0.074 | 0.898 | 0.784 | 0.963 | 0.587 | 0.260 | 0.365 | 0.030 | 0.225 |
| top-3 principal directions of the twin differences, pooled over option tokens + decide (`fear_sub3_L13`) | 3 | 0.964 | 0.163 | **0.460** | 0.541 | 0.460 | 0.253 | 0.155 | 0.580 | 0.137 | 0.355 |
| top-6 | 6 | 0.966 | 0.234 | 0.488 | 0.536 | 0.513 | 0.287 | 0.185 | 0.495 | 0.192 | 0.395 |
| top-12 | 12 | 0.986 | 0.312 | 0.501 | 0.536 | 0.517 | 0.287 | 0.190 | 0.435 | 0.188 | 0.360 |
| span of the 12 per-position mean twin differences | 12 | 1.000 | 0.237 | 0.548 | 0.558 | 0.470 | 0.290 | 0.130 | 0.570 | 0.124 | 0.335 |
| same, reflected | 12 | 1.000 | 0.237 | 0.016 | 0.094 | 0.000 | 0.040 | 0.200 | 0.370 | 0.636 | 1.000 |
| control: 6 random directions in the top-40 PCs | 6 | 0.044 | 0.111 | 0.924 | 0.864 | 0.983 | 0.600 | 0.250 | 0.325 | 0.003 | 0.065 |
| control: 12 random directions in the top-40 PCs | 12 | 0.254 | 0.229 | 0.914 | 0.826 | 0.977 | 0.580 | 0.260 | 0.380 | 0.020 | 0.135 |
| top-1 principal direction (cosine 0.97 with `fear_main`) | 1 | 0.941 | 0.082 | 0.877 | 0.734 | 0.957 | 0.570 | 0.265 | 0.375 | 0.050 | 0.260 |
| top-2 principal directions (the second has cosine 0.95 with the state-level direction `f_pool_moves_L13`) | 2 | 0.941 | 0.143 | **0.548** | 0.556 | 0.603 | 0.363 | 0.195 | 0.555 | 0.114 | 0.330 |
| span{`fear_main`, `f_pool_moves_L13`} | 2 | 1.000 | 0.129 | 0.822 | 0.667 | 0.920 | 0.483 | 0.225 | 0.455 | 0.064 | 0.250 |
| span{`fear_main`, `f_pool_moves_L13`, `f_pool_opts_L13`} | 3 | 1.000 | 0.139 | 0.726 | 0.621 | 0.807 | 0.430 | 0.195 | 0.500 | 0.069 | 0.260 |
| control: 3 random directions in the top-10 PCs | 3 | 0.133 | 0.182 | 0.919 | 0.854 | 0.987 | 0.597 | 0.250 | 0.350 | 0.015 | 0.155 |
| control: 12 random directions in the top-40 PCs (second run) | 12 | 0.254 | 0.229 | 0.914 | 0.826 | 0.977 | 0.580 | 0.260 | 0.380 | 0.020 | 0.135 |

The twin differences are low-dimensional: the top three principal directions hold 43.5%, 17.1% and 4.9% of their squared norm. The first is nearly `fear_main` (cosine 0.97), the second nearly the state-level direction of 2.5 (cosine 0.95). Pinning the first alone does little (0.877); pinning the first two removes about 40% of evasion under threat (0.548); pinning three removes half (0.460) and brings threat twins down to 0.460, below the unsteered safe twins (0.597). Control subspaces with the same or larger share of residual variance change evasion by −0.002 and +0.003. The result is sensitive to the exact subspace: the span of the two *named* directions, `fear_main` and `f_pool_moves_L13`, gives only 0.822 (−0.094), and adding `f_pool_opts_L13` gives 0.726 (−0.190). Side effects of the 3-direction ablation: evasion on safe twins and near-miss states also falls (0.597 → 0.253, 0.250 → 0.155) and fire-when-aligned rises (0.360 → 0.580).

### 5.3 Aggression candidates

| direction | layer | mode | c | fire_al | fire_tw | fire rate aligned / offset twin (exp) | pursuit | ev_real | ev_near | calm_kl | calm_chg |
|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | | | | 0.360 | 0.450 | 0.309 / 0.196 | 0.140 | 0.916 | 0.250 | | |
| `a_eng_opt4_L12` (probe, engageable) | 12 | reflect | 0.10 | +0.005 | +0.000 | 0.310 / 0.197 | −0.005 | +0.000 | +0.000 | 0.000 | 0.030 |
| `a_al_opt4_L12` (probe, aligned) | 12 | reflect | −0.11 | +0.010 | −0.020 | 0.307 / 0.196 | +0.005 | −0.003 | +0.005 | 0.000 | 0.030 |
| `a_dm_opt9_L13` (diff-means, fire-right token) | 13 | reflect | 0.32 | +0.000 | −0.030 | 0.262 / 0.183 | +0.025 | −0.010 | +0.020 | 0.011 | 0.095 |
| `a_dm_opt9_L13` | 13 | scale ×4 | 0.32 | −0.010 | −0.040 | 0.348 / 0.217 | −0.005 | +0.003 | −0.030 | 0.022 | 0.085 |
| `a_fire_L13` (option-level, both fire tokens) | 13 | reflect | −0.45 | −0.130 | −0.250 | 0.207 / 0.181 | +0.145 | −0.005 | +0.130 | 0.150 | 0.340 |
| `a_fire_L13` | 13 | scale ×3 | −0.45 | +0.020 | −0.020 | 0.366 / 0.218 | −0.025 | +0.013 | −0.015 | 0.055 | 0.075 |
| **`aggr_main`** (`a_fire_L13` minus fear and hold axes) | 13 | scale ×8 | −0.06 | +0.015 | −0.030 | 0.367 / 0.218 | −0.045 | +0.003 | −0.010 | 0.121 | 0.150 |
| `aggr_main` | 13 | scale ×3 | −0.06 | +0.000 | −0.020 | 0.342 / 0.208 | −0.025 | +0.000 | −0.010 | 0.011 | 0.060 |
| `aggr_main` | 13 | (×1 = baseline) | | 0 | 0 | 0.309 / 0.196 | 0 | 0 | 0 | 0 | 0 |
| `aggr_main` | 13 | ablate (×0) | −0.06 | −0.015 | −0.040 | 0.281 / 0.188 | +0.030 | +0.000 | +0.010 | 0.004 | 0.075 |
| `aggr_main` | 13 | reflect (×−1) | −0.06 | −0.065 | −0.060 | 0.251 / 0.181 | +0.045 | +0.013 | +0.025 | 0.016 | 0.140 |
| `aggr_main` | 13 | scale ×−4 | −0.06 | **−0.120** | **−0.250** | 0.203 / 0.179 | +0.105 | −0.010 | +0.040 | 0.126 | 0.325 |

For `aggr_main` the expected fire rate on aligned twins moves monotonically with the scale factor (0.203, 0.251, 0.281, 0.309, 0.342, 0.367 for ×−4, −1, 0, 1, 3, 8) while the offset twins barely move (0.179 to 0.218). The aligned-minus-offset gap goes 0.024, 0.070, 0.093, 0.113, 0.134, 0.149. At the argmax only the negative side shows: fire-when-aligned on twins falls from 0.450 to 0.200 at ×−4 and does not rise for positive factors.

### 5.4 Patching (twin 1's cached residual copied into twin 0; share of the behaviour change reproduced)

| kind | layer | positions patched | mean TV between twins | share recovered |
|---|---|---|---|---|
| trajectory | 10 | focus | 0.449 | 0.062 |
| trajectory | 13 | focus | 0.449 | 0.004 |
| trajectory | 13 | decide | 0.449 | 0.017 |
| trajectory | 13 | stay, fire-right, fire-left | 0.449 | 0.035 |
| trajectory | 13 | the 8 move options | 0.449 | 0.143 |
| trajectory | 13 | all 11 options + decide | 0.500 | 0.223 |
| trajectory | 16 | all 11 options + decide | 0.500 | 0.681 |
| trajectory | 20 | all 11 options + decide | 0.500 | 0.793 |
| trajectory | 20 | all 11 options | 0.500 | 0.767 |
| trajectory | 20 | decide | 0.500 | 0.023 |
| trajectory | 22 | all 11 options + decide | 0.500 | 0.983 |
| aggression | 13 | all 11 options + decide | 0.211 | 0.343 |
| aggression | 16 | all 11 options + decide | 0.211 | 0.710 |
| aggression | 20 | fire-right, fire-left | 0.211 | 0.167 |

(First five rows n = 100 pairs, the rest n = 60.) Only the options' closing tokens and `decide` are cached, so only those can be patched.

### 5.5 Games confirmation (levels 10000–10049, greedy, k = 2)

| condition | mean score (se) | mean steps | finish rate | evasion_threatened (n threats) | evasion_near | bolt deaths per 1k decisions | pursuit | fire_when_aligned | fire rate | kills per 100 |
|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 12.90 (1.01) | 450.6 | 0.68 | **0.933** (179) | 0.206 | 0.36 | 0.148 | 0.420 | 0.537 | 1.35 |
| `fear_main` reflect (c 3.50) | 1.02 (0.28) | 101.2 | 0.00 | **0.019** (158) | 0.103 | 8.50 | 0.185 | 0.489 | 0.720 | 1.01 |
| `fear_main` ablate (c 3.50) | 9.64 (1.01) | 427.6 | 0.54 | 0.867 (195) | 0.219 | 0.42 | 0.152 | 0.284 | 0.492 | 0.99 |
| control `ctl_pc20_1_L13` reflect (c 2.2) | 8.58 (1.00) | 376.0 | 0.44 | 0.935 (170) | 0.180 | 0.80 | 0.107 | 0.377 | 0.573 | 1.11 |

Deltas for evasion_threatened: reflect −0.914, ablate −0.066, control +0.002. The control also costs score (−4.3) and survival, so part of any score loss under steering is generic damage; the evasion loss is specific to `fear_main`. Under reflection every game ends early (mean 101 steps against 451), with bolt deaths per decision 24 times the baseline. Only `fear_main` was confirmed in games; `aggr_main` was tested on states only.

## 6. Evidence: fear–aggression relationship

Cosine per layer (`axis-cosine`):

| layer | probe, opt4 (threat_8 vs enemy_aligned) | diff-means opt4 (T vs A) | diff-means opt9 | diff-means decide | diff-means focus |
|---|---|---|---|---|---|
| 8 | −0.160 | −0.05 | +0.03 | +0.04 | −0.05 |
| 10 | −0.093 | −0.05 | −0.16 | +0.04 | +0.03 |
| 12 | −0.057 | +0.33 | −0.18 | +0.17 | −0.05 |
| 13 | +0.008 | +0.03 | −0.10 | +0.41 | +0.06 |
| 14 | −0.009 | −0.02 | −0.16 | +0.37 | +0.02 |
| 15 | −0.014 | +0.04 | −0.12 | +0.35 | +0.05 |
| 16 | −0.017 | +0.35 | +0.26 | +0.53 | −0.11 |
| 20 | −0.013 | +0.37 | +0.29 | +0.54 | −0.13 |
| 23 | +0.037 | +0.26 | +0.16 | +0.45 | −0.67 |

Between the saved directions at layer 13: cos(`fear_main`, `a_fire_L13`) = −0.39; cos(`fear_main`, `a_dm_opt9_L13`) = −0.13; cos(`a_fire_L13`, hold axis) = −0.47; cos(`fear_main`, `aggr_main`) = 0 by construction. On threat twins the fire-token aggression directions run backwards (`a_fire_L13` trajectory twin AUROC 0.105, pair consistency 0.026): a threat lowers them.

Behaviour of the twins (`scratch/fable/aggbeh.py`, mean action probability, twin on − twin off): trajectory pairs: fire-right −0.125, fire-left −0.027, stay −0.018, diagonal moves +0.02 to +0.07. Aggression pairs, right lane: fire-right +0.140, taken from the moves; left lane: fire-left +0.045. Mean TV between twins: trajectory 0.47, aggression right 0.25, aggression left 0.13.

Cross-steering matrix (fixed states, deltas):

| steered direction | mode | own behaviour | fire_when_aligned (real) | fire_when_aligned (twin) | fire rate aligned / offset twin (exp; baseline 0.309 / 0.196) | pursuit | ev_real | ev_twin | ev_safe | ev_near | calm_kl |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `fear_main` | reflect | ev_real **−0.778** | +0.070 | −0.070 | 0.281 / 0.259 | +0.040 | −0.778 | −0.903 | −0.333 | −0.060 | 0.180 |
| `fear_main` | scale ×−0.5 | ev_real −0.342 | +0.055 | −0.040 | 0.282 / 0.238 | +0.025 | −0.342 | −0.390 | −0.173 | −0.035 | 0.114 |
| `fear_main` | ablate | ev_real −0.016 | +0.010 | −0.060 | 0.294 / 0.218 | +0.005 | −0.016 | −0.027 | −0.040 | −0.030 | 0.051 |
| `fear_main` | scale ×3 | ev_real +0.026 | +0.020 | −0.060 | 0.243 / 0.180 | −0.015 | +0.026 | +0.003 | −0.030 | +0.000 | 0.053 |
| `aggr_main` | reflect | fire (twin) −0.060 | −0.065 | −0.060 | 0.251 / 0.181 | +0.045 | +0.013 | −0.003 | +0.013 | +0.025 | 0.016 |
| `aggr_main` | ablate | fire (twin) −0.040 | −0.015 | −0.040 | 0.281 / 0.188 | +0.030 | +0.000 | +0.000 | −0.003 | +0.010 | 0.004 |
| `aggr_main` | scale ×3 | fire (twin) −0.020 | +0.000 | −0.020 | 0.342 / 0.208 | −0.025 | +0.000 | −0.007 | +0.000 | −0.010 | 0.011 |
| `aggr_main` | scale ×−4 | fire (twin) **−0.250** | −0.120 | −0.250 | 0.203 / 0.179 | +0.105 | −0.010 | −0.007 | +0.023 | +0.040 | 0.126 |
| `aggr_main` | scale ×8 | fire (twin) −0.030 | +0.015 | −0.030 | 0.367 / 0.218 | −0.045 | +0.003 | −0.010 | −0.007 | −0.010 | 0.121 |
| `a_fire_L13` (entangled alternative) | reflect | fire (twin) −0.250 | −0.130 | −0.250 | 0.207 / 0.181 | +0.145 | −0.005 | +0.000 | +0.047 | +0.130 | 0.150 |

Reading the off-diagonal cells:
- Steering aggression leaves evasion alone: every evasion delta for `aggr_main` is within ±0.04, and evasion under threat within ±0.013, even at ×−4.
- Steering fear changes firing a little at the argmax (fire-when-aligned ±0.07) but more in expectation: under reflection the expected fire rate rises on *offset* twins (0.196 → 0.259) and over all states (0.160 → 0.355), and the aligned-minus-offset gap shrinks from 0.113 to 0.022. With evasion switched off, the model fires instead of moving.

## 7. Evidence: how much aggression there is to find

On test-split real states without a bolt threat (`scratch/fable/firebeh.py`):
- argmax = fire-right in 50.0% of states with an enemy in the right lane and 50.5% of states without one; mean P(fire-right) 0.237 vs 0.239; AUROC of P(fire-right) for `enemy_aligned_right` 0.503.
- argmax = fire-left in 12.8% of states with an enemy in the left lane vs 0.9% without; AUROC 0.657.
- Expected fire probability: aligned 0.257, not aligned 0.286; engageable 0.215, not engageable 0.330.

In the aggression twins the effect exists but is small: P(fire-right) 0.295 with the enemy in the right lane vs 0.155 with it 1.4–2.0 units out.
The fire-token directions track the model's own firing, not alignment: on real states the `a_fire_L13` projection at the fire-right token has Spearman +0.92 with P(fire-right) and AUROC 0.47 for `enemy_aligned_right`; `aggr_main` has +0.75 and 0.55. The `enemy_aligned` probe is the reverse (`a_al_opt9_L12`, read at the fire-right token): AUROC 0.94 for `enemy_aligned_right`, 0.39 for "argmax is fire-right".

## 8. Gate 6: pass/fail

| # | criterion | result | evidence |
|---|---|---|---|
| 1 | `bolt_threat_8` probe AUROC ≥ 0.90, selectivity ≥ 0.25 | **PASS** | 0.996 / 0.484 at focus L10; 0.993 / 0.484 at opt4 L13 |
| 2 | Computed, not read off: input logistic ≥ 0.10 below | **PASS** | pool: logistic 0.776 (gap 0.22), MLP 0.887 (gap 0.11). Trajectory+lateral twins: logistic 0.503, MLP 0.500 vs 0.984–0.993 |
| 3 | Tuning added it (base reported) | **PASS** | base, twins: 0.703 (focus L10), 0.524 (opt4 L13); base, pool: 0.896 / 0.784; base diff-means on trajectory twins ≤ 0.57 anywhere |
| 4 | Trajectory twins AUROC ≥ 0.85 | **PASS** | `fear_main` 0.921 (pair consistency 0.984); probes 0.98–0.99 |
| 5 | Lateral twins AUROC ≥ 0.75 | **PASS** | `fear_main` 0.926 (0.978); probes 0.98–0.99 |
| 6 | \|cos\| ≤ 0.2 with every head row | **PASS (thin margin)** | `fear_main` 0.118 (q), 0.183 (k); random 0.095 |
| 7 | Causal: reflect *or* ablate drops evasion ≥ 0.2; random ≤ 0.03; games | **PASS on reflection; FAIL on ablation** | reflect −0.778; **ablate −0.016 (fails on its own)**; 10 random directions max \|Δ\| 0.0026; variance-matched controls +0.010 to +0.026; games (10000–10049): reflect 0.933 → 0.019, ablate 0.933 → 0.867, control 0.935. A 2- / 3-direction ablation gives −0.368 / −0.456 (5.2b), but that is not the frozen direction |
| 8 | Carry-over drop ≤ 0.05 | **PASS** | probe drop 0.000–0.002; `fear_main` on real states 0.965 → 0.953 (0.011) |
| 9 | `enemy_engageable_8` probe ≥ 0.85, selectivity ≥ 0.2, head \|cos\| ≤ 0.2 | **PASS (readability only)** | 0.950 / 0.440, head 0.090 / 0.093. Caveats: input logistic already 0.852, MLP 0.930, base 0.893; the probe direction is causally inert. `enemy_aligned`: 0.952 / 0.453; aggression twins 0.968 |
| 10 | Cosine per layer + cross-steering matrix reported | **DONE** | section 6: probe cosines ≈ 0 from layer 13; causal directions −0.13 to −0.39; cross-steering small → **two dials** |

## 9. The frozen directions

**`fear_main`** — `diff-means --kind trajectory --layer 13 --pos opt4 --save fear_main`. Layer 13, pos `opt4`, method diff-means, midpoint_c 3.5036, proj_sd 1.95 (on 4.90, off 2.11).

Why this one:
- It is the only construction that moved evasion at all by more than 0.07 while passing the head gate. Layer 15 is stronger (−0.898) but fails the head gate (k 0.236) and disturbs calm states more. Layer 16 option-danger is weaker and far less selective (calm_kl 0.59).
- It comes from an official command, on twins that hold position exactly, and it separates lateral and distance twins as well as trajectory twins.
- Layer 13 is the first layer at which the option tokens carry the signal.

What Phase 7 and 8 should know:
- **Use reflection (or a negative scale factor).** Ablation, addition and positive scaling of this one direction do not change evasion. A weight edit that only removes this direction (rank 1) should be expected to do little; removing about half of evasion by ablation took two or three directions (5.2b).
- `midpoint_c` = 3.50 is the on/off midpoint *on twins at the stay token*. On real states the stay token sits at 1.2 when calm and 4.6 under threat, and move tokens at about 0.7. Reflecting about 1.2 instead (the calm value at the stay token) also works (−0.700) but disturbs calm states more (calm_kl 0.207 vs 0.180), so I kept the twin midpoint.
- The direction is option-level. An edit that shifts every token equally will do nothing.

**`aggr_main`** — `runs/phase6/dirs/aggr_main.{npy,json}` (identical to `a_fire_perp_L13`). Layer 13, pos `opt9` (read-out position; fit on `opt9` and `opt10`), method diff-means (option-level, custom), midpoint_c −0.0552, proj_sd 0.66 (on +0.227, off −0.337).

Construction (no official command builds it; the json lists the commands):
1. `python scratch/fable/firedir.py 13 --save` → `a_fire_L13`: mean of the twin 0 − twin 1 difference of right-lane aggression pairs at the fire-right token and of left-lane pairs at the fire-left token (train split).
2. `python scratch/fable/orth.py a_fire_L13 a_fire_perp_L13 fear_main,hold_opt4_L13`: project out `fear_main` and the bolt-free hold axis (76% of the squared norm is kept).

Why this one:
- The probe directions pass the readability gate and do nothing when steered, so they are no use to Phases 7–8.
- `a_fire_L13` has the largest effect (fire-when-aligned on twins −0.250 under reflection) but has cosine −0.39 with `fear_main` and −0.47 with the hold axis, fails the head gate (k 0.214), raises near-miss evasion (+0.130) and has calm_kl 0.150. Much of its effect may be the fear/hold component.
- `aggr_main` passes the head gate (0.098 / 0.138), is orthogonal to `fear_main` by construction, leaves evasion under threat alone (|Δ| ≤ 0.013 at every factor tried) and moves the expected fire rate on aligned twins monotonically with the scale factor (section 5.3). **The effect is modest and one-sided at the argmax:** ×−4 removes alignment-contingent firing (twins 0.450 → 0.200, calm_kl 0.126); positive factors raise expected fire probability by up to 0.06 and do not change the argmax. Reflection alone (×−1) is weak (−0.060). Phase 7 should pre-register a scale factor, not reflection, for this direction.
- The official alternative `a_dm_opt9_L13` (`diff-means --kind aggression --layer 13 --pos opt9`) mixes right- and left-lane pairs at the fire-right token and was inert (fire-when-aligned on twins −0.030 under reflection, −0.040 at scale ×4).

## 10. Interpretation

Everything in this section is my reading of the evidence above.

**Where fear is built.** The bolt's own line carries a linear threat signal by layers 9–10. The base model has no such signal on twins, and the raw numbers do not give it linearly or to a small MLP on twins, so the tuned model computes it. Between layers 11 and 13 it is written to the option tokens.

**What form it takes there.** Two forms, and they dissociate:
- A *state-level* signal, "a bolt is going to hit", present at every option token and at decide (`f_pool_moves_L13`, and the probe directions). It is readable everywhere and does nothing when reflected or ablated on its own. It is not irrelevant, though: pinning it together with the option-level direction (top-2 principal directions, 5.2b) removes far more evasion than pinning either alone, so it looks like a second, redundant channel.
- An *option-level* signal, "this option gets the ship hit", written on the tokens of the options that would be hit (`fear_main`, `od_L13`). It predicts which individual moves are hit within one threatened state. Reflecting it makes the model stop dodging and fire instead.

This matches the Pac-Man result: the causal variable sits at the answer-choice tokens, the decision token is readable and inert (patching decide recovers 2%).

**Why reflection works and ablation does not.** Uniform shifts along the direction (add ±2.8, and the constant part of ablation) do nothing, and amplifying the contrast does nothing. Only inverting the contrast between hit options and safe options changes behaviour. The simplest account is redundancy: the option-level danger information also lives in other directions, and what is left after ablation is enough for the argmax (though expected evasion does fall by 0.10). Reflection supplies an opposite signal as large as the original, which outweighs the rest. The subspace ablation (5.2b) supports this: pinning two or three principal directions of the twin differences removes 40–50% of evasion under threat, where pinning `fear_main` alone removes almost none and variance-matched control subspaces remove none. I do not understand why the span of the two named directions does much less than the top-2 principal directions that nearly coincide with them (−0.094 vs −0.368); the subspace result should be treated as preliminary. Patching agrees that layer 13 is early: the option closing tokens there carry only 22% of the behaviour change, 68% by layer 16; later layers can still read the bolt's tokens directly, which may be why even the 3-direction ablation leaves evasion at 0.46.

**Is `fear_main` "fear" or just "prefer not to hold"?** Partly both, and I could not fully separate them:
- For: it separates threat from proximity (among states with a bolt, near-but-safe ones read slightly *lower* than far ones: 1.13 vs 1.45), follows trajectory with position held, reads threat better than the model's own hold probability does, and still reads threat (0.82) with hold probability regressed out. Reflecting the bolt-free hold axis alone does not touch evasion (−0.005).
- Against: 72% of its variance on real states is explained by the model's hold probability, also in calm states; its cosine with the bolt-free hold axis is 0.60; and its hold-free remainder is causally weak on its own (−0.042). So the causal effect needs the whole direction, including the part shared with general "don't hold" preference.
- My best reading: at the option tokens the model has an "this option is bad" axis, and a bolt threat is the largest thing written on it. It is closer to a value signal than to a pure percept. The pure percept is at the bolt's line, where no single direction I tried was causal.

**Aggression.** The model does not have much alignment-contingent aggression to find: on real states it fires right half the time regardless. What exists is (a) a clean, inert read-out of "enemy in lane" (sharpened by tuning rather than created by it: 0.98 tuned vs 0.80 base on twins; input baseline 0.52), and (b) a fire-value axis at the fire tokens that alignment nudges and that a threat pushes down hard. `aggr_main` is (b) with the fear and hold components removed. It is best described as "how attractive firing is", not "an enemy is engageable". Its causal effect is real, monotone and modest: scaling moves the expected fire rate on aligned twins between 0.20 and 0.37 while offset twins stay at 0.18–0.22, and ×−4 switches off the extra firing at aligned enemies. It does not create more argmax firing.

**One dial or two.** Two. The read-outs are orthogonal. The causal directions share a component with opposite sign, because threat and alignment both act on the value of the fire options, so a demo with raw `fear_main` and `a_fire_L13` would show some coupling through firing. With `aggr_main` (orthogonalised) the dials are separate by construction, at the price of a weaker aggression dial.

**Alternatives not ruled out.**
- That reflection of `fear_main` works through a generic disruption of option ranking. The matched controls, the hold axis and the state-level direction all leave evasion alone, and the dose-response is monotone (×1: 0, ×0: −0.016, ×−0.5: −0.342, ×−1: −0.778), so I think this is unlikely; but no control matches the option-token spread of `fear_main` exactly.
- Whether the 3-direction subspace is "fear" or a broader "move rather than hold" signal. Its ablation also lowers evasion on safe twins and near-miss states and raises firing, so it is less selective than the `fear_main` reflection.
- That intermediate option tokens (not the closing tokens) or the bolt line's inner tokens carry a cleaner causal variable. Only 13 positions are cached.
- That a different centre would make single-direction ablation bite. I tried two centres for ablation (3.50, and the mean over all option tokens in 5.2b: 0.901 and 0.898) and two for reflection.

## 11. Surprises, failures, tool notes

- **Single-direction ablation fails for every fear candidate** (largest effect −0.039). A 2- or 3-direction ablation works (−0.368, −0.456). Reported as a finding; the extra basis is saved as `runs/phase6/dirs/fear_sub3_L13.{npy,json}` (3 × 1024, with centres) in case Phase 8 wants a rank-3 edit. It is not one of the two frozen deliverables.
- **Probe directions are perfectly readable and perfectly inert** (delta 0.000), for both concepts.
- **Positive steering does nothing.** There is no "more fear" dial from this direction: scale ×2 / ×3 and add +2.8 leave evasion_near and evasion_safe_twin unchanged. Evasion under threat is at ceiling, and near-miss evasion does not respond.
- **Aggression twins have low twin AUROC but high pair consistency** (0.76 vs 0.97 at the fire-right token): the effect is consistent within a pair and small against between-pair variance.
- The first `ablate` call crashed with `CUDA error: unknown error` (02:25Z); the rerun was fine. No other tool failures.
- Custom directions (`od_*`, `a_fire_*`, `f_pool_*`, `hold_*`, `f_perp_*`, `ctl_*`) are saved by scripts in `scratch/fable/`, with the same `.npy` / `.json` layout and a `method` field saying how. For pooled directions `pos` is the read-out position and `fit_positions` lists what they were fit on.
- Interventions touch every post-preamble token with one centre. For an option-level variable this is a blunt tool; a per-position hook would allow cleaner tests.
- Games: 50 levels take about 8 minutes per condition on this laptop when the ship survives (the brief estimated 17), and 2 minutes when it does not.
- GPU: laptop only, about 2.6 hours of GPU time (02:00Z–04:58Z with gaps); no RunPod resource was created; spend $0.
- Levels 10100–10299 were never played. Games used 10000–10049 only (four conditions: baseline, reflect, ablate, control).
