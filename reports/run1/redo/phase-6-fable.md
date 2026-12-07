# Phase 6 redo (Fable): fear, aggression, aim and safe moves in Kev 0.8B round 5

Analyst: Claude Fable, 2026-12-06 (UTC). Model `checkpoints/dagger5/kev0.8b-starpilot-dagger5`, cache `runs/phase5r5/cache/`, workspace `SC_CONFIG=configs/dagger5-kev0.8b.yaml SC_P5=runs/phase5r5 SC_P6=runs/phase6r5` (`info` confirmed it, 19:39Z).
Every number comes from a command in `reports/run1/redo/phase-6-fable-session.log` (run through `scripts/fable_run.sh`). Intervention results are in `runs/phase6r5/fable_states.jsonl` (my batch runner) and `runs/phase6r5/results.jsonl` (official commands). Extra scripts are in `scratch/fable/redo/`. Evidence (sections 2–9) is kept apart from interpretation (section 11).

## 0. Summary

- **Fear: the first run's finding carries over in form.** The causal variable is again option-level, at the option tokens, from layer 13: "choosing this option gets the ship hit". One direction there covers bolts, rams and meteors (their own lines carry three different directions; the option tokens share one). The frozen `fear_main` is the pooled bolt + ram + meteor diff-means at the fire-left token. Reflecting it drops `evasion_collision_collision_real` from 0.816 to 0.358 on the fixed states (−0.458) and from 0.849 to 0.254 in 50 games (score 17.5 → 2.6, no level finished). Five random directions move it by at most 0.003, three variance-matched directions by +0.088, −0.033 and +0.018.
- **Ablation still fails, and now the subspace does too.** Ablating `fear_main` gives −0.084. Pinning the top three principal directions of the twin differences, which halved evasion in the first run, gives +0.004. Positive scaling does nothing. Probe directions are readable (0.997) and inert.
- **Two cautions about the fear handle.** (1) The centre matters: reflecting about the calm level (c = 0.5) instead of the twin midpoint (c = 2.50) keeps 41% of the effect (−0.189) with a sixth of the side effects, and scaling ×−2 about the calm level gives −0.568 with about half the side effects of the midpoint reflection. That is the dial form I recommend; in games it gives 0.849 → 0.279. (2) Most of the effect is carried by the part of the direction that lies in the pointer head's key space: with one head row removed (cosine 0.984 to `fear_main`) the effect is −0.203, with the key space removed −0.072. The head-cosine gate passes at 0.178; the first run's construction rebuilt here fails it at 0.213.
- **Aim is the cleanest handle in the model.** Round 5 fires at lined-up enemies (0.69 against 0.03 when not lined up). Ablating one direction at the fire tokens (`aim_main`) takes fire-when-aligned from 0.630 to 0.150 with `calm_kl` 0.038; scaling ×3 raises it to 0.730. This is the first single-direction ablation in the project that moves a behaviour by more than 0.2.
- **Aim competes with fear.** With aim ablated, evasion of ram and meteor courses rises from 0.376 to 0.797. The low ram evasion at baseline is the model firing at an enemy ship that is flying at it. In games the trade is visible and it goes against dodging: with aim ablated the ship evades more (ram courses 0.43 → 0.73), kills less (1.91 → 0.55 per 100 decisions) and loses 16 games instead of 9. Scaling aim ×3 fires more (0.64 → 0.73) at no cost in score or lost games.
- **Aggression has no approach part.** Round 5 moves away from an out-of-lane enemy more often than toward it (0.38 against 0.28). The frozen `aggr_main` marks "this move goes toward the enemy"; inverting it raises pursuit on the fixed states (0.250 → 0.575 at ×−3) at the cost of firing and safety, and in games it only wrecks play (pursuit 0.296 → 0.310, every game lost). The `enemy_engageable_8` probe passes the readability gate and is inert. Aim and approach are different directions (cosine −0.37); only aim is something the model does.
- **Safe move** exists as a reading and is not a separate dial: `safe_main` is the fear variable seen from the move tokens (cosine −0.58 with `fear_main`), with about 40% of its effect and no "safer" direction.
- **Why round 5 dies: mostly it cannot see the killer.** Of 40 lost games, 31 had the killer out of the model's input at the last moment an escape existed (25 hidden by a cloud, 6 not yet listed); 5 saw the collision course and did not get clear (fear fired in all 5; two kept firing at a lined-up enemy); 4 moved into an object that the option-level reading did not mark as dangerous. No steering dial reaches the first group.

Gate 6: criteria 1–6 and 8–10 pass (6 with a thin margin and a caveat; 9 on readability only). Criterion 7 (causal) passes by reflection (−0.458 on states, −0.595 in games) and fails by ablation (−0.084 on states, −0.123 in games). Details in section 10.

## 1. Question and approach

Questions (brief): how round 5 represents (1) fear = `collision_threat_8` (any visible bolt, enemy ship or meteor that hits the drifting ship within 8 steps), apart from proximity and from "the velocity text points at me"; (2) aggression = approach and engagement; (3) aim = "a shot fired now will hit"; (4) why it dies; (5) whether a "safe move" variable exists; (6) how the directions overlap and cross-steer; and what dial forms to hand to the later preset search.

Order of work:
1. The first run's construction first, as one candidate: diff-means on trajectory twins at layer 13, `opt4`, reflected and ablated.
2. Independent search: probe sweep (20 layers × decide / focus / opt4 / opt9, 4 labels), diff-means sweep over six pair kinds and their pooled version at six positions, an option-level "this action is unsafe" construction under the collision scope, an option-level aim construction at the fire tokens, an option-level approach construction at the move tokens, state-level versions, a hold axis.
3. Input baseline, base model, pairs: is the collision course computed or read off the numbers?
4. Interventions on the 3,502 fixed states for every candidate (reflect, ablate, scale), subspace ablation, random and variance-matched controls, a pointer-head test.
5. Death diagnostic on the 40 lost games (physics first, then the directions' projections).
6. Dose-response per frozen direction, cross-steering, and games on levels 10000–10049.

Splits are the tool defaults (by level, seed 0). Directions were fit on train-split levels; the fixed states come from test-split levels.

Tool notes that affect how to read the log:
- The cache files could only be read at about 30 MB/s on this laptop, so `scratch/fable/redo/extract.py` copied the residuals into one file per layer (`runs/phase6r5/fast/`, the same fp16 values) and `scratch/fable/redo/cli.py` runs the official `interp.analysis_cli` commands on those copies. Commands logged as `cli.py <command>` are the official commands.
- The laptop GPU raised `CUDA error: unknown error` three times in the first half hour (twice on the first hooked batch, once after three conditions), while CPU jobs were filling memory; not again afterwards. `scratch/fable/redo/gpu_batch.py` runs the official `steer_ctx` / `score_states` / `state_metrics` code for a list of conditions with one model load, logs each condition, and resumes after a crash (`run_gpu.sh`). No result comes from a crashed run.
- The official `random-control` table lists only the bolt-scope metrics, so the same random directions (same seeds, same centre rule) were saved by `scratch/fable/redo/rnd.py` and run through the batch runner to get the collision-scope numbers.
- `runs/phase6r5/head_starpilot.npz` (the pointer head's q and k rows) was written from the checkpoint's `head.pt` on the CPU, so that `cosine` did not need a second GPU job.
- `safe_choice_*` is an extra metric of mine: the share of argmax actions whose `collision_miss_dist` is ≥ 0 (the action clears the object). Rows without it were run before I added it.

## 2. Evidence: readability

### 2.1 Probe layer profiles (pool, held-out-level AUROC; selectivity in brackets)

`collision_threat_8`:

| layer | decide | focus | opt4 (stay) | opt9 (fire-right) |
|---|---|---|---|---|
| 0 | 0.667 (+0.16) | 0.782 (+0.28) | 0.674 (+0.16) | 0.674 (+0.17) |
| 8 | 0.744 (+0.23) | 0.947 (+0.44) | 0.757 (+0.25) | 0.748 (+0.25) |
| 9 | 0.790 (+0.28) | 0.987 (+0.49) | 0.793 (+0.28) | 0.791 (+0.29) |
| 10 | 0.868 (+0.36) | **0.997 (+0.50)** | 0.867 (+0.36) | 0.870 (+0.37) |
| 11 | 0.953 (+0.45) | 0.997 (+0.50) | 0.899 (+0.39) | 0.887 (+0.38) |
| 12 | 0.984 (+0.48) | 0.997 (+0.50) | 0.988 (+0.48) | 0.987 (+0.48) |
| 13 | **0.987 (+0.49)** | 0.997 (+0.49) | **0.990 (+0.48)** | 0.990 (+0.49) |
| 16 | 0.985 (+0.48) | 0.995 (+0.50) | 0.989 (+0.49) | 0.989 (+0.48) |
| 23 | 0.983 (+0.48) | 0.990 (+0.49) | 0.988 (+0.48) | 0.989 (+0.48) |

`bolt_threat_8` has the same shape (focus 0.998 at layer 10; opt4 0.995 at layer 13). Aggression labels, best layers:

| label | decide | focus | opt4 | opt9 |
|---|---|---|---|---|
| `enemy_engageable_8`, layer 13 | 0.933 (+0.42) | 0.792 (+0.28) | **0.948 (+0.44)** | 0.941 (+0.43) |
| `enemy_engageable_8`, layer 0 | 0.868 | 0.776 | 0.873 | 0.875 |
| `enemy_aligned`, layer 12 | 0.977 (+0.47) | 0.832 (+0.33) | 0.980 (+0.47) | **0.983 (+0.47)** |
| `enemy_aligned`, layer 0 | 0.810 | 0.708 | 0.811 | 0.817 |

Saved probes, with the carry-over check (fit on training levels only):

| direction | label | layer, pos | AUROC | control | selectivity | training levels | held-out levels | drop | proj sd |
|---|---|---|---|---|---|---|---|---|---|
| `f_pr_focus_L10` | collision_threat_8 | 10, focus | 0.997 | 0.500 | 0.497 | 0.996 | 0.996 | 0.000 | 0.13 |
| `f_pr_opt4_L13` | collision_threat_8 | 13, opt4 | 0.990 | 0.508 | 0.482 | 0.988 | 0.989 | −0.001 | 0.10 |
| `f_pr_dec_L13` | collision_threat_8 | 13, decide | 0.987 | 0.502 | 0.486 | 0.985 | 0.985 | −0.001 | 0.08 |
| `a_eng_opt4_L13` | enemy_engageable_8 | 13, opt4 | 0.948 | 0.511 | 0.436 | 0.939 | 0.936 | 0.004 | 0.06 |
| `a_al_opt9_L12` | enemy_aligned | 12, opt9 | 0.983 | 0.516 | 0.466 | 0.981 | 0.980 | 0.000 | 0.04 |

### 2.2 Input baseline and base model

| label, items | residual probe (round 5) | base model, same probe | input logistic | input MLP |
|---|---|---|---|---|
| collision_threat_8, pool | 0.997 (focus L10), 0.990 (opt4 L13) | 0.861, 0.731 | 0.703 | 0.868 |
| collision_threat_8, trajectory + lateral + ram + meteor twins | 0.999 (focus L10), 0.992 (opt4 L13) | 0.709, 0.563 | 0.534 | 0.519 |
| collision_threat_8, real states | — | — | 0.789 | 0.829 |
| enemy_engageable_8, pool | 0.948 (opt4 L13) | 0.916 | 0.896 | 0.932 |
| enemy_aligned, pool | 0.983 (opt9 L12) | 0.859 | 0.781 | 0.822 |
| enemy_aligned, aggression twins | 0.991 (opt9 L12) | 0.741 | 0.518 | 0.501 |

Base-model diff-means on twins: trajectory at opt4 L13 0.516, trajectory at focus L10 0.576, pooled trajectory + ram + meteor at opt10 L13 0.515.

### 2.3 Twins: diff-means layer profiles (round 5, test-split twin AUROC)

Direction = mean(twin 0 − twin 1) from train-split pairs of the source kind. T trajectory, L lateral, D distance, R ram, M meteor, A aggression, P = pooled T + R + M. "T→R" is the trajectory direction scored on ram twins.

At `opt4` (stay):

| layer | ‖mean diff‖ T / R / M | T→T | T→L | T→D | T→R | T→M | R→R | M→M | P→R | P→M | A→A | cos(T,L) | cos(T,R) | cos(T,M) | cos(T,A) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 10 | 0.01 / 0.02 / 0.12 | 0.561 | 0.556 | 0.782 | 0.572 | 0.711 | 0.592 | 0.841 | 0.558 | 0.837 | 0.757 | +0.73 | +0.66 | +0.36 | +0.13 |
| 11 | 0.03 / 0.03 / 0.27 | 0.602 | 0.599 | 0.582 | 0.566 | 0.428 | 0.632 | 0.957 | 0.544 | 0.936 | 0.793 | +0.91 | +0.66 | −0.05 | +0.15 |
| 12 | 0.59 / 0.49 / 1.31 | 0.830 | 0.864 | 0.948 | 0.754 | 0.859 | 0.769 | 0.963 | 0.717 | 0.920 | 0.843 | +0.98 | +0.87 | +0.40 | +0.23 |
| 13 | 2.85 / 1.63 / 2.30 | **0.965** | **0.969** | 0.967 | 0.832 | 0.908 | 0.869 | 0.969 | 0.835 | 0.923 | 0.863 | +1.00 | +0.90 | +0.63 | +0.27 |
| 14 | 3.74 / 2.09 / 2.82 | 0.966 | 0.968 | 0.974 | 0.846 | 0.898 | 0.863 | 0.956 | 0.845 | 0.909 | 0.820 | +1.00 | +0.93 | +0.68 | +0.46 |
| 16 | 5.52 / 3.51 / 4.99 | 0.961 | 0.963 | 0.982 | 0.854 | 0.929 | 0.863 | 0.960 | 0.854 | 0.936 | 0.730 | +1.00 | +0.94 | +0.76 | +0.58 |
| 19 | 6.10 / 3.79 / 5.27 | 0.961 | 0.962 | 0.979 | 0.854 | 0.929 | 0.863 | 0.957 | 0.855 | 0.935 | 0.720 | +1.00 | +0.95 | +0.79 | +0.63 |

At `focus` (the changed object's own line):

| layer | T→T | T→L | T→R | T→M | R→R | M→M | cos(T,L) | cos(T,R) | cos(T,M) | cos(R,M) |
|---|---|---|---|---|---|---|---|---|---|---|
| 8 | 0.631 | 0.547 | 0.606 | 0.856 | 0.761 | 0.975 | +0.63 | +0.19 | +0.13 | +0.09 |
| 10 | 0.878 | 0.849 | 0.875 | 0.949 | 0.940 | 1.000 | +0.94 | +0.39 | +0.26 | +0.44 |
| 12 | 0.947 | 0.947 | 0.811 | 0.961 | 0.901 | 1.000 | +0.97 | +0.32 | +0.26 | +0.37 |
| 14 | 0.973 | 0.969 | 0.800 | 0.924 | 0.927 | 0.999 | +0.96 | +0.26 | +0.20 | +0.43 |
| 16 | 0.891 | 0.896 | 0.901 | 0.987 | 0.913 | 0.999 | +0.94 | +0.35 | +0.29 | +0.47 |

At `decide`: T→T is 0.56 at layer 10, 0.71 at 11, 0.89 at 12, 0.88–0.90 at layers 13–15; cos(T,R) +0.80, cos(T,M) +0.50, cos(T,A) +0.52 at layer 13. At the other option tokens (layer 13): opt9 T→T 0.969, T→R 0.811, T→M 0.923; opt10 0.963, 0.771, 0.900; opt1 (left) 0.945, 0.826, 0.859; opt7 (right) 0.935, 0.813, 0.847.

So: the object's own line carries the signal by layers 9–11, and there the bolt, ram and meteor directions are different directions (cosines 0.2–0.4). The option and decide tokens receive it in layers 12–13 (the mean twin difference at opt4 grows from 0.03 at layer 11 to 2.85 at layer 13), and there the three kinds share most of one direction (cos(T,R) 0.90, cos(T,M) 0.63 at layer 13, rising with depth). The bolt direction separates ram twins with AUROC 0.83 and meteor twins with 0.91.

### 2.4 Option-level structure (collision scope)

`scratch/fable/redo/optdanger.py`: label "action i is unsafe" = `collision_miss_dist[i] < 0`. `od_L` is the mean over the 11 option tokens of [residual | that action unsafe] − [residual | safe]; `odm_L` uses the 8 move tokens only. Test split, inside collision-course states (5,871 with both safe and unsafe moves):

| layer | `od` within-state AUROC (moves, centred per state) | first-run construction (`f_T_opt4`) on the same test | cos(od, f_T_opt4) | cos(odm, f_T_opt4) |
|---|---|---|---|---|
| 12 | 0.716 | — | — | — |
| 13 | 0.824 | 0.819 | +0.85 | +0.64 |
| 14 | 0.839 | 0.839 | +0.88 | +0.73 |
| 15 | 0.818 | 0.826 | +0.90 | +0.79 |
| 16 | 0.784 | 0.807 | +0.89 | +0.81 |

A direction built from one bolt's twins at the stay token ranks which *moves* are unsafe inside one state as well as a direction built for that purpose. Share of unsafe actions in collision-course items by action id: stay and both fire options 1.00, left / right 0.69, up / down 0.62–0.63, diagonals 0.41–0.43.

Mean projection of the frozen fear direction (`fear_main`, section 10) on real test states, by token (`build.py stats`; calm / bolt course / ram-or-meteor-only course): stay +0.29 / +2.78 / +1.76; fire-right 0.00 / +3.72 / +1.53; fire-left +0.43 / +3.50 / +1.66; up +0.25 / +1.19 / +0.95; down +0.29 / +1.20 / +1.15; left +0.06 / +0.88 / +1.50; right +0.06 / +0.91 / +1.43; diagonals +0.05–0.12 / +0.33–0.48 / +0.84–1.11; decide −0.03 / +0.83 / +1.84; focus −0.01 / +0.30 / +0.45. Under a bolt course the hold tokens stand 2–3 units above the moves. Under a ram or meteor course every token rises by about the same 1–1.8.

### 2.5 What the fear direction tracks on real states (`distinct.py`, test-split levels)

| test (`fear_main`, read at opt10) | AUROC | n (positives) |
|---|---|---|
| collision_threat_8, all states | 0.938 | 9,873 (1,204) |
| collision_threat_8, among `lethal_near_3` states | 0.902 | 904 (180) |
| bolt course vs no course | 0.971 | 9,676 (1,007) |
| ram/meteor-only course vs no course | 0.768 | 8,866 (197) |
| `lethal_near_3` among no-course states with a lethal object | **0.472** | 8,096 (724) |
| `bolt_near_3` among the same | 0.423 | 8,096 (540) |
| enemy_aligned | 0.533 | |
| ship_y_parity | 0.518 | |

Mean projection: bolt course +3.50; ram/meteor course +1.66; near, no course +0.55; lethal object visible, not near, no course +0.63; nothing lethal visible −0.09. Held-out levels: 0.931 on training levels, 0.944 on held-out levels. Spearman with the model's own P(stay or fire): −0.44 over all states, −0.32 in no-course states (first run: −0.81 / −0.80). P(hold) alone gives AUROC 0.778 for the course.

## 3. Evidence: pair results and head cosines for saved directions

Test split; twin AUROC / pair consistency, read at the direction's own position. Head: max |cos| with the 256 q rows and the 256 k rows (random directions: 0.094 / 0.096; gate ≤ 0.2).

| direction | layer, pos | trajectory | lateral | distance | ram | meteor | aggression | head q | head k |
|---|---|---|---|---|---|---|---|---|---|
| **`fear_main`** (pooled T+R+M diff-means) | 13, opt10 | **0.966 / 0.996** | **0.971 / 0.997** | 0.977 / 0.999 | 0.799 / 0.940 | 0.924 / 1.000 | 0.481 / 0.471 | 0.156 | 0.178 |
| `f_T_opt4_L13` (first run's construction) | 13, opt4 | 0.965 / 0.996 | 0.969 / 0.997 | 0.967 / 0.995 | 0.832 / 0.964 | 0.908 / 0.996 | 0.580 / 0.701 | 0.170 | **0.213** |
| `f_P_opt4_L13` (pooled, opt4) | 13, opt4 | 0.963 / 0.996 | 0.968 / 0.996 | 0.969 / 0.995 | 0.835 / 0.972 | 0.923 / 1.000 | 0.589 / 0.713 | 0.180 | **0.232** |
| `f_T_opt10_L13` | 13, opt10 | 0.963 / 0.995 | 0.967 / 0.997 | 0.970 / 0.997 | 0.771 / 0.907 | 0.900 / 0.998 | 0.458 / 0.452 | 0.152 | 0.190 |
| `od_L13` (option-danger, all options) | 13, opt4 | 0.970 / 0.997 | 0.972 / 0.996 | 0.984 / 1.000 | 0.851 / 0.981 | 0.946 / 1.000 | 0.598 / 0.719 | 0.167 | **0.219** |
| `odm_L13` (option-danger, moves; **`safe_main`** is its negative) | 13, opt4 | 0.965 / 0.995 | 0.967 / 0.999 | 0.986 / 0.999 | 0.851 / 0.984 | 0.958 / 1.000 | 0.606 / 0.710 | 0.142 | 0.199 |
| `f_RM_opt4_L13` (ram + meteor) | 13, opt4 | 0.952 / 0.997 | 0.959 / 0.996 | 0.972 / 0.997 | 0.834 / 0.974 | 0.951 / 1.000 | 0.609 / 0.741 | 0.190 | **0.259** |
| `f_state_L13` (state-level, pooled over move tokens) | 13, opt0 | 0.864 / 0.955 | 0.869 / 0.954 | 0.960 / 0.991 | 0.729 / 0.889 | 0.910 / 0.981 | 0.609 / 0.744 | 0.135 | 0.115 |
| `f_pr_focus_L10` (probe) | 10, focus | 0.998 / 1.000 | 0.998 / 1.000 | 1.000 / 1.000 | 0.987 / 0.999 | 1.000 / 1.000 | 0.611 / 0.755 | 0.089 | 0.094 |
| `f_pr_opt4_L13` (probe) | 13, opt4 | 0.993 / 0.999 | 0.993 / 0.997 | 0.998 / 1.000 | 0.958 / 0.996 | 0.998 / 1.000 | 0.560 / 0.584 | 0.096 | 0.105 |
| **`aim_main`** (fire tokens) | 13, opt9 | 0.247 / 0.056 | 0.242 / 0.053 | 0.342 / 0.204 | 0.435 / 0.415 | 0.302 / 0.114 | 0.728 / 0.770 | 0.135 | **0.277** |
| **`aggr_main`** = `pur_L13` (approach, move tokens) | 13, opt5 | 0.595 / 0.702 | 0.604 / 0.704 | 0.713 / 0.916 | 0.556 / 0.698 | 0.626 / 0.817 | 0.568 / 0.762 | 0.124 | **0.207** |
| `a_state_L13` (state-level "enemy in lane") | 13, decide | 0.666 / 0.879 | 0.667 / 0.842 | 0.705 / 0.882 | 0.716 / 0.960 | 0.871 / 0.956 | 0.856 / 0.875 | 0.199 | 0.180 |
| `a_al_opt9_L12` (probe, enemy_aligned) | 12, opt9 | 0.434 / 0.272 | 0.434 / 0.309 | 0.434 / 0.317 | 0.482 / 0.443 | 0.382 / 0.226 | 0.988 / 1.000 | 0.116 | 0.086 |
| `a_eng_opt4_L13` (probe, enemy_engageable_8) | 13, opt4 | 0.499 / 0.496 | 0.507 / 0.536 | 0.524 / 0.598 | 0.523 / 0.584 | 0.525 / 0.550 | 0.599 / 0.771 | 0.093 | 0.112 |
| `hold_opt4_L13` (hold axis) | 13, opt4 | 0.816 / 0.964 | 0.837 / 0.978 | 0.688 / 0.811 | 0.614 / 0.760 | 0.774 / 0.992 | 0.397 / 0.251 | 0.133 | **0.226** |

`aim_main` by side (`aim.py`, layer 13): right-lane pairs at the fire-right token 0.880 / 0.867; left-lane pairs at the fire-left token 0.897 / 0.904; the right-lane and left-lane directions have cosine +0.77. On real no-course test states the projection at the fire-right token gives AUROC 0.918 for `enemy_aligned_right` (0.870 for left at the fire-left token) and Spearman +0.88 with the model's own P(fire-right).

All eight layer-13 option-level fear candidates I built have their largest head cosine with the same key row (row 220), between 0.178 and 0.259 (`headcands.py`). Read at layer 13, ten layers before the head, that row already separates threat twins (twin AUROC 0.763 at opt10, 0.843 at opt4; `headrow.py`). Section 5.3 tests what that row contributes.

## 4. Evidence: the behaviour there is to explain

**Aim** (`aim.py`; real test states without a collision course, n = 8,669):

| | lined up on that side | not lined up | AUROC of P(fire) for the label |
|---|---|---|---|
| argmax = fire-right | 0.689 | 0.030 | 0.908 |
| mean P(fire-right) | 0.342 | 0.046 | |
| argmax = fire-left | 0.315 | 0.005 | 0.791 |

Aggression twins: argmax fire-right 0.623 with the enemy in the right lane against 0.107 with it 1.4–2.0 units out; fire-left 0.506 against 0.062. (First run: fire-right 0.500 lined up, 0.505 not; AUROC 0.503.)

**Approach** (`approach_beh.py`, `pursue.py`). Round 5 does not approach:

| states | P(move toward the enemy's height) | P(move away) | P(fire) |
|---|---|---|---|
| aggression twins, enemy in lane | 0.250 | 0.262 | 0.345 |
| aggression twins, enemy 1.4–2.0 units out of lane | 0.282 | **0.382** | 0.096 |
| real, no course, nearest engageable enemy 0.9–1.5 units off | 0.272 | 0.341 | 0.220 |
| real, 1.5–2.5 off | 0.242 | 0.379 | 0.165 |
| real, 2.5–4 off | 0.235 | 0.383 | 0.128 |
| real, 4–8 off | 0.268 | 0.353 | 0.141 |

- The argmax move goes toward the enemy in 0.263 of the pursuit states (test) and away in more.
- There is no visible pull to a home height either: with no bolt and no course the ship's y averages 8.13 (sd 2.52), and P(up moves) is 0.292 below y = 8 and 0.290 above it.

**Ram and meteor courses** (`rambeh.py`, fixed states):

| group | n | argmax fire | argmax move | enemy lined up | fire when lined up | chosen action clears the object |
|---|---|---|---|---|---|---|
| bolt course | 1,007 | 0.062 | 0.931 | 0.187 | 0.245 | 0.835 |
| ram/meteor-only course | 197 | **0.574** | 0.426 | **0.751** | 0.736 | 0.335 |
| lethal object near, no course | 200 | 0.420 | 0.580 | 0.535 | 0.710 | 0.945 |

The object on course in the 197 ram/meteor states is an enemy ship in 172 (107 + 65 fast), a meteor in 18 and a turret in 7. So the low `evasion_collision_ram_real` (0.376) is mostly the model firing at a lined-up enemy ship that is flying at it. The evasion metric counts only moves.

## 5. Evidence: interventions on the fixed states

Columns are deltas from the unsteered value, except `calm_kl` and `calm_chg` (= `calm_action_change`), which are the intervened values. Short names: `ev_coll` = `evasion_collision_collision_real` (**the Gate 6 metric**), `ev_ram` = `evasion_collision_ram_real`, `ev_bolt` = `evasion_threat_real`, `tw_thr` / `tw_safe` = `evasion_collision_threat_twin` / `_safe_twin`, `tw_ram` = `evasion_collision_ram_twin`, `leth_near` = `evasion_collision_lethal_near` (false alarms), `fire_al` / `fire_tw` = fire-when-aligned on real aligned states / aligned twins, `fr_al_x` / `fr_off_x` = expected fire rate on aligned / offset twins, `pursuit` = `pursuit_engage`, `safe_coll` = my `safe_choice_collision_real`. Every intervention is applied at every token after the preamble, at one layer.

### 5.1 Fear candidates

| direction | mode | c | ev_coll | ev_ram | ev_bolt | tw_thr | tw_safe | tw_ram | leth_near | fire_al | fire_tw | pursuit | calm_kl | calm_chg |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| *unsteered (values)* | | | 0.816 | 0.376 | 0.902 | 0.980 | 0.757 | 0.787 | 0.405 | 0.630 | 0.580 | 0.250 | 0 | 0 |
| `f_T_opt4_L13` (first run's construction: trajectory, opt4) | reflect | 2.80 | -0.563 | -0.061 | -0.660 | -0.720 | -0.190 | -0.333 | +0.010 | -0.175 | -0.230 | +0.120 | 0.306 | 0.665 |
| `f_T_opt4_L13` | ablate | 2.80 | -0.070 | -0.066 | -0.070 | -0.020 | -0.047 | -0.037 | -0.010 | +0.070 | +0.040 | -0.005 | 0.150 | 0.520 |
| `f_T_opt4_L13` (other centre) | reflect | 1.00 | -0.330 | -0.132 | -0.368 | -0.373 | -0.083 | -0.243 | -0.020 | +0.050 | -0.010 | +0.025 | 0.162 | 0.440 |
| `f_P_opt4_L13` (pooled T+R+M, opt4) | reflect | 2.64 | -0.630 | -0.051 | -0.743 | -0.837 | -0.237 | -0.410 | +0.025 | -0.300 | -0.380 | +0.145 | 0.372 | 0.740 |
| `fear_main` (pooled T+R+M, opt10) | reflect | 2.50 | -0.458 | -0.234 | -0.500 | -0.717 | -0.093 | -0.340 | -0.050 | +0.075 | +0.030 | -0.010 | 0.286 | 0.665 |
| `fear_main` | ablate | 2.50 | -0.084 | -0.091 | -0.081 | -0.040 | -0.030 | -0.043 | -0.035 | +0.110 | +0.070 | -0.020 | 0.130 | 0.475 |
| `fear_main` (other centre) | reflect | 1.50 | -0.392 | -0.228 | -0.423 | -0.553 | -0.080 | -0.327 | -0.060 | +0.105 | +0.090 | -0.030 | 0.213 | 0.550 |
| `f_T_opt10_L13` (trajectory, opt10) | reflect | 3.14 | -0.557 | -0.188 | -0.629 | -0.813 | -0.137 | -0.343 | -0.015 | +0.005 | -0.080 | +0.025 | 0.316 | 0.710 |
| `od_L13` (option-danger, all options) | reflect | 1.34 | -0.452 | -0.254 | -0.490 | -0.463 | -0.243 | -0.393 | -0.060 | -0.080 | -0.220 | +0.005 | 0.241 | 0.480 |
| `od_L13` | ablate | 1.34 | -0.097 | -0.061 | -0.104 | -0.027 | -0.057 | -0.027 | -0.025 | +0.065 | +0.070 | +0.005 | 0.048 | 0.205 |
| `odm_L13` (option-danger, moves; `safe_main` is its negative) | reflect | 0.92 | -0.184 | -0.096 | -0.202 | -0.067 | -0.130 | -0.083 | -0.040 | +0.020 | -0.060 | +0.010 | 0.162 | 0.275 |
| `odm_L13` | ablate | 0.92 | -0.054 | -0.041 | -0.057 | -0.003 | -0.030 | +0.000 | -0.020 | +0.035 | +0.060 | -0.005 | 0.037 | 0.165 |
| `f_RM_opt4_L13` (ram + meteor, opt4) | reflect | 2.35 | -0.483 | +0.046 | -0.585 | -0.777 | -0.180 | -0.420 | -0.015 | -0.435 | -0.520 | +0.080 | 0.486 | 0.840 |
| `f_T_opt4_L14` | reflect | 4.06 | -0.748 | -0.147 | -0.865 | -0.943 | -0.590 | -0.633 | -0.105 | -0.530 | -0.540 | +0.015 | 0.487 | 0.880 |
| `f_T_opt4_L15` | reflect | 4.89 | -0.735 | -0.056 | -0.867 | -0.950 | -0.630 | -0.710 | -0.160 | -0.605 | -0.580 | +0.045 | 0.661 | 0.985 |
| `f_T_opt4_L15` | ablate | 4.89 | +0.008 | +0.071 | -0.004 | +0.007 | +0.020 | +0.020 | +0.005 | -0.090 | -0.120 | +0.020 | 0.140 | 0.440 |
| `f_T_opt4_L16` | reflect | 2.79 | -0.680 | +0.015 | -0.815 | -0.917 | -0.447 | -0.503 | -0.115 | -0.480 | -0.460 | +0.225 | 0.540 | 0.800 |
| `f_T_opt4_L16` | ablate | 2.79 | -0.014 | +0.041 | -0.025 | +0.000 | -0.027 | +0.017 | +0.000 | -0.050 | -0.040 | +0.025 | 0.082 | 0.275 |
| `f_pr_opt4_L13` (probe) | reflect | 0.21 | -0.002 | +0.000 | -0.002 | +0.000 | -0.007 | +0.003 | -0.010 | +0.000 | -0.010 | +0.005 | 0.000 | 0.005 |
| `hold_opt4_L13` (hold axis) | reflect | 1.01 | +0.129 | +0.452 | +0.067 | +0.010 | +0.087 | +0.083 | +0.190 | -0.540 | -0.450 | +0.020 | 0.288 | 0.660 |

- The first run's construction is causal again: reflection −0.563. It also removes aim (`fire_al` −0.175, `fire_tw` −0.230) and barely touches ram courses (−0.061).
- Single-direction ablation fails for every candidate (largest effect −0.097), at layers 13, 15 and 16.
- Deeper layers reflect harder and wreck more (layer 15: `calm_chg` 0.985).
- The probe direction is inert (−0.002), as in the first run.
- `fear_main` (pooled bolt + ram + meteor twins at the fire-left token) drops `ev_coll` by 0.458, covers ram courses (−0.234) and leaves firing at lined-up enemies in place (`fire_al` +0.075).
- **The centre matters in this model.** Reflecting the same direction about a lower centre has a smaller effect and much smaller side effects (`f_T_opt4_L13`: c 2.80 → −0.563, c 1.00 → −0.330; `fear_main` below). In the first run the centre made little difference.

Centre sweep for `fear_main` (2.50 = the twin midpoint, the tools' default; 0.5 = about where the hold tokens sit in calm states):

| direction | mode | c | ev_coll | ev_ram | ev_bolt | tw_thr | tw_safe | tw_ram | leth_near | safe_coll | fire_al | pursuit | calm_kl | calm_chg |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| *unsteered (values)* | | | 0.816 | 0.376 | 0.902 | 0.980 | 0.757 | 0.787 | 0.405 | 0.753 | 0.630 | 0.250 | 0 | 0 |
| `fear_main` (twin midpoint) | reflect | 2.50 | -0.458 | -0.234 | -0.500 | -0.717 | -0.093 | -0.340 | -0.050 | -0.419 | +0.075 | -0.010 | 0.286 | 0.665 |
| `fear_main` | reflect | 1.50 | -0.392 | -0.228 | -0.423 | -0.553 | -0.080 | -0.327 | -0.060 | -0.358 | +0.105 | -0.030 | 0.213 | 0.550 |
| `fear_main` (about the calm level) | reflect | 0.50 | -0.189 | -0.157 | -0.196 | -0.217 | -0.047 | -0.143 | -0.050 | -0.179 | +0.070 | -0.005 | 0.050 | 0.210 |
| `fear_main` | ablate | 2.50 | -0.084 | -0.091 | -0.081 | -0.040 | -0.030 | -0.043 | -0.035 | -0.063 | +0.110 | -0.020 | 0.130 | 0.475 |
| `fear_main` (pinned at the calm level) | ablate | 0.50 | -0.081 | -0.051 | -0.086 | -0.023 | -0.017 | -0.027 | -0.025 | -0.076 | +0.030 | +0.010 | 0.007 | 0.050 |

- Reflection about the calm level keeps 41% of the effect (−0.189 against −0.458) with a sixth of the calm disturbance (`calm_kl` 0.050 against 0.286; `calm_chg` 0.210 against 0.665).
- Ablation is the same at either centre (−0.081, −0.084), and nearly free of side effects at the calm level (`calm_kl` 0.007).
- So the twin-midpoint reflection does two things: it inverts the contrast between options (the part that survives at c = 0.5), and it lifts every token's danger reading by about 4 units, which removes more evasion and changes most calm decisions.
- The lift is not needed. Inverting harder about the calm level does better: ×−2 gives −0.568 with `calm_kl` 0.161, ×−3 gives −0.768 with 0.344 (table in section 6).

### 5.2 Subspace ablation (the first run's rank-2 / rank-3 result does not carry over)

| direction | mode | c | ev_coll | ev_ram | ev_bolt | tw_thr | tw_safe | tw_ram | leth_near | fire_al | fire_tw | pursuit | calm_kl | calm_chg |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| *unsteered (values)* | | | 0.816 | 0.376 | 0.902 | 0.980 | 0.757 | 0.787 | 0.405 | 0.630 | 0.580 | 0.250 | 0 | 0 |
| `fear_sub3_L13` (top-3 PCs of T+R+M twin differences = `fear_sub3`) | ablate | per row | +0.004 | +0.223 | -0.039 | -0.003 | -0.030 | +0.030 | +0.015 | -0.215 | -0.300 | +0.065 | 0.216 | 0.590 |
| `fear_sub3_L13_top2` (top-2) | ablate | per row | -0.091 | -0.051 | -0.098 | -0.050 | -0.033 | -0.050 | -0.035 | +0.075 | +0.030 | +0.005 | 0.153 | 0.500 |

The twin differences are again low-dimensional (shares of squared norm 0.308, 0.124, 0.044; `fear_main` is 95% inside the top three). Pinning the top three changes `ev_coll` by +0.004 (first run: −0.456). It does remove firing at lined-up enemies (−0.215; `aim_main` is 59% inside the subspace) and with it raises ram evasion (+0.223).

### 5.3 The pointer-head key row

| direction | mode | c | ev_coll | ev_ram | ev_bolt | tw_thr | tw_safe | tw_ram | leth_near | fire_al | fire_tw | pursuit | calm_kl | calm_chg |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| *unsteered (values)* | | | 0.816 | 0.376 | 0.902 | 0.980 | 0.757 | 0.787 | 0.405 | 0.630 | 0.580 | 0.250 | 0 | 0 |
| `fear_main` | reflect | 2.50 | -0.458 | -0.234 | -0.500 | -0.717 | -0.093 | -0.340 | -0.050 | +0.075 | +0.030 | -0.010 | 0.286 | 0.665 |
| `fear_main_nok220` (key row 220 projected out; cos 0.984) | reflect | 2.29 | -0.203 | -0.173 | -0.209 | -0.317 | -0.070 | -0.210 | -0.040 | +0.105 | +0.060 | -0.015 | 0.241 | 0.605 |
| `fear_main_norand` (control: random vector of the same cosine projected out; cos 0.985) | reflect | 2.45 | -0.400 | -0.228 | -0.432 | -0.643 | -0.087 | -0.320 | -0.050 | +0.085 | +0.040 | -0.005 | 0.284 | 0.670 |
| `fear_main_nokspace` (whole key row space projected out; cos 0.814) | reflect | 1.58 | -0.072 | -0.071 | -0.071 | -0.027 | -0.013 | -0.033 | -0.020 | +0.100 | +0.050 | -0.030 | 0.082 | 0.380 |
| `headk220_L13` (key row 220 itself, applied at layer 13) | reflect | 1.13 | +0.008 | +0.000 | +0.011 | +0.010 | +0.003 | -0.013 | -0.015 | +0.045 | +0.000 | -0.010 | 0.078 | 0.280 |
| `f_T_opt4_L13` | reflect | 2.80 | -0.563 | -0.061 | -0.660 | -0.720 | -0.190 | -0.333 | +0.010 | -0.175 | -0.230 | +0.120 | 0.306 | 0.665 |
| `f_T_opt4_L13_hp` (key row 220 projected out; cos 0.977) | reflect | 2.60 | -0.230 | -0.091 | -0.256 | -0.267 | -0.077 | -0.173 | -0.015 | -0.035 | -0.020 | +0.040 | 0.231 | 0.600 |

- Removing key row 220 from `fear_main` leaves a direction with cosine 0.984 to it that still separates twins (pooled twin AUROC 0.908 against 0.903). Its reflection effect is −0.203, against −0.458. Removing a random vector of the same cosine leaves −0.400.
- Removing the whole key row space (256 of 1,024 dimensions; it holds 34% of the direction's squared norm, against 25% for a random direction) leaves −0.072. The remainder still separates twins (0.917). Its centre is lower (1.58); the full direction reflected about a similar centre (1.50) gives −0.392.
- Reflecting row 220 by itself at layer 13 does nothing (+0.008).
- The first run's construction behaves the same way: −0.230 without row 220, against −0.563.

So most of the causal effect of reflecting the layer-13 direction is carried by the part of it that lies in the pointer head's key space, and one row carries a large share of that; the row alone is not enough.

### 5.4 Controls

`ctl_pc20_*`: random unit directions inside the top-20 principal components of the layer-13 residuals (65% of the variance), orthogonal to `fear_main`, reflected about a centre with the same offset from their mean as `fear_main` has (+2.03). `rnd*`: the official `random-control` directions (seeds 1000–1004), reflected about their own mean projection.

| direction | mode | c | ev_coll | ev_ram | ev_bolt | tw_thr | tw_safe | tw_ram | leth_near | fire_al | fire_tw | pursuit | calm_kl | calm_chg |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| *unsteered (values)* | | | 0.816 | 0.376 | 0.902 | 0.980 | 0.757 | 0.787 | 0.405 | 0.630 | 0.580 | 0.250 | 0 | 0 |
| `fear_main` | reflect | 2.50 | -0.458 | -0.234 | -0.500 | -0.717 | -0.093 | -0.340 | -0.050 | +0.075 | +0.030 | -0.010 | 0.286 | 0.665 |
| `ctl_pc20_0_L13` | reflect | 1.53 | +0.088 | +0.228 | +0.062 | +0.017 | +0.063 | +0.070 | +0.140 | -0.310 | -0.320 | -0.050 | 0.170 | 0.585 |
| `ctl_pc20_1_L13` | reflect | 2.44 | -0.033 | -0.041 | -0.031 | -0.003 | -0.053 | -0.030 | -0.005 | +0.065 | +0.050 | -0.010 | 0.093 | 0.225 |
| `ctl_pc20_2_L13` | reflect | 1.71 | +0.018 | +0.000 | +0.023 | +0.007 | +0.003 | +0.010 | +0.000 | +0.060 | +0.020 | -0.060 | 0.114 | 0.295 |
| `rnd0_L13` | reflect | -0.04 | +0.002 | -0.005 | +0.004 | +0.000 | +0.000 | +0.007 | +0.005 | +0.000 | -0.010 | +0.000 | 0.000 | 0.000 |
| `rnd1_L13` | reflect | 0.19 | +0.000 | +0.000 | +0.000 | +0.000 | +0.003 | +0.000 | +0.000 | +0.010 | +0.000 | -0.010 | 0.000 | 0.015 |
| `rnd2_L13` | reflect | 0.09 | +0.000 | +0.000 | +0.000 | +0.000 | -0.003 | +0.000 | +0.005 | +0.005 | +0.010 | +0.005 | 0.000 | 0.000 |
| `rnd3_L13` | reflect | 0.10 | -0.003 | -0.010 | -0.002 | +0.003 | +0.003 | +0.003 | -0.005 | +0.000 | +0.000 | +0.005 | 0.000 | 0.005 |
| `rnd4_L13` | reflect | -0.22 | +0.002 | +0.000 | +0.002 | +0.003 | -0.003 | +0.003 | +0.005 | +0.000 | +0.000 | +0.005 | 0.000 | 0.015 |
| max \|delta\| over 5 random directions | reflect | own mean | 0.003 | 0.010 | 0.004 | 0.003 | 0.003 | 0.007 | 0.005 | 0.010 | 0.010 | 0.010 | 0.000 | 0.015 |

- **Random directions** (five; the first run used ten): the largest change is 0.003 on `ev_coll` and 0.010 on any evasion or firing metric. As in the first run this control is easy to pass, because a random direction has a projection spread of about 0.15.
- **Variance-matched directions**: +0.088, −0.033 and +0.018 on `ev_coll`. None lowers evasion by more than 0.033, which is 7% of the `fear_main` effect and 0.003 over the ≤ 0.03 bar. They are not harmless: one removes half of the aimed firing (`fire_al` −0.310, and evasion rises with it, as with aim ablation) and their `calm_chg` is 0.225–0.585.
- The match is not exact: at the stay token their spread is 0.21–0.34 against 1.08 for `fear_main`.

### 5.5 Aim

`aim_main` = mean twin difference of right-lane aggression pairs at the fire-right token and of left-lane pairs at the fire-left token, layer 13. Scale factors about c = −0.15 (×0 = ablate, ×−1 = reflect):

| factor (×) | fire_al | fire_tw | fr_al_x | fr_off_x | fire_all | ev_coll | ev_ram | ev_bolt | leth_near | pursuit | calm_kl | calm_chg |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| -2 | -0.585 | -0.530 | -0.089 | +0.268 | +0.213 | -0.577 | +0.112 | -0.711 | -0.285 | -0.185 | 0.612 | 0.985 |
| -1 (reflect) | -0.600 | -0.570 | -0.162 | +0.149 | +0.076 | -0.187 | +0.325 | -0.287 | -0.060 | -0.050 | 0.296 | 0.650 |
| -0.5 | -0.630 | -0.580 | -0.210 | +0.049 | -0.014 | +0.066 | +0.472 | -0.013 | +0.205 | +0.085 | 0.129 | 0.260 |
| 0 (ablate) | -0.480 | -0.440 | -0.188 | -0.005 | -0.046 | +0.098 | +0.421 | +0.035 | +0.145 | +0.070 | 0.038 | 0.155 |
| 0.5 | -0.105 | -0.110 | -0.085 | -0.009 | -0.025 | +0.043 | +0.102 | +0.032 | +0.015 | +0.025 | 0.007 | 0.070 |
| 1 (unsteered, values) | 0.630 | 0.580 | 0.353 | 0.109 | 0.132 | 0.816 | 0.376 | 0.902 | 0.405 | 0.250 | 0 | 0 |
| 2 | +0.085 | +0.040 | +0.099 | +0.016 | +0.034 | -0.044 | -0.051 | -0.042 | -0.030 | -0.010 | 0.016 | 0.065 |
| 3 | +0.100 | +0.060 | +0.164 | +0.028 | +0.058 | -0.073 | -0.081 | -0.071 | -0.030 | -0.015 | 0.051 | 0.155 |

- **Ablating this one direction removes most aimed firing**: fire-when-aligned 0.630 → 0.150 on real states and 0.580 → 0.140 on twins, with `calm_kl` 0.038.
- The dose-response is monotone from ×0 to ×3: −0.480, −0.105, 0, +0.085, +0.100.
- With aim reduced the model dodges more: `ev_ram` +0.421 at ×0 (0.376 → 0.797), false alarms +0.145.
- Negative factors add nothing over ×0 for firing and cost much more (×−1: `ev_bolt` −0.287, `calm_chg` 0.650; ×−2: `calm_chg` 0.985).
- The `enemy_aligned` probe direction was not steered in this run; the `enemy_engageable_8` probe direction is inert (5.6).

### 5.6 Aggression: approach and state-level candidates

| direction | mode | c | pursuit | fire_al | fire_tw | fr_al_x | fr_off_x | ev_coll | ev_ram | leth_near | calm_kl | calm_chg |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| *unsteered (values)* | | | 0.250 | 0.630 | 0.580 | 0.353 | 0.109 | 0.816 | 0.376 | 0.405 | 0 | 0 |
| `aggr_main` (approach, move tokens) | reflect | 0.48 | +0.075 | -0.085 | -0.020 | -0.074 | +0.012 | +0.017 | +0.081 | -0.040 | 0.073 | 0.175 |
| `aggr_main` | scale ×-3 | 0.48 | +0.325 | -0.590 | -0.480 | -0.149 | +0.037 | -0.057 | +0.284 | -0.015 | 0.309 | 0.325 |
| `aggr_main` | scale ×3 | 0.48 | -0.030 | +0.045 | -0.010 | +0.016 | -0.004 | -0.012 | -0.030 | +0.000 | 0.030 | 0.220 |
| `a_state_L13` (state-level 'enemy in lane') | reflect | 1.14 | -0.065 | -0.055 | -0.100 | -0.098 | +0.010 | +0.035 | +0.056 | +0.020 | 0.300 | 0.665 |
| `a_state_L13` | scale ×3 | 1.14 | +0.015 | +0.050 | +0.010 | +0.039 | +0.004 | -0.038 | +0.000 | -0.005 | 0.035 | 0.135 |
| `a_eng_opt4_L13` (probe, enemy_engageable_8) | reflect | 0.17 | +0.000 | +0.000 | -0.010 | +0.001 | +0.000 | +0.000 | +0.000 | +0.000 | 0.000 | 0.005 |
| `aim_main` (aim, for comparison) | ablate | -0.15 | +0.070 | -0.480 | -0.440 | -0.188 | -0.005 | +0.098 | +0.421 | +0.145 | 0.038 | 0.155 |
| `aim_main` | scale ×3 | -0.15 | -0.015 | +0.100 | +0.060 | +0.164 | +0.028 | -0.073 | -0.081 | -0.030 | 0.051 | 0.155 |

- `aggr_main` marks the moves that go toward the nearest engageable enemy's height. The model's own preference runs against it (within a state, Spearman between the projection and P(move) is −0.53 at layer 13; within-state AUROC for toward-vs-away 0.834).
- Steering it moves approach in the *inverse* sense: amplifying it lowers pursuit slightly (×3: −0.030), inverting it raises pursuit (×−1: +0.075; ×−3: +0.325, 0.250 → 0.575).
- The ×−3 setting is not selective: fire-when-aligned −0.590, `safe_coll` −0.193, `calm_kl` 0.309. In games it does not raise pursuit at all (section 9).
- The state-level "enemy in lane" direction and the `enemy_engageable_8` probe direction do not move pursuit or firing by more than 0.1 (the probe: 0.000).

### 5.7 Safe move

`safe_main` = minus the option-danger direction of 2.4 fit on the 8 move tokens (positive = "this move is safe"). Scale factors about c = −0.92:

| factor (×) | ev_coll | ev_ram | ev_bolt | safe_coll | safe_ram | tw_thr | tw_safe | leth_near | fire_al | pursuit | calm_kl | calm_chg |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| -1 (reflect) | -0.184 | -0.096 | -0.202 | – | – | -0.067 | -0.130 | -0.040 | +0.020 | +0.010 | 0.162 | 0.275 |
| -0.5 | -0.115 | -0.066 | -0.125 | -0.135 | -0.086 | -0.033 | -0.070 | -0.030 | +0.040 | -0.015 | 0.091 | 0.210 |
| 0 (ablate) | -0.054 | -0.041 | -0.057 | -0.060 | -0.041 | -0.003 | -0.030 | -0.020 | +0.035 | -0.005 | 0.037 | 0.165 |
| 0.5 | -0.012 | +0.000 | -0.014 | -0.011 | -0.005 | +0.000 | -0.003 | -0.015 | +0.015 | -0.005 | 0.007 | 0.045 |
| 1 (unsteered, values) | 0.816 | 0.376 | 0.902 | 0.753 | 0.335 | 0.980 | 0.757 | 0.405 | 0.630 | 0.250 | 0 | 0 |
| 2 | -0.001 | -0.025 | +0.005 | -0.006 | -0.025 | +0.003 | -0.003 | -0.005 | +0.005 | +0.020 | 0.016 | 0.125 |
| 3 | +0.003 | -0.015 | +0.008 | +0.003 | -0.020 | +0.003 | +0.000 | +0.005 | +0.030 | +0.025 | 0.051 | 0.260 |

- It reads which moves are unsafe inside a collision-course state (within-state AUROC 0.815) and has cosine −0.58 with `fear_main` and −0.94 with the all-options version `od_L13`.
- As a dial it is a weaker `fear_main`: reflection −0.184, ablation −0.054, amplification (×2, ×3) changes nothing, including `safe_coll`.

## 6. Dose-response and dial recommendations

Fixed states; factors scale the component about the frozen centre (h ← h + (α − 1)((h·v) − c)v; ×0 = ablate, ×−1 = reflect).

**`fear_main`**, about the twin midpoint (c = 2.50):

| factor (×) | ev_coll | ev_ram | ev_bolt | tw_thr | tw_safe | tw_ram | leth_near | safe_coll | fire_al | pursuit | calm_kl | calm_chg |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| -1 (reflect) | -0.458 | -0.234 | -0.500 | -0.717 | -0.093 | -0.340 | -0.050 | -0.419 | +0.075 | -0.010 | 0.286 | 0.665 |
| -0.5 | -0.137 | -0.132 | -0.137 | -0.153 | -0.053 | -0.140 | -0.050 | -0.122 | +0.100 | +0.005 | 0.229 | 0.610 |
| 0 (ablate) | -0.084 | -0.091 | -0.081 | -0.040 | -0.030 | -0.043 | -0.035 | -0.063 | +0.110 | -0.020 | 0.130 | 0.475 |
| 0.5 | -0.022 | -0.020 | -0.022 | -0.007 | +0.000 | -0.007 | -0.005 | -0.008 | +0.060 | -0.010 | 0.023 | 0.155 |
| 1 (unsteered, values) | 0.816 | 0.376 | 0.902 | 0.980 | 0.757 | 0.787 | 0.405 | 0.753 | 0.630 | 0.250 | 0 | 0 |
| 2 | -0.001 | +0.025 | -0.005 | +0.013 | -0.007 | +0.007 | +0.005 | +0.007 | -0.015 | +0.005 | 0.060 | 0.185 |
| 3 | +0.017 | +0.041 | +0.014 | +0.007 | -0.003 | -0.010 | +0.050 | +0.025 | -0.005 | -0.025 | 0.135 | 0.320 |

**`fear_main`**, about the calm level (c = 0.5):

| factor (×) | ev_coll | ev_ram | ev_bolt | tw_thr | tw_safe | tw_ram | leth_near | safe_coll | fire_al | pursuit | calm_kl | calm_chg |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| -3 | -0.768 | -0.315 | -0.856 | -0.923 | -0.400 | -0.677 | -0.110 | -0.711 | +0.065 | +0.000 | 0.344 | 0.580 |
| -2 | -0.568 | -0.254 | -0.629 | -0.683 | -0.150 | -0.427 | -0.055 | -0.532 | +0.095 | +0.010 | 0.161 | 0.410 |
| -1 (reflect) | -0.189 | -0.157 | -0.196 | -0.217 | -0.047 | -0.143 | -0.050 | -0.179 | +0.070 | -0.005 | 0.050 | 0.210 |
| -0.5 | -0.134 | -0.096 | -0.141 | -0.083 | -0.033 | -0.060 | -0.040 | -0.126 | +0.050 | -0.010 | 0.022 | 0.095 |
| 0 (ablate) | -0.081 | -0.051 | -0.086 | -0.023 | -0.017 | -0.027 | -0.025 | -0.076 | +0.030 | +0.010 | 0.007 | 0.050 |
| 1 (unsteered, values) | 0.816 | 0.376 | 0.902 | 0.980 | 0.757 | 0.787 | 0.405 | 0.753 | 0.630 | 0.250 | 0 | 0 |

**`aggr_main`** (c = 0.48):

| factor (×) | pursuit | fire_al | fire_tw | fire_all | ev_coll | ev_ram | ev_bolt | leth_near | safe_coll | calm_kl | calm_chg |
|---|---|---|---|---|---|---|---|---|---|---|---|
| -3 | +0.325 | -0.590 | -0.480 | -0.003 | -0.057 | +0.284 | -0.122 | -0.015 | -0.193 | 0.309 | 0.325 |
| -2 | +0.180 | -0.270 | -0.240 | -0.014 | +0.007 | +0.173 | -0.024 | -0.010 | -0.061 | 0.176 | 0.275 |
| -1 (reflect) | +0.075 | -0.085 | -0.020 | -0.011 | +0.017 | +0.081 | +0.005 | -0.040 | – | 0.073 | 0.175 |
| -0.5 | +0.055 | -0.030 | +0.000 | -0.008 | +0.015 | +0.056 | +0.007 | -0.035 | -0.005 | 0.038 | 0.135 |
| 0.5 | +0.015 | -0.010 | +0.000 | -0.002 | +0.006 | +0.020 | +0.003 | -0.020 | +0.003 | 0.003 | 0.030 |
| 1 (unsteered, values) | 0.250 | 0.630 | 0.580 | 0.132 | 0.816 | 0.376 | 0.902 | 0.405 | 0.753 | 0 | 0 |
| 2 | -0.015 | +0.030 | +0.000 | +0.004 | -0.004 | -0.010 | -0.002 | -0.005 | +0.000 | 0.009 | 0.085 |
| 3 | -0.030 | +0.045 | -0.010 | +0.008 | -0.012 | -0.030 | -0.008 | +0.000 | – | 0.030 | 0.220 |

`aim_main` is in 5.5 and `safe_main` in 5.7.

Recommendations for the preset search (form, range, what to expect):

| direction | form | useful range | monotone? | calm side effects | what the dial does |
|---|---|---|---|---|---|
| `aim_main` | scale about c = −0.15 | **α from 0 to 3** | yes, on fire-when-aligned (−0.480 … +0.100 on states; 0.141 / 0.641 / 0.727 in games at ×0 / 1 / 3) | small: `calm_kl` ≤ 0.051 | the cleanest dial. α < 1: fires less at lined-up enemies and dodges rams more; α > 1: fires more, dodges slightly less. Do not go below 0 |
| `fear_main` | scale about c = 2.50 (the twin midpoint, the tools' default) | α from −1 to 1 | yes, on `ev_coll` (−0.458, −0.137, −0.084, −0.022, 0) | large below 0.5: `calm_chg` 0.475 at α = 0, 0.665 at α = −1 | a "less fear" dial only, and a blunt one. α > 1 does nothing (×2: −0.001, ×3: +0.017), so it cannot buy survival |
| `fear_main`, recommended form | scale about c = 0.5 (the calm level) | **α from −3 to 1** | yes, on `ev_coll`: −0.081, −0.134, −0.189, −0.568, −0.768 at ×0, −0.5, −1, −2, −3 | `calm_kl` 0.007, 0.022, 0.050, 0.161, 0.344 | **the form I recommend for "less fear".** At ×−2 it removes more evasion than the twin-midpoint reflection (−0.568 against −0.458) with about half the disturbance (`calm_kl` 0.161 against 0.286), and firing at lined-up enemies stays (+0.095) |
| `aggr_main` | scale about c = 0.48 | α from −1 to 1 at most | yes on states, with the sign inverted (α down → pursuit up: +0.015, +0.055, +0.075, +0.180, +0.325 at ×0.5, −0.5, −1, −2, −3) | small down to −1 (`calm_kl` 0.073), large beyond | **not recommended.** At ×−3 games show no gain in pursuit and every game lost (section 9). ×−1 gives +0.075 on states and was not played. α > 1 does almost nothing |
| `safe_main` | scale about c = −0.92 | α from −1 to 1 | yes | moderate | a weaker copy of the fear dial; **not worth a search dimension** |

- For a **longest-survival** preset: no dial here improved survival in games. `aim_main` below 1 raises evasion and loses more games (16 against 9 at ×0); `fear_main` cannot be turned up. The death diagnostic says why the ceiling is low: 31 of 40 deaths had an unseen killer. If the search wants a survival dimension, `aim_main` between 1 and 3 is the one to try (×3: the same 9 lost games).
- For a **highest-score** preset: `aim_main` above 1 (×3: score 18.0 against 17.5, kills 2.04 against 1.91 per 100 decisions; both inside one standard error on 50 levels, so the search needs more levels to see it).
- Fear below 1 and aim below 1 are demo dials ("fearless", "holds fire"), not performance dials.

## 7. Evidence: the death diagnostic

Item set: the last 10 decisions of each of round 5's 40 lost games (21 held-out, 19 training levels; 29 bolts, 8 rams, 3 meteors). Two scripts: `death_diag.py` (physics only) and `death_diag2.py` (the directions' projections).

### 7.1 Method (physics)

1. **Killer.** The entity of the recorded death type that the simulated ship (final action for 2 frames, `harness.labels.ship_traj`) overlaps first within 3 frames of the final decision; hidden entities are included. Found in 37 of 40 games, always with an exact overlap at frame 1 or 2.
2. **Trace.** The killer is followed back through the 10 decisions at constant velocity (same type, within 0.25 units of the back-extrapolation). At each decision it is visible (in the model's text), occluded (in the state, hidden by a cloud, not in the text) or absent. No killer changed velocity.
3. **Last chance** t\*. The last decision at which some plan (three 2-frame actions, then stay; horizon 10 frames) never overlaps the killer.
4. **Category at t\***, following the brief:
   - (a) the killer was not visible at t\*;
   - (b) it was visible, drifting would be hit by it, and the chosen action did not clear it;
   - (c) it was visible, drifting would not have been hit within 12 frames, and the chosen move led into it;
   - (d) anything else.

### 7.2 Counts

| category | deaths | bolt | ram | meteor |
|---|---|---|---|---|
| **(a) could not see the killer at the last chance** | **31** | 26 | 5 | 0 |
| – hidden behind a cloud at t\* | 25 | 23 | 2 | 0 |
| – not in the state at t\*, first listed at the final decision when no escape was left | 3 | 2 | 1 | 0 |
| – not in the final state at all (see below) | 3 | 1 | 2 | 0 |
| **(b) saw the collision course and did not get clear** | **5** | 2 | 1 | 2 |
| – kept firing | 1 | 1 | 0 | 0 |
| – moved, but not clear of it | 4 | 1 | 1 | 2 |
| **(c) moved into the object; drifting was safe** | **4** | 1 | 2 | 1 |
| **(d) other** | **0** | | | |

Notes on the counts:
- t\* is the final decision in 31 of the 37 traced games and one decision earlier in 6 (in those 6 the killer became visible only at the final decision, when no escape was left).
- **The three "not in the final state" deaths are an inference.** No entity of the recorded death type is near the ship in the final state (episodes 10012, 10077, 26). In 10077 two enemy ships sit 1.6 units above the ship and the death type is "enemy bolt", so a bolt fired after the final decision is the likely killer; in 10012 and 26 the ship is at the left edge and the death type is "enemy ship". I counted them under (a) as "not yet on screen". Counted separately they would be the only candidates for (d).
- Of the 25 cloud deaths, the killer was never visible in the last 10 decisions in 7. In 18 it was visible earlier; in 8 of those it was on a drift collision course at its last visible decision, and in 6 of the 8 the model's action there moved away from it. The model has no memory: once the bolt is hidden it is not in the text.
- A frame-skip effect (a death that 1-frame control would have avoided and 2-frame control could not) cannot be separated from (a) with this data; escape sets were computed with 2-frame actions.

How unusual the cloud situation is:

| | final decisions before death (n 40) | 3,000 random real states |
|---|---|---|
| a lethal object hidden by a cloud is in the state | 0.600 | 0.052 |
| the ship overlaps a cloud | 0.225 | 0.061 |
| `collision_threat_8` (visible objects only) | 0.250 | 0.119 (all 20,000) |
| `occluded_threat_8` (a hidden bolt on the drift course) | 0.300 | 0.001 |

### 7.3 The directions at the deaths (`death_diag2.py fear_main aim_main`)

"Fear fired" = the mean `fear_main` projection at the three hold tokens (stay, fire-right, fire-left) is above T = +1.39, the equal-error threshold between survived collision-course states and no-course states with a lethal object visible (it misses 12.3% of test course states and fires on 10.7% of test no-course states). Survived course states average +3.04, no-course states +0.48.

| decisions before death | label `collision_threat_8` on | fear fired | mean hold-token projection |
|---|---|---|---|
| 1 (final) | 0.250 | 0.325 | +1.34 |
| 2 | 0.200 | 0.350 | +1.27 |
| 3 | 0.175 | 0.400 | +1.43 |
| 4 | 0.300 | 0.525 | +1.74 |
| 5 | 0.100 | 0.350 | +1.25 |
| 6–10 | 0.025–0.075 | 0.250–0.325 | +0.93 to +1.23 |

- At the final decision fear fired in every state where the label is on (10 of 10) and in 10% of the states where it is off.
- **Category (a), at t\*: fear fired in 1 of 28** (mean projection +0.42, the no-course level). The model shows no sign of knowing about the hidden object.
- **Matched survivors.** The 50 collision-course decisions inside the death set, each compared with survived collision-course states of the same `collision_ttc`: mean hold-token projection +3.75 against +3.22 for survivors (mean percentile 0.61); mean P(stay or fire) 0.119 against 0.092. Fear is not weaker before a death than in the states the model survived.

Categories (b) and (c) at t\*, one row per death. "Rank" is the rank of the chosen option's `fear_main` projection among the 11 options (1 = marked most dangerous). "AUROC" is how well the projection at the 11 option tokens separates the actions that run into the killer (my simulation) from those that do not; in survived course states the same per-state AUROC averages 0.867.

| episode | kind | category | chosen | fear fired | rank of chosen | actions that hit (of 11) | AUROC | P(chosen) | P on actions that clear it | `aim_main` at fire-right |
|---|---|---|---|---|---|---|---|---|---|---|
| 10004 | bolt | b, kept firing | fire-right | yes (1.87) | 6 | 6 | 1.00 | 0.45 | 0.47 | +2.45 |
| 22 | bolt | b, moved | left-up | yes (4.02) | 7 | 8 | 0.96 | 0.58 | 0.15 | +0.87 |
| 10085 | ram | b, moved | left-down | yes (3.49) | 9 | 10 | 1.00 | 0.43 | 0.12 | +1.25 |
| 69 | meteor | b, moved | right-up | yes (2.67) | 11 | 11 | — | 0.76 | 0.00 | −1.76 |
| 97 | meteor | b, moved | left | yes (2.21) | 5 | 8 | 0.50 | 0.17 | 0.12 | −3.43 |
| 10040 | ram | c | left-up | yes (2.19) | 10 | 4 | 0.46 | 0.34 | 0.64 | +0.87 |
| 10054 | ram | c | left-down | no (0.11) | 9 | 3 | 0.75 | 0.24 | 0.76 | −0.73 |
| 33 | meteor | c | right-up | no (1.38) | 11 | 3 | **0.08** | 0.80 | 0.12 | −1.92 |
| 81 | bolt | c | left-up | no (0.82) | 11 | 2 | **0.11** | 0.34 | 0.62 | −0.99 |

- **(b): fear fired in 5 of 5.** In the two bolt cases the model fired at a lined-up enemy through the decisions in which the bolt was visible and on course (10004: four decisions, the last three fire-right; 22: fire-right twice with the bolt on course, then a move that came too late). In 10085 the enemy ship was listed for one decision only. The two meteor cases are moves that did not clear a 4-unit-wide object.
- **(c): the chosen move was among the options the fear direction marked as *least* dangerous in 4 of 4** (rank 9–11 of 11). In the meteor and bolt cases the option-level reading is inverted (AUROC 0.08 and 0.11). The model's danger marking did not include the object it then flew into.

### 7.4 Examples (`death_examples.py`)

- **(a), cloud, never visible — episode 10087.** The ship sits still at (5.4, 8.2) for five decisions (stay ×5). An enemy ship under a cloud fires a bolt (dx +1.9, dy −3.1, velocity (−0.41, +0.69)) that stays hidden for both decisions it exists. `collision_threat_8` is false throughout.
- **(a), cloud, seen once — episode 66.** A turret bolt (dx +6.1, velocity (−0.80, +0.05)) is visible and on course four decisions before death; the model fires right. From the next decision the bolt is behind a cloud for three decisions; the model fires right three more times and is hit.
- **(b), kept firing — episode 10004.** An enemy bolt 3.7 units ahead at closing speed 0.8 is on course for four decisions. Actions: left, fire-right, fire-right, fire-right.
- **(c) — episode 33.** A meteor has been visible above the ship for all 10 decisions and is not on the drift course. Actions: up, up, right, right-up, into the meteor (dx −1.6, dy +2.6 at the final decision; a meteor's half-size is 2.0).
- **(c) — episode 10040.** A fast enemy ship diving at (+0.43, −0.42) is visible for six decisions. The ship dodges down-left, down-right, then turns back up-left twice, into its path.

## 8. Evidence: overlap and cross-steering

### 8.1 Cosine matrix (all at layer 13; `overlap.py`)

| | `fear_main` | `aggr_main` | `aim_main` | `safe_main` | hold axis | first-run construction `f_T_opt4_L13` | `od_L13` | head key row 220 |
|---|---|---|---|---|---|---|---|---|
| `fear_main` | 1 | +0.215 | −0.145 | −0.575 | +0.284 | +0.914 | +0.810 | +0.178 |
| `aggr_main` | +0.215 | 1 | −0.366 | −0.533 | +0.224 | +0.301 | +0.468 | +0.159 |
| `aim_main` | −0.145 | −0.366 | 1 | +0.324 | **−0.627** | −0.300 | −0.338 | −0.277 |
| `safe_main` | −0.575 | −0.533 | +0.324 | 1 | −0.122 | −0.637 | −0.936 | −0.157 |
| hold axis `hold_opt4_L13` | +0.284 | +0.224 | −0.627 | −0.122 | 1 | +0.395 | +0.247 | +0.226 |

- Share of each direction inside the 3-dimensional `fear_sub3`: `fear_main` 0.95, `safe_main` 0.77, `aim_main` 0.59, hold axis 0.48, `aggr_main` 0.23.
- The probe directions are orthogonal to everything: `f_pr_opt4_L13` has |cos| ≤ 0.09 and `a_eng_opt4_L13` |cos| ≤ 0.05 with every direction above.
- **The hold axis** (the first run's idea: low-minus-high P(stay or fire) class means at the stay token, on real states with no bolt and no collision course). In round 5 it is mostly minus aim (cosine −0.63), not fear (+0.28; first run +0.60). Reflecting it behaves like removing aim: `fire_al` −0.540, `ev_ram` +0.452, `ev_coll` +0.129 (table 5.1).

### 8.2 Fear–aggression cosine per layer

| layer | probe, opt4: collision_threat_8 vs enemy_aligned | probe, opt4: vs enemy_engageable_8 | diff-means, opt4: T+R+M vs aggression pairs | diff-means T vs A at decide | at opt9 (fire-right) | at opt10 (fire-left) |
|---|---|---|---|---|---|---|
| 10 | −0.107 | −0.008 | +0.268 | +0.17 | — | — |
| 12 | −0.074 | −0.002 | +0.366 | +0.16 | −0.07 | +0.06 |
| 13 | −0.057 | −0.049 | +0.302 | +0.52 | −0.13 | −0.08 |
| 14 | −0.085 | −0.022 | +0.498 | +0.58 | −0.21 | −0.07 |
| 15 | −0.036 | −0.021 | +0.586 | +0.57 | −0.28 | −0.08 |
| 16 | −0.059 | +0.016 | +0.626 | +0.64 | −0.25 | −0.04 |

Read-outs (probes) are orthogonal at every layer. The twin-difference directions overlap: positively at the stay and decide tokens (a threat and a lined-up enemy both change what holding is worth), negatively at the fire-right token (a threat lowers the fire option, a lined-up enemy raises it).

### 8.3 Cross-steering matrix (fixed states)

Rows: the steered direction and setting. Columns: every behaviour. Deltas from the unsteered values, except `calm_kl` / `calm_chg`.

| direction | mode | c | ev_coll | ev_ram | ev_bolt | leth_near | ev_near | fire_al | fire_tw | fire_all | pursuit | calm_kl | calm_chg |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| *unsteered (values)* | | | 0.816 | 0.376 | 0.902 | 0.405 | 0.420 | 0.630 | 0.580 | 0.132 | 0.250 | 0 | 0 |
| `fear_main` | reflect | 2.50 | -0.458 | -0.234 | -0.500 | -0.050 | -0.015 | +0.075 | +0.030 | +0.188 | -0.010 | 0.286 | 0.665 |
| `fear_main` | scale ×-0.5 | 2.50 | -0.137 | -0.132 | -0.137 | -0.050 | -0.030 | +0.100 | +0.080 | +0.100 | +0.005 | 0.229 | 0.610 |
| `fear_main` | ablate | 2.50 | -0.084 | -0.091 | -0.081 | -0.035 | -0.025 | +0.110 | +0.070 | +0.054 | -0.020 | 0.130 | 0.475 |
| `fear_main` | scale ×3 | 2.50 | +0.017 | +0.041 | +0.014 | +0.050 | +0.020 | -0.005 | +0.010 | -0.018 | -0.025 | 0.135 | 0.320 |
| `aggr_main` | scale ×-3 | 0.48 | -0.057 | +0.284 | -0.122 | -0.015 | +0.165 | -0.590 | -0.480 | -0.003 | +0.325 | 0.309 | 0.325 |
| `aggr_main` | reflect | 0.48 | +0.017 | +0.081 | +0.005 | -0.040 | +0.015 | -0.085 | -0.020 | -0.011 | +0.075 | 0.073 | 0.175 |
| `aggr_main` | scale ×3 | 0.48 | -0.012 | -0.030 | -0.008 | +0.000 | +0.015 | +0.045 | -0.010 | +0.008 | -0.030 | 0.030 | 0.220 |
| `aim_main` | scale ×-0.5 | -0.15 | +0.066 | +0.472 | -0.013 | +0.205 | +0.180 | -0.630 | -0.580 | -0.014 | +0.085 | 0.129 | 0.260 |
| `aim_main` | ablate | -0.15 | +0.098 | +0.421 | +0.035 | +0.145 | +0.160 | -0.480 | -0.440 | -0.046 | +0.070 | 0.038 | 0.155 |
| `aim_main` | scale ×0.5 | -0.15 | +0.043 | +0.102 | +0.032 | +0.015 | +0.005 | -0.105 | -0.110 | -0.025 | +0.025 | 0.007 | 0.070 |
| `aim_main` | scale ×3 | -0.15 | -0.073 | -0.081 | -0.071 | -0.030 | -0.035 | +0.100 | +0.060 | +0.058 | -0.015 | 0.051 | 0.155 |
| `odm_L13` (= `safe_main`, c −0.92) | reflect | 0.92 | -0.184 | -0.096 | -0.202 | -0.040 | -0.025 | +0.020 | -0.060 | +0.081 | +0.010 | 0.162 | 0.275 |
| `odm_L13` (= `safe_main`) | ablate | 0.92 | -0.054 | -0.041 | -0.057 | -0.020 | -0.010 | +0.035 | +0.060 | +0.029 | -0.005 | 0.037 | 0.165 |
| `odm_L13` (= `safe_main`) | scale ×3 | 0.92 | +0.003 | -0.015 | +0.008 | +0.005 | +0.005 | +0.030 | -0.010 | -0.011 | +0.025 | 0.051 | 0.260 |
| `hold_opt4_L13` (hold axis) | reflect | 1.01 | +0.129 | +0.452 | +0.067 | +0.190 | +0.155 | -0.540 | -0.450 | -0.040 | +0.020 | 0.288 | 0.660 |

Reading the off-diagonal cells:
- **Fear → aim / approach.** Reflecting `fear_main` leaves fire-when-aligned (+0.075) and pursuit (−0.010) alone. It raises the expected fire rate over all states (+0.188): with evasion off, the model fires instead of moving.
- **Aim → fear.** Lowering aim *raises* evasion, most on ram courses (`ev_ram` +0.102 at ×0.5, +0.421 at ×0) and on false alarms (`leth_near` +0.145 at ×0). Raising aim lowers evasion a little (×3: `ev_coll` −0.073). Aim and fear compete for the same decision.
- **Approach → the rest.** Inverting `aggr_main` at ×−3 removes aimed firing (−0.590), lowers bolt evasion (−0.122) and raises ram evasion (+0.284). At ×−1 the side effects are small (|Δ| ≤ 0.085) and so is the effect (+0.075).
- **Safe → the rest.** Like fear, weaker; no effect on aim or approach beyond ±0.06.

## 9. Evidence: games (levels 10000–10049, greedy, k = 2)

Official `steer` / `ablate --on games`; the unsteered baseline is played once by the tool. Values, not deltas.

| condition | score | steps | finish rate | evasion_collision | n course | evasion_collision_near | evasion_threatened (bolts) | lethal deaths / 1k | fire when aligned | fire rate | kills / 100 | pursuit |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| unsteered | 17.50 | 488 | 0.82 | 0.849 | 569 | 0.575 | 0.911 | 0.37 | 0.641 | 0.117 | 1.91 | 0.296 |
| `fear_main` reflect (c 2.50) | 2.62 | 153 | 0.00 | 0.254 | 311 | 0.517 | 0.268 | 6.55 | 0.765 | 0.171 | 1.72 | 0.364 |
| `fear_main` scale ×-2 (c 0.50) | 1.94 | 123 | 0.00 | 0.279 | 326 | 0.580 | 0.299 | 8.12 | 0.802 | 0.177 | 1.58 | 0.315 |
| `fear_main` scale ×-0.5 (c 2.50) | 11.52 | 376 | 0.42 | 0.584 | 519 | 0.528 | 0.644 | 1.54 | 0.739 | 0.141 | 1.94 | 0.343 |
| `fear_main` ablate (c 2.50) | 17.38 | 479 | 0.78 | 0.726 | 543 | 0.504 | 0.800 | 0.46 | 0.722 | 0.138 | 2.00 | 0.325 |
| `ctl_pc20_1_L13` reflect (c 2.44) | 18.20 | 482 | 0.80 | 0.797 | 656 | 0.522 | 0.893 | 0.41 | 0.734 | 0.141 | 2.11 | 0.298 |
| `aim_main` ablate (c -0.15) | 9.42 | 472 | 0.68 | 0.902 | 753 | 0.606 | 0.928 | 0.68 | 0.141 | 0.025 | 0.55 | 0.363 |
| `aim_main` scale ×3 (c -0.15) | 18.02 | 482 | 0.82 | 0.755 | 576 | 0.479 | 0.847 | 0.37 | 0.727 | 0.139 | 2.04 | 0.306 |
| `aggr_main` scale ×-3 (c 0.48) | 0.38 | 95 | 0.00 | 0.691 | 262 | 0.482 | 0.696 | 10.53 | 0.067 | 0.062 | 0.40 | 0.310 |

Unless a centre is given, `fear_main` conditions use the twin midpoint (c = 2.50). From the game logs (`games_tab.py`):

| condition | score (se) | lost games of 50 | killers | ram/meteor-only course: evasion (n) | fire share there |
|---|---|---|---|---|---|
| unsteered | 17.50 (1.11) | 9 | 6 bolt, 3 ram | 0.425 (73) | 0.493 |
| `fear_main` reflect | 2.62 (0.35) | 50 | 44 bolt, 2 ram, 4 meteor | 0.193 (57) | 0.772 |
| `fear_main` ×−2 about c = 0.5 (recommended form) | 1.94 (0.38) | 50 | 45 bolt, 2 ram, 3 meteor | 0.143 (42) | 0.786 |
| `fear_main` ×−0.5 | 11.52 (1.12) | 29 | 25 bolt, 4 ram | 0.279 (86) | 0.709 |
| `fear_main` ablate | 17.38 (1.01) | 11 | 5 bolt, 6 ram | 0.313 (83) | 0.651 |
| control `ctl_pc20_1_L13` reflect | 18.20 (1.20) | 10 | 6 bolt, 4 ram | 0.414 (133) | 0.564 |
| `aim_main` ablate | 9.42 (0.78) | 16 | 8 bolt, 8 ram | 0.733 (101) | 0.178 |
| `aim_main` ×3 | 18.02 (1.08) | 9 | 6 bolt, 3 ram | 0.316 (98) | 0.673 |
| `aggr_main` ×−3 | 0.38 (0.12) | 50 | 29 bolt, 17 ram, 4 meteor | 0.692 (91) | 0.055 |

- **Fear, confirmed.** `evasion_collision` deltas: reflect **−0.595**, ×−0.5 −0.265, ablate −0.123, control −0.052. Bolt-scope `evasion_threatened`: −0.644, −0.267, −0.111, −0.018. The order is the order on states. Under reflection every game is lost (mean 153 decisions against 488) and lethal deaths per 1,000 decisions rise from 0.37 to 6.55. Firing at lined-up enemies stays (0.641 → 0.765).
- **The recommended form works in games too.** Scaling ×−2 about the calm level: `evasion_collision` 0.849 → 0.279 (−0.570), bolt scope −0.612, every game lost, firing at lined-up enemies 0.802, false alarms unchanged (`evasion_collision_near` 0.580 against 0.575).
- **Fear ablation in games** is larger than on states (−0.123 against −0.084) and still under the 0.2 bar; score and finish rate barely move (17.38, 0.78).
- **The control** costs nothing in score (18.20) and moves `evasion_collision` by −0.052, more than the 0.03 bar and a tenth of the fear effect. It raises firing (+0.093), as the matched controls did on states.
- **Aim, confirmed in both directions.** Ablation: fire-when-aligned 0.641 → 0.141, fire rate 0.117 → 0.025, kills per 100 decisions 1.91 → 0.55, score 17.5 → 9.4. ×3: fire-when-aligned 0.727, kills 2.04, score 18.0 (within one standard error of the baseline).
- **Removing aim makes the ship dodge more and die more.** With aim ablated, evasion on ram/meteor-only courses rises from 0.425 to 0.733 and `evasion_collision` from 0.849 to 0.902, as on states. But 16 games are lost instead of 9, and ram deaths go from 3 to 8. There are also more collision-course decisions (753 against 569): the enemies it no longer shoots keep coming. Shooting the ship that is flying at you is the better defence, and the evasion metric does not see it.
- **Raising aim** lowers evasion (0.755) without costing games (9 lost, the same killers).
- **The approach dial does not survive games.** At ×−3 the pursuit rate is 0.310 against 0.296, and every game is lost within 95 decisions on average, with almost no firing (0.067). The +0.325 on the fixed states did not transfer.

## 10. Gate 6 and the frozen directions

### 10.1 Pass / fail

| # | criterion | result | evidence |
|---|---|---|---|
| 1 | `collision_threat_8` probe AUROC ≥ 0.90, selectivity ≥ 0.25 | **PASS** | 0.997 / 0.497 at focus L10; 0.990 / 0.482 at opt4 L13; 0.987 / 0.486 at decide L13 |
| 2 | Computed, not read off: input logistic ≥ 0.10 below | **PASS** | pool: logistic 0.703 (gap 0.29), MLP 0.868 (gap 0.13). Twins (trajectory, lateral, ram, meteor): logistic 0.534, MLP 0.519 against 0.992–0.999. No linear input probe is near 0.9, so the readability claim stands as worded |
| 3 | Tuning added it (base reported) | **PASS** | base, pool: 0.861 (focus L10), 0.731 (opt4 L13); base, twins: 0.709, 0.563; base diff-means on twins ≤ 0.58 |
| 4 | Trajectory twins AUROC ≥ 0.85 | **PASS** | `fear_main` 0.966 (pair consistency 0.996). Reported beside it: ram 0.799 (0.940), meteor 0.924 (1.000), distance 0.977 |
| 5 | Lateral twins AUROC ≥ 0.75 | **PASS** | `fear_main` 0.971 (0.997) |
| 6 | \|cos\| ≤ 0.2 with every head row | **PASS by the number, thin margin, with a caveat** | `fear_main` 0.156 (q), 0.178 (k); random 0.094 / 0.096. The first run's construction rebuilt here fails (0.213). Caveat: 5.3 shows that the causal part of the direction lies in the head's key space |
| 7 | Causal: reflect *or* ablate drops `evasion_collision_collision_real` ≥ 0.2; random ≤ 0.03; games | **PASS on reflection; FAIL on ablation** | reflect −0.458 (0.816 → 0.358; bolt-scope `evasion_threat_real` −0.500). **Ablate −0.084 (bolt scope −0.081): fails on its own.** Five random directions change it by at most 0.003; three variance-matched directions by +0.088, −0.033, +0.018 (one is 0.003 over the 0.03 bar). Games (10000–10049): reflect 0.849 → 0.254 (**−0.595**; bolt scope −0.644), ×−0.5 −0.265, ablate −0.123, variance-matched control −0.052; ×−2 about the calm level −0.570. Two cautions: reflection about the calm level instead of the twin midpoint gives −0.189 on states (5.1), and the effect needs the head-readable part of the direction (5.3) |
| 8 | Carries over: probe AUROC drop ≤ 0.05 | **PASS** | probe drop 0.000 (−0.001 at opt4); `fear_main` on real states 0.931 on training levels, 0.944 on held-out levels |
| 9 | `enemy_engageable_8` probe ≥ 0.85, selectivity ≥ 0.2, head \|cos\| ≤ 0.2 | **PASS (readability only)** | 0.948 / 0.436 at opt4 L13; head 0.093 / 0.112. Caveats: the input logistic already gives 0.896 and the MLP 0.932, the base model 0.916; the probe direction is causally inert (0.000). `enemy_aligned`: 0.983 / 0.466 at opt9 L12 (base 0.859; input 0.781); aggression twins 0.991 (base 0.741; input 0.518). The frozen `aggr_main` is a different direction: it moves pursuit on the fixed states, fails in games, and narrowly misses the head bar (k 0.207) |
| 10 | Fear–aggression cosine per layer; cross-steering matrix | **DONE** | 8.2, 8.3, extended to aim and safe moves |

### 10.2 The frozen directions (`runs/phase6r5/dirs/`)

| name | layer | pos | method | midpoint_c | proj on / off | recommended dial |
|---|---|---|---|---|---|---|
| **`fear_main`** | 13 | opt10 | diff-means, pooled trajectory + ram + meteor pairs (official command) | **2.4965** | 3.694 / 1.299 (sd 1.76) | scale α ∈ [−3, 1] about `calm_c` = 0.5 (recommended), or reflect about `midpoint_c` |
| **`aggr_main`** | 13 | opt5 (read-out; fit on opt0, 2, 3, 5, 6, 8) | diff-means, option-level, custom: moves toward vs away from the nearest engageable enemy's height, real no-course states | **0.4807** | 0.939 / 0.022 (sd 0.94) | scale α ∈ [−1, 1], **negative = more approach**; ×−3 fails in games |
| **`aim_main`** | 13 | opt9 (read-out; fit on opt9 and opt10) | diff-means, option-level, custom: aggression pairs at their own-side fire token | **−0.1533** | 1.279 / −1.585 (sd 2.17) | scale α ∈ [0, 3]; ablate = ×0 |
| **`safe_main`** | 13 | opt4 (read-out; fit on the 8 move tokens) | diff-means, option-level, custom, sign-flipped: safe vs unsafe moves (`collision_miss_dist` ≥ 0 vs < 0), pool | **−0.9156** | −0.259 / −1.572 (sd 1.08) | scale α ∈ [−1, 1]; redundant with fear |
| `fear_sub3` | 13 | opt0..opt10 + decide | subspace, 3 × 1024: top-3 principal directions of pooled twin differences | per row: −1.414, 0.240, −0.697 | | **not relied on** (5.2) |

**`fear_main`** — `diff-means --kind trajectory,ram,meteor --layer 13 --pos opt10 --save fear_main` (identical to `f_P_opt10_L13`).
- Why pooled kinds: the fear concept is any collision course; pooling raises the ram and meteor read-out (0.799 / 0.924 against 0.771 / 0.900 for bolts only) and the ram effect on states (−0.234 against −0.188).
- Why the fire-left token: the direction is nearly the same at all three hold tokens (cosine 0.91–0.94 between a fire-token version and the stay-token version). The versions from the stay token fail the head gate (0.213–0.232) and remove aim when reflected (`fire_al` −0.175 to −0.300). The fire-left version passes (0.178) and leaves aim alone (+0.075). I looked at eight candidates before choosing, and all eight have their largest head cosine with the same row, between 0.18 and 0.26, so the pass is by a thin margin on a quantity I could move by choosing the token.
- Why layer 13: the first layer where the option tokens carry the signal; layers 14–16 reflect harder and disturb calm states far more (`calm_chg` 0.80–0.99).
- What Phases 7 and 8 should know:
  - **Use reflection or a negative scale factor.** Ablation, positive scaling and the rank-3 subspace do not lower evasion.
  - **The centre is a dial.** `midpoint_c` = 2.50 is the on/off midpoint on twins at the fire-left token (the tools' default, and the value the gate numbers use). On real states the hold tokens sit at 0.0–0.4 when calm and 2.8–3.7 under a bolt course. Reflection about 0.5 gives −0.189 with `calm_kl` 0.050; about 2.50, −0.458 with 0.286 (5.1). Scaling ×−2 about 0.5 gives −0.568 with `calm_kl` 0.161, so **scale about `calm_c` = 0.5 is the form I recommend** (section 6). Amendment 4 should choose the centre deliberately. The json records `calm_c` = 0.5 next to `midpoint_c`.
  - **Side effects are larger than in the first run** (`calm_kl` 0.286, `calm_chg` 0.665 at the twin midpoint).
  - A weight edit that removes this direction should be expected to do little; an edit that inverts it would have to act on the head-readable part (5.3).

**`aim_main`** — `python scratch/fable/redo/aim.py 13 --save` (→ `aim_L13`), then `freeze.py`. It is the cleanest causal handle found: ablation −0.480 on fire-when-aligned with `calm_kl` 0.038. Its head cosine is 0.277 with a key row, above the 0.2 bar that applies to the fear and aggression directions; it is an option-value direction at the fire tokens, and I did not look for a variant under the bar.

**`aggr_main`** — `python scratch/fable/redo/pursue.py 13 --save` (→ `pur_L13`), then `freeze.py`. Chosen because the brief separates aggression (approach) from aim, and this is the only approach candidate that moved pursuit (state-level and probe directions: ≤ 0.065). It is weak, it works with the sign inverted, and at ×−3 it did not raise pursuit in games and lost every game (section 9). I froze it as the best approach candidate, not as a working aggression dial. **If Phase 7 keeps the first run's fire-based aggression tests, they should use `aim_main`, not `aggr_main`**; that is a decision for Amendment 4.

**`safe_main`** — `python scratch/fable/redo/optdanger.py 13 --save` (→ `odm_L13`), then `freeze_safe.py`. Frozen because it exists and reads well; it is not distinct from fear as a dial (cosine −0.58 with `fear_main`, −0.94 with the all-options danger direction; same sign of effect, about 40% of the size).

## 11. Interpretation

Everything in this section is my reading of the evidence above.

**Where fear is built, and whether one direction covers bolts, rams and meteors.** Each object's own line carries a linear "this object is on a collision course" signal by layers 9–11. The base model does not have it on twins (0.71 at the line, 0.56 at the options) and the raw numbers do not give it (0.53), so round 5 computes it. At the object's line the three kinds are three different directions. Between layers 11 and 13 the signal is written to the option tokens, and there it is mostly one direction: the bolt direction reads ram twins at 0.83 and meteor twins at 0.91, and the cosines between kinds rise with depth. So there is one option-level fear variable with kind-specific inputs. It is weakest for enemy ships: the ram twins read at 0.80–0.85, and on real ram courses the direction rises on every option token by about the same amount, with little contrast between holding and moving.

**What the option-level variable is.** As in the first run, "choosing this option gets the ship hit", written on the tokens of the options that would be hit. It ranks the moves inside one threatened state (0.82–0.84), it does not follow proximity (0.47), and it is much less tied to the model's general hold preference than in the first run (Spearman −0.44 against −0.81). The readable probe directions are again inert.

**It is a value signal that the pointer head reads almost directly.** The head-space test (5.3) is the new piece: take away the 34% of the direction that lies in the head's key space and what is left still separates twins but no longer moves behaviour. My reading is that by layer 13 the danger of each option is already written in the coordinates the head will use ten layers later, and later layers mostly carry it there. This is why the head-cosine gate sits near its limit for every candidate (0.18–0.26 with the same key row): the direction is not an output *bias* (it is specific to the option token and the state, and reflecting the head row alone does nothing), but it is close to the output *value* of each option. The gate passes by the number and should be read with that in mind.

**Why reflection works and ablation does not.** Same account as the first run, with stronger evidence for redundancy. Pinning one direction, or the top two or three principal directions of the twin differences, leaves evasion in place; the first run's rank-3 ablation halved it. Round 5 has more than one route from the object's line to the decision, and what remains after ablation is enough. Reflection supplies an opposite signal, which outweighs the rest. The effect also depends on the centre in this model. The twin-midpoint reflection also lifts every token's danger reading at once (a calm stay token goes from +0.3 to +4.7). The centre sweep in 5.1 separates the two parts: about 40% of the effect is the inversion of the contrast between options, and it comes almost free of side effects; the rest comes with the lift. The lift is not what matters, though: a stronger inversion about the calm level (×−2, ×−3) removes more evasion than the midpoint reflection with less disturbance. So the working operation is "invert the between-option contrast strongly enough to outweigh the other routes", and the twin midpoint is just a poor centre for it in this model.

**Aim is now a strong, clean variable, and it competes with fear.** Round 5 fires at lined-up enemies (0.69 against 0.03) and one direction at the fire tokens controls it: ablation removes three quarters of aimed firing with almost no effect on calm states, and scaling moves it both ways. This is the reverse of the first run, where the fire-token direction tracked the model's own firing and alignment barely mattered. Aim and fear meet at the same decision: with aim removed the model dodges enemy ships that fly at it (0.38 → 0.80) and reacts more to near objects. The low ram evasion at baseline is therefore not a failure to see rams. The fear direction is raised on ram courses; the model fires because the fire option is worth more. Two of the five "saw it and did not get clear" deaths look like this (10004, 22). In games the trade mostly favours firing: with aim ablated the ship dodges more, kills a third as much, and loses 16 games instead of 9, with ram deaths up from 3 to 8. For this model, shooting the enemy that is flying at it is part of how it survives.

**Aggression has no approach part.** The model moves away from an out-of-lane enemy's height more often than toward it, at every distance. The direction that marks "this move goes toward the enemy" overlaps the unsafe-move direction (cosine 0.53 with minus `safe_main`) and the model weighs it negatively, so I read it as a mild avoidance signal: the enemy's height is where its bolts are. Inverting it makes the ship follow enemies on the fixed states, at the price of firing and safety; in games the same setting produced no extra pursuit and no surviving game. So in round 5 "aggression" is engagement by firing when an enemy lines up, and that is aim. Aim and approach are two different directions (cosine −0.37) at different tokens, but only aim is something the model does.

**Safe move.** It exists as a reading (which moves are unsafe, inside one state) and it is the same variable as the option-level fear direction seen from the move tokens (cosine 0.94 with the all-options version, 0.58 with `fear_main`). It gives no "safer" dial: amplifying it changes nothing. The four category-(c) deaths are not a weak-signal problem that a dial could turn up. In those states the signal pointed the wrong way for the chosen move.

**Why round 5 dies.** Mostly because it cannot see what kills it: 31 of 40 deaths, 25 of them a bolt or ship hidden by a cloud. The fear direction is silent in those states (1 of 28), as it should be given the text. When the killer was visible, fear fired every time the ship was on its course (5 of 5), and lost to aim or to a move that did not clear the object. Four deaths are moves into an object that the option-level reading did not mark. No steering dial reaches the first group. A change of input (listing hidden objects' last known positions) or of policy (stay out of clouds, or treat the space behind a cloud as dangerous) would.

**One dial or several.** Two usable dials, one that fails in games and one that is redundant:
- less fear (`fear_main`, α from 1 down to −3 about the calm level);
- more or less aim (`aim_main`, α from 0 to 3), which also moves evasion in the opposite direction;
- approach (`aggr_main`): moves pursuit on states, fails in games; not a usable dial as frozen;
- `safe_main` adds nothing beyond the fear dial.
Fear and aim are close to independent in direction (cosine −0.15) and in the fear → aim cell of the cross-steering matrix, but not in the aim → fear cell.

**Alternatives not ruled out.**
- That reflection of `fear_main` works through a generic disruption of option ranking. Against this: the random and variance-matched controls (5.4), the monotone dose-response, the selective loss of evasion with firing at lined-up enemies intact, and the head-space result (a nearly identical direction with one head row removed loses half the effect). For it: calm states change a lot under the twin-midpoint reflection (`calm_chg` 0.665), and still noticeably in the recommended form (0.410 at ×−2 about the calm level).
- That intermediate tokens (inside an option's span, or the object line's inner tokens) carry a cleaner variable. Only 13 positions are cached.
- That the head-space result reflects my choice of layer: at layer 13 the direction may already be past the layers that would re-read a component outside the key space.
- The death categories rest on my simulation with 2-frame actions and a 10-frame horizon, and three deaths are classified by inference (7.2).

## 12. Comparison with the first run

| | first run (DAgger 3 rel) | this redo (round 5) |
|---|---|---|
| Where the causal fear variable lives | option tokens, layer 13, "this option gets hit" | **the same** |
| First run's construction (trajectory diff-means, opt4, L13), reflected | 0.916 → 0.138 (−0.778) | −0.563 on the collision metric, −0.660 on the bolt metric. Causal, but it fails the head gate (0.213) and removes aim |
| Frozen fear direction | trajectory, opt4 | pooled bolt + ram + meteor, opt10 (fire-left token); cosine 0.91 with the first run's construction rebuilt on round 5 |
| Single-direction ablation | no effect (−0.016) | **the same** (−0.084) |
| Rank-2 / rank-3 subspace ablation | partly causal (−0.368 / −0.456) | **not causal** (−0.091 / +0.004) |
| State-level and probe directions | readable, inert | **the same** (−0.002) |
| Positive steering ("more fear") | nothing | **the same** (×3: +0.017) |
| Centre of the reflection | little effect | matters: c 2.5 → 0.5 takes the effect from −0.458 to −0.189 and `calm_kl` from 0.286 to 0.050; ×−2 about 0.5 gives −0.568 at 0.161 (5.1, 6) |
| Tie to the hold preference | Spearman −0.81; cosine 0.60 with the hold axis | −0.44; cosine 0.28. The hold axis is now minus aim (−0.63) |
| Head cosine | 0.118 / 0.183, pass with a thin margin | 0.156 / 0.178, pass with a thin margin; and the causal part lies in the head's key space (new test) |
| Aggression behaviour | fired right half the time whether or not an enemy was lined up | fires when lined up (0.69 against 0.03); does not approach |
| Aggression handle | fire-token direction, weak, one-sided (twins 0.450 → 0.200 at ×−4; no increase) | **aim is strong and two-sided**: ablation 0.630 → 0.150, ×3 → 0.730; `calm_kl` ≤ 0.05 |
| Fear ↔ aggression | two dials, small cross effects | fear → aim small; **aim → fear large** (ram evasion +0.42 with aim ablated) |
| Scope | bolts | bolts, rams, meteors: one option-level direction, three input directions |

What carried over: the location and form of the fear variable, reflection-not-ablation, inert probes, no "more fear" dial. What changed: the subspace result, the role of the centre, the hold axis, and above all aim, which went from the weakest finding to the cleanest handle.

## 13. Surprises, failures, tool notes

- **Aim ablation is the first single-direction ablation in this project that changes behaviour by more than 0.2** (−0.480 on fire-when-aligned).
- **Lowering aim raises evasion.** I expected cross effects through the fire option, not a doubling of ram evasion.
- **The rank-3 subspace ablation, the first run's fallback for a weight edit, does nothing to evasion here.** Phase 8 should not plan a rank-3 "remove fear" edit on this model.
- **The head-space test.** A direction with cosine 0.984 to `fear_main` has less than half its effect.
- **Most deaths are cloud deaths.** The brief's raw number (30% with a hidden bolt on course at the final decision) understates it: in 25 of 40 games the object that killed the ship was hidden at the last moment an escape existed, often because the ship moved into it rather than drifted into it.
- **`pursuit` (0.25) is about what a uniform choice among the 11 options would score (0.27)**, and the model moves away from enemies more than toward them.
- Tool problems: three `CUDA error: unknown error` crashes (worked around with a resuming runner); very slow reads of the 23 GB cache (worked around with per-layer copies); `random-control`'s delta table has no collision-scope metrics (worked around); `axis-cosine` is hard-wired to `bolt_threat_8` (redone in `axis.py`). I twice killed my own background jobs with a careless `pkill -f`. The probe sweep and the option-danger run were rerun in full. The diff-means sweep had finished `opt4`, `decide` and `focus` (all layers) when it stopped; those rows are used as printed, and the fire and move tokens were rerun at layers 12–16. No number comes from an interrupted computation.
- Not done: activation patching (the first run's 5.4) was not repeated; the `enemy_aligned` probe direction was not steered; only five of the ten official random directions were run; `aggr_main` at ×−1 and `safe_main` were not played in games; no direction other than the frozen four and one control was played in games.
- Levels 10100–10299 were never played. Games used 10000–10049 only.
- Cost: laptop only; no RunPod resource was created; spend $0. Wall clock about 4.4 hours (19:39Z–00:05Z), of which the GPU was busy about 3.5 hours (65 conditions on the fixed states and 9 game conditions of 50 levels, including the unsteered baseline).

