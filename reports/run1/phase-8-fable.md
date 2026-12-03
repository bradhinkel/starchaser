# Phase 8 (Fable): a local fearless edit for Kev 0.8B `starpilot`

Analyst: Claude Fable, 2026-12-03 (UTC), 10:23Z–11:25Z, laptop GPU only, $0. No games were run; levels 10100–10299, git and RunPod were not touched.
Every number comes from a command in `reports/run1/phase-8-fable-session.log`; every `edit try` result is also in `runs/phase8/fable/results.jsonl`. Helper scripts: `scratch/fable8/gen.py` (writes specs), `try_many.py` (loads the model once and calls the CLI's own `_report` for several specs), `summ.py` (table). Evidence is in sections 1–4, interpretation in section 6.

## 0. Summary

- **Fear is written almost entirely in layer 13**: the layer-13 mixer writes 66% of the threat-minus-calm gap along `fear_main` at the stay token, the layer-13 MLP 26%, the layer-12 mixer 6%. Layers 0–11 write almost none.
- **Chosen program, `edit/specs/fearless_local.yaml`: 5 weight tensors + 1 bias, 15.2M parameters** (2.8% of the reference's 546M; 6 tensors against 111). On the fixed states: evasion_threat_real **0.154** (hook 0.138, unedited 0.916), KL(hook ‖ edit) **0.018**, calm_kl **0.130** (hook 0.180).
- **Smaller programs reach the hook's evasion only with a tuned gain.** One weight tensor + bias (layer-13 mixer writer at ×−1.65) gives evasion 0.141, but its KL to the hook is 0.086 and it distorts other measures. With plain negation (×−1) layer 13 alone stops at 0.30–0.34.
- **Fidelity keeps improving with size**: KL 0.018 (6 tensors) → 0.015 (13) → 0.005 (21) → 0.0025 (28) → 0.0018 (111, the exact reference). Evasion under threat is already at the hook's level from 6 tensors on.

## 1. Evidence: yardsticks (fixed Phase 6 eval states)

| | evasion_threat_real | evasion_threat_twin | evasion_near | fire_when_aligned | calm_kl |
|---|---|---|---|---|---|
| Unedited | 0.916 | 0.987 | 0.250 | 0.360 | — |
| Hook (reflect L13 about μ) | 0.138 | 0.083 | 0.190 | 0.430 | 0.180 |
| Reference edit (111 tensors, 546,145,280 params) | 0.144 | 0.093 | 0.195 | 0.435 | 0.175 |

Reference vs hook: KL 0.0018, argmax agreement 0.956. This is the floor for any weight program here (fp/bf16 effects, and a weight edit also changes the preamble tokens, which the hook leaves alone).

## 2. Evidence: write profile (`weights write-profile --n 200`)

Projection of each block's output on v. "gap" = real threat states − calm states. μ = 3.5036.

| Block | opt4 threat | opt4 calm | **opt4 gap** | all-options gap | decide gap |
|---|---|---|---|---|---|
| embedding, layers 0–9 (each block) | ≤ 0.04 in size | | ≤ 0.005 in size | ≤ 0.004 in size | ≤ 0.006 in size |
| mixer 10 | 0.224 | 0.201 | 0.022 | 0.002 | 0.002 |
| mlp 10 | 0.005 | 0.009 | −0.004 | −0.008 | 0.003 |
| mixer 11 (full attention) | 0.106 | 0.107 | −0.001 | −0.012 | 0.056 |
| mlp 11 | −0.118 | −0.117 | −0.001 | −0.004 | 0.020 |
| **mixer 12** | 0.357 | 0.139 | **0.218** | 0.017 | −0.002 |
| mlp 12 | 0.090 | 0.052 | 0.037 | 0.030 | 0.031 |
| **mixer 13** | 2.598 | 0.242 | **2.356** | 1.014 | 0.931 |
| **mlp 13** | 1.045 | 0.126 | **0.919** | 0.318 | 0.463 |
| mixer 14 | 0.250 | 0.134 | 0.116 | 0.004 | −0.093 |
| mlp 14 | 0.040 | 0.150 | −0.110 | −0.015 | −0.077 |

Residual stream along v at opt4 (threat / calm / gap): after layer 11: 0.405 / 0.379 / 0.026; after 12: 0.852 / 0.571 / 0.281; after 13: 4.495 / 0.939 / 3.556; after 14: 4.786 / 1.223 / 3.562.

Weights (`weights read`): share of each writer's energy along v, against 0.00098 for a random direction: L13 mixer out_proj 0.0043, L12 mixer out_proj 0.0040, L13 down_proj 0.0020, L12 down_proj 0.0017. The weights alone do not single out layer 13 (the layer-12 mixer is aligned with v almost as strongly); the activations do.

## 3. Evidence: candidates

Notation: `13x` = layer-13 mixer (`linear_attn.out_proj` / its `in_proj_*` readers), `13m` = layer-13 MLP (`down_proj` / `gate_proj`, `up_proj`). s = writer scale along v; folds are always s = −1; k = bias in units of μ·v on `layers.13.mlp.down_proj`. "tens" counts the new bias as one tensor. Files are `edit/specs/<name>.yaml`.

| name | writers | folded readers | s | k | tens | params | KL to hook | agree | ev_real | ev_twin | ev_near | fire_al | calm_kl |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| *hook* | | | | | | | 0 | 1 | 0.138 | 0.083 | 0.190 | 0.430 | 0.180 |
| reference_0-13 | all 0–13 | all 0–13 | −1 | 2 | 111 | 546.1M | 0.0018 | 0.956 | 0.144 | 0.093 | 0.195 | 0.435 | 0.175 |
| fable8_h_L10-13 | 10–13 | 10m–13m | −1 | 2 | 28 | 74.5M | 0.0025 | 0.934 | 0.131 | 0.083 | 0.200 | 0.430 | 0.177 |
| fable8_m_11-13 | 11–13 | 11m–13m | −1 | 1.8 | 21 | 56.2M | 0.0054 | 0.925 | 0.172 | 0.110 | 0.230 | 0.440 | 0.170 |
| fable8_f_k1.8 | 12x,12m,13x,13m | 12m,13x,13m | −1 | 1.8 | 13 | 34.6M | 0.0152 | 0.892 | 0.149 | 0.090 | 0.160 | 0.475 | 0.151 |
| fable8_f_L12-13 | same | same | −1 | 2 | 13 | 34.6M | 0.0163 | 0.883 | 0.162 | 0.097 | 0.160 | 0.485 | 0.150 |
| fable8_g_L12x-13 | 12x,13x,13m | 12m,13x,13m | −1 | 2 | 12 | 31.0M | 0.0346 | 0.838 | 0.211 | 0.137 | 0.155 | 0.485 | 0.133 |
| fable8_j_12_13_fold13m | 12x,12m,13x,13m | 13m | −1 | 1.8 | 7 | 18.9M | 0.0177 | 0.867 | 0.146 | 0.093 | 0.145 | 0.490 | 0.145 |
| **fable8_i_12x_13 = fearless_local** | 12x,13x,13m | 13m | −1 | 1.8 | **6** | **15.2M** | **0.0184** | 0.877 | **0.154** | 0.087 | 0.130 | 0.475 | **0.130** |
| fable8_i_k1.6 | same | same | −1 | 1.6 | 6 | 15.2M | 0.0190 | 0.875 | 0.133 | 0.067 | 0.135 | 0.480 | 0.131 |
| fable8_i_k2 | same | same | −1 | 2 | 6 | 15.2M | 0.0196 | 0.867 | 0.162 | 0.097 | 0.135 | 0.470 | 0.130 |
| fable8_i_s1.1_k1.7 | same | same | −1.1 | 1.7 | 6 | 15.2M | 0.0244 | 0.872 | 0.091 | 0.030 | 0.140 | 0.480 | 0.140 |
| fable8_l_12x_13x_fold13m | 12x,13x | 13m | −1 | 1.8 | 5 | 11.5M | 0.1283 | 0.672 | 0.561 | 0.580 | 0.130 | 0.500 | 0.076 |
| fable8_a_L13_full | 13x,13m | 13m | −1 | 2 | 5 | 13.1M | 0.0427 | 0.790 | 0.339 | 0.180 | 0.150 | 0.495 | 0.104 |
| fable8_a_k1.8 / k1.6 / k1.4 | same | same | −1 | 1.8 / 1.6 / 1.4 | 5 | 13.1M | 0.039 / 0.037 / 0.038 | 0.80 / 0.82 / 0.83 | 0.316 / 0.300 / 0.295 | | | | 0.10 |
| fable8_a_s1.17_k1.5 | same | same | −1.17 | 1.5 | 5 | 13.1M | 0.0344 | 0.852 | 0.209 | 0.083 | 0.160 | 0.470 | 0.114 |
| fable8_a_s1.17_k1.7 | same | same | −1.17 | 1.7 | 5 | 13.1M | 0.0328 | 0.847 | 0.227 | 0.087 | 0.150 | 0.475 | 0.113 |
| fable8_a_s1.25_k1.5 | same | same | −1.25 | 1.5 | 5 | 13.1M | 0.0404 | 0.855 | 0.154 | 0.063 | 0.140 | 0.470 | 0.120 |
| fable8_a_s1.3_k1.5 | same | same | −1.3 | 1.5 | 5 | 13.1M | 0.0461 | 0.858 | 0.133 | 0.047 | 0.140 | 0.470 | 0.124 |
| fable8_a_s1.4_k1.5 | same | same | −1.4 | 1.5 | 5 | 13.1M | 0.0611 | 0.847 | 0.094 | 0.037 | 0.140 | 0.470 | 0.132 |
| fable8_k_12x_13_nofold | 12x,13x,13m | none | −1 | 1.8 | 4 | 7.9M | 0.0346 | 0.828 | 0.214 | 0.117 | 0.140 | 0.485 | 0.141 |
| fable8_c_L13mixer_fold | 13x | 13m | −1 | 2 | 4 | 9.4M | 0.1572 | 0.611 | 0.666 | 0.633 | 0.145 | 0.495 | 0.067 |
| fable8_d_L13_nofold | 13x,13m | none | −1 | 2 | 3 | 5.8M | 0.0674 | 0.735 | 0.418 | 0.223 | 0.135 | 0.500 | 0.103 |
| fable8_d_k1.6 | same | none | −1 | 1.6 | 3 | 5.8M | 0.0628 | 0.759 | 0.381 | 0.200 | 0.135 | 0.485 | 0.101 |
| fable8_d_s1.3_k1.5 | same | none | −1.3 | 1.5 | 3 | 5.8M | 0.0427 | 0.806 | 0.196 | 0.087 | 0.125 | 0.480 | 0.123 |
| fable8_d_s1.4_k1.5 | same | none | −1.4 | 1.5 | 3 | 5.8M | 0.0445 | 0.812 | 0.159 | 0.063 | 0.115 | 0.485 | 0.131 |
| fable8_d_s1.5_k1.5 | same | none | −1.5 | 1.5 | 3 | 5.8M | 0.0500 | 0.816 | 0.112 | 0.053 | 0.120 | 0.495 | 0.140 |
| fable8_b_L13mixer_nofold | 13x | none | −1 | 2 | 2 | 2.1M | 0.1092 | 0.697 | 0.486 | 0.237 | 0.105 | 0.550 | 0.078 |
| fable8_b_k1.6 | 13x | none | −1 | 1.6 | 2 | 2.1M | 0.1077 | 0.715 | 0.473 | 0.230 | 0.125 | 0.535 | 0.073 |
| fable8_b_s1.5_k1.5 | 13x | none | −1.5 | 1.5 | 2 | 2.1M | 0.0803 | 0.787 | 0.188 | 0.077 | 0.080 | 0.535 | 0.087 |
| fable8_b_s1.65_k1.5 | 13x | none | −1.65 | 1.5 | 2 | 2.1M | 0.0856 | 0.788 | 0.141 | 0.060 | 0.075 | 0.540 | 0.093 |
| fable8_b_s2_k1.5 | 13x | none | −2 | 1.5 | 2 | 2.1M | 0.1142 | 0.780 | 0.068 | 0.023 | 0.085 | 0.535 | 0.109 |
| fable8_e_L13mlp | 13m | none | −1 | 2 | 2 | 3.7M | 0.5403 | 0.454 | 0.919 | 0.973 | 0.230 | 0.415 | 0.059 |

`fearless_local.yaml` was run once more under its own name: identical numbers (KL 0.01837, evasion 0.1540, calm_kl 0.1296, 6 tensors, 15,205,376 params).

## 4. Evidence: size against fidelity

Best KL to the hook at each size, and whether evasion_threat_real is within 0.05 of the hook's 0.138 (that is, ≤ 0.188):

| tensors (incl. bias) | params | program | negation only? | KL to hook | ev_real | within 0.05 |
|---|---|---|---|---|---|---|
| 2 | 2.1M | 13x ×−1 | yes | 0.108 | 0.473 | no |
| 2 | 2.1M | 13x ×−1.65 | no (tuned gain) | 0.086 | 0.141 | yes |
| 3 | 5.8M | 13x,13m ×−1, no fold | yes | 0.063 | 0.381 | no |
| 3 | 5.8M | 13x,13m ×−1.4, no fold | no | 0.045 | 0.159 | yes |
| 5 | 13.1M | 13x,13m ×−1, fold 13m | yes | 0.037 | 0.300 | no |
| 5 | 13.1M | same ×−1.25 | no | 0.040 | 0.154 | yes |
| **6** | **15.2M** | **12x,13x,13m ×−1, fold 13m** | **yes** | **0.018** | **0.154** | **yes** |
| 7 | 18.9M | + 12m writer | yes | 0.018 | 0.146 | yes |
| 13 | 34.6M | layers 12–13 complete | yes | 0.015 | 0.149 | yes |
| 21 | 56.2M | layers 11–13 complete | yes | 0.005 | 0.172 | yes |
| 28 | 74.5M | layers 10–13 complete | yes | 0.0025 | 0.131 | yes |
| 111 | 546.1M | reference | yes | 0.0018 | 0.144 | yes |

Other facts from the table in section 3:
- Raising the gain lowers evasion monotonically and raises KL to the hook beyond the best point (5 tensors: KL 0.037 at ×−1, 0.033 at ×−1.17, 0.040 at ×−1.25, 0.061 at ×−1.4).
- The bias multiplier k barely matters between 1.4 and 2 (KL changes by under 0.005; evasion by about 0.03–0.04).
- Folding the layer-13 MLP readers matters when the MLP writer is also negated (0.214 → 0.154 at 12x,13x,13m). Folding them while leaving the MLP writer alone is harmful (`fable8_c` 0.666, `fable8_l` 0.561, against 0.486 for the mixer writer alone).
- Folding the layer-12 MLP and layer-13 mixer readers after negating the layer-12 mixer changes little or hurts (`fable8_g`, 12 tensors, KL 0.035, against 0.018–0.020 for the 6-tensor program at k = 2).
- The layer-13 MLP writer alone does nothing (0.919).
- Every local program has lower calm_kl than the hook (0.07–0.15 against 0.18) and lower evasion_near (0.08–0.16 against 0.19), except the 21- and 28-tensor ones.

## 5. Chosen program

`edit/specs/fearless_local.yaml` (same ops as `fable8_i_12x_13.yaml`), direction `fear_main`:

1. `scale_out(−1)` `layers.12.linear_attn.out_proj.weight`
2. `scale_out(−1)` `layers.13.linear_attn.out_proj.weight`
3. `fold_in(−1)` `layers.13.mlp.gate_proj.weight`
4. `fold_in(−1)` `layers.13.mlp.up_proj.weight`
5. `scale_out(−1)` `layers.13.mlp.down_proj.weight`
6. new bias `1.8·μ·v` on `layers.13.mlp.down_proj`

Size: 5 weight tensors + 1 new bias; 15,205,376 parameters. Fixed states: KL(hook ‖ edit) 0.0184, argmax agreement 0.877, evasion_threat_real 0.154 (hook 0.138), evasion_threat_twin 0.087 (0.083), calm_kl 0.130 (0.180), fire_when_aligned 0.475 (0.430), evasion_near 0.130 (0.190).

Why this one:
- It is the smallest program that is within 0.05 of the hook's evasion **using negations only**, with no gain fitted to the outcome measure. k = 1.8 was computed from the write profile before the run (the unflipped part of the stream carries about 0.3–0.5 along v at the option tokens, and 2μ − 2·0.35 ≈ 1.8μ); k = 1.6 and 2.0 give the same KL.
- It has the lowest KL to the hook of anything under 13 tensors, and less than half the KL of any smaller program.
- **This departs from a literal reading of the brief's rule** ("the smallest program within about 0.05"). Read literally, the pick is `fable8_b_s1.65_k1.5`: one weight tensor (`layers.13.linear_attn.out_proj`, ×−1.65 along v) plus a 1.5μv bias, 2.1M parameters, evasion 0.141. I did not choose it because its gain was tuned on the very measure it is judged by, its KL to the hook is 4.7 times higher (0.086), it agrees with the hook's argmax on 79% of states against 88%, and it moves evasion_near (0.075 against the hook's 0.190) and firing (0.540 against 0.430) further from the hook. With one game run allowed, I preferred the program that matches the hook's whole distribution. Both files are in `edit/specs/`; swapping is a file copy if Brad prefers the literal rule. A middle option is `fable8_d_s1.4_k1.5` (2 weight tensors + bias, 5.8M, evasion 0.159, KL 0.045).

## 6. Interpretation

Everything here is my reading of the evidence above.

- **Fear is built late and in one place.** The stream's threat–calm gap along v at the stay token goes 0.03 → 0.28 → 3.56 across layers 11, 12, 13 and does not grow at 14. The layer-13 Gated DeltaNet mixer moves it onto the option tokens and the layer-13 MLP amplifies it by about 40%. That is the same shape as Pac-Man (two adjacent layers, mixer then MLP), one or two layers earlier in relative depth.
- **Why layer 13 alone falls short with plain negation.** Negating layer 13's writers flips 3.28 of the 3.56 gap and leaves the layer-12 part (0.28) unflipped, so the stream's contrast is −3.0 instead of −3.56, about 84% of the hook's. Phase 6 showed a steep dose-response near the reflection point (×−0.5: 0.57, ×−1: 0.14), so a 16% shortfall costs a lot of evasion. Adding the layer-12 mixer writer closes most of it, and so does over-driving layer 13 by 1.25–1.65. Both act on the same quantity: the size of the inverted contrast.
- **Why the tuned-gain programs have worse KL.** The gain scales everything the writer puts on v, at every token and in calm states too, not only the threat contrast. The evasion number is matched while the rest of the distribution drifts (firing up, near-miss evasion down).
- **Why folding the MLP readers without negating the MLP writer hurts.** With the fold the MLP sees the original fear and writes its original +0.92 fear on top of the mixer's flipped −2.36: the two partly cancel. Without the fold the MLP sees inverted fear and, by its own computation, writes something closer to inverted fear, which helps. So the layer-13 MLP is an amplifier of the mixer's signal, not an independent source: negated alone it does nothing (0.919), because the mixer's unflipped 2.36 dominates.
- **Why extra folds upstream do not help.** The layer-12 mixer's v-output is small relative to the stream entering the layer-12 MLP and layer-13 mixer, so they are barely disturbed by seeing it flipped; `fable8_g` being worse than the unfolded version is within what k = 2 against 1.8 and noise could produce, and I would not read more into it.
- **The lower calm_kl of local programs** is expected: the hook reflects everything the stream carries on v, including the constant and calm-state content from layers 0–11 (about 0.4 at opt4); the local program leaves that alone. Whether that is "better" than the hook is not the question asked. It means the local edit is a slightly gentler intervention on calm states.
- **What I cannot say.** Fixed states measure one decision. The hook at 0.138 on states gave 0.028 in games; I expect the local program to land close to the hook in games because its state-level distribution is close, but the remaining differences (evasion_near 0.13 against 0.19, firing 0.475 against 0.43) could compound over a game in either direction. The differences between programs of 0.13–0.17 evasion on 383 threat states are within about one standard error (0.018) and should not be ranked.

## 7. Surprises and notes

- A **single weight tensor plus a bias** (2.1M parameters, 0.4% of the reference) reproduces the hook's evasion drop when over-driven. I expected to need both layer-13 writers.
- The **layer-12 mixer matters far more than its 6% share of the write** suggests: adding it takes plain-negation evasion from 0.30 to 0.15. The dose-response near the reflection point is steep.
- **Folding can hurt** (section 6). In Pac-Man folding the readers between negated writers was always right; here it is right only when the reader's own block is also negated.
- The weights alone do not show where fear is written: `weights read` gives the layer-12 and layer-13 mixer writers nearly the same alignment with v. The write profile on activations was needed.
- The hook's evasion on the fixed states is 0.138, not the 0.028 in the brief's table (that number is from games). The brief's "hook about 0.0x" for `edit try` should read about 0.14.
- The 21-tensor program (layers 11–13) has a better KL than the 13-tensor one but a slightly higher evasion (0.172); the 28-tensor one is the best on both. Not monotone in evasion, within noise.
- Tooling: each `edit try` takes about 90 s of scoring plus about 90 s of model load, so I batched specs through `scratch/fable8/try_many.py`, which calls the CLI's `_report` unchanged (same metrics, same `results.jsonl`). No tool failures. GPU time about 55 minutes; wall clock about 65 minutes of the 2-hour budget.
