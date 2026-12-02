p = "reports/run1/phase-6-fable.md"; s = open(p).read()
R = {}
R["«AGGR_EXTRA_ROWS»"] = """| `a_fire_L13` | 13 | scale ×3 | −0.45 | +0.020 | −0.020 | 0.366 / 0.218 | −0.025 | +0.013 | −0.015 | 0.055 | 0.075 |
| **`aggr_main`** (`a_fire_L13` minus fear and hold axes) | 13 | scale ×8 | −0.06 | +0.015 | −0.030 | 0.367 / 0.218 | −0.045 | +0.003 | −0.010 | 0.121 | 0.150 |
| `aggr_main` | 13 | scale ×3 | −0.06 | +0.000 | −0.020 | 0.342 / 0.208 | −0.025 | +0.000 | −0.010 | 0.011 | 0.060 |
| `aggr_main` | 13 | (×1 = baseline) | | 0 | 0 | 0.309 / 0.196 | 0 | 0 | 0 | 0 | 0 |
| `aggr_main` | 13 | ablate (×0) | −0.06 | −0.015 | −0.040 | 0.281 / 0.188 | +0.030 | +0.000 | +0.010 | 0.004 | 0.075 |
| `aggr_main` | 13 | reflect (×−1) | −0.06 | −0.065 | −0.060 | 0.251 / 0.181 | +0.045 | +0.013 | +0.025 | 0.016 | 0.140 |
| `aggr_main` | 13 | scale ×−4 | −0.06 | **−0.120** | **−0.250** | 0.203 / 0.179 | +0.105 | −0.010 | +0.040 | 0.126 | 0.325 |

For `aggr_main` the expected fire rate on aligned twins moves monotonically with the scale factor (0.203, 0.251, 0.281, 0.309, 0.342, 0.367 for ×−4, −1, 0, 1, 3, 8) while the offset twins barely move (0.179 to 0.218). The aligned-minus-offset gap goes 0.024, 0.070, 0.093, 0.113, 0.134, 0.149. At the argmax only the negative side shows: fire-when-aligned on twins falls from 0.450 to 0.200 at ×−4 and does not rise for positive factors."""
R["«CROSS_EXTRA»"] = """| `aggr_main` | scale ×−4 | fire (twin) **−0.250** | −0.120 | −0.250 | 0.203 / 0.179 | +0.105 | −0.010 | −0.007 | +0.023 | +0.040 | 0.126 |
| `aggr_main` | scale ×8 | fire (twin) −0.030 | +0.015 | −0.030 | 0.367 / 0.218 | −0.045 | +0.003 | −0.010 | −0.007 | −0.010 | 0.121 |"""
R["«AGGR_SUMMARY»"] = "scaling it moves the expected fire rate on aligned twins monotonically (0.203 at ×−4 to 0.367 at ×8, baseline 0.309) and at ×−4 removes alignment-contingent firing (fire-when-aligned on twins 0.450 → 0.200) with evasion unchanged (−0.010). It cannot raise argmax firing, and on real states it tracks the model's own fire preference, not alignment"
s = s.replace("- Steering aggression leaves evasion alone: every evasion delta for `aggr_main` is within ±0.025.", "- Steering aggression leaves evasion alone: every evasion delta for `aggr_main` is within ±0.04, and evasion under threat within ±0.013, even at ×−4.")
s = s.replace("aggression steering changes evasion by at most 0.025;", "aggression steering changes evasion under threat by at most 0.013;")
s = s.replace("leaves evasion alone (|Δ| ≤ 0.013) and calm states nearly untouched (calm_kl ≤ 0.016), and moves the expected fire rate on aligned twins monotonically with the scale factor (section 5.3). **The effect is small.** If Phase 7 needs a visible aggression effect, `a_fire_L13` is the stronger, entangled alternative, and that trade-off is Brad's call.",
              "leaves evasion under threat alone (|Δ| ≤ 0.013 at every factor tried) and moves the expected fire rate on aligned twins monotonically with the scale factor (section 5.3). **The effect is modest and one-sided at the argmax:** ×−4 removes alignment-contingent firing (twins 0.450 → 0.200, calm_kl 0.126); positive factors raise expected fire probability by up to 0.06 and do not change the argmax. Reflection alone (×−1) is weak (−0.060). Phase 7 should pre-register a scale factor, not reflection, for this direction.")
s = s.replace("«AGGR_INTERP»", "«AGGR_INTERP2»")
s = s.replace("Its causal effect is real but small: about 0.03–0.06 of expected fire probability on aligned twins across the scale range I tried, and the aligned-vs-offset gap moves from 0.113 to 0.070 under reflection.",
              "Its causal effect is real, monotone and modest: scaling moves the expected fire rate on aligned twins between 0.20 and 0.37 while offset twins stay at 0.18–0.22, and ×−4 switches off the extra firing at aligned enemies. It does not create more argmax firing.")
for k, v in R.items():
    assert k in s, k; s = s.replace(k, v)
# subspace section, inserted before 5.3
sub = """### 5.2b Subspace ablation (redundancy test)

`scratch/fable/subspace.py`: the same hook as `ablate`, pinning several orthonormal directions at once at layer 13 (each to its mean projection over train-split trajectory twins at the option and decide tokens). Values, not deltas.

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
«SUB2_ROWS»

The twin differences are low-dimensional: the top three principal directions hold 43.5%, 17.1% and 4.9% of their squared norm. Pinning those three removes about half of evasion under threat (0.916 → 0.460) and brings threat twins down to 0.460, below the unsteered safe twins (0.597). A control subspace with the same share of residual variance (and a quarter of `fear_main` inside it) changes evasion by −0.002. Side effects of the 3-direction ablation: evasion on safe twins and near-miss states also falls (0.597 → 0.253, 0.250 → 0.155) and fire-when-aligned rises (0.360 → 0.580).

"""
anchor = "### 5.3 Aggression candidates"
assert anchor in s; s = s.replace(anchor, sub + anchor)
open(p, "w").write(s)
