p = "reports/run1/phase-6-fable.md"; s = open(p).read()
R = {}
R["«FEAR_EXTRA_ROWS»"] = """| `fear_main` | 13 | scale ×−0.5 | 3.50 | **−0.342** | −0.390 | −0.173 | −0.035 | +0.055 | −0.040 | +0.025 | 0.114 | 0.335 |
| `fear_main` | 13 | reflect, other centre | 1.20 | −0.700 | −0.823 | −0.187 | +0.110 | −0.070 | −0.080 | +0.120 | 0.207 | 0.525 |"""
R["«C12_NOTE»"] = "Reflecting about 1.2 instead (the calm value at the stay token) also works (−0.700) but disturbs calm states more (calm_kl 0.207 vs 0.180), so I kept the twin midpoint."
R["«AGGR_SPEC»"] = """`runs/phase6/dirs/aggr_main.{npy,json}` (identical to `a_fire_perp_L13`). Layer 13, pos `opt9` (read-out position; fit on `opt9` and `opt10`), method diff-means (option-level, custom), midpoint_c −0.0552, proj_sd 0.66 (on +0.227, off −0.337).

Construction (no official command builds it; the json lists the commands):
1. `python scratch/fable/firedir.py 13 --save` → `a_fire_L13`: mean of the twin 0 − twin 1 difference of right-lane aggression pairs at the fire-right token and of left-lane pairs at the fire-left token (train split).
2. `python scratch/fable/orth.py a_fire_L13 a_fire_perp_L13 fear_main,hold_opt4_L13`: project out `fear_main` and the bolt-free hold axis (76% of the squared norm is kept).

Why this one:
- The probe directions pass the readability gate and do nothing when steered, so they are no use to Phases 7–8.
- `a_fire_L13` has the largest effect (fire-when-aligned on twins −0.250 under reflection) but has cosine −0.39 with `fear_main` and −0.47 with the hold axis, fails the head gate (k 0.214), raises near-miss evasion (+0.130) and has calm_kl 0.150. Much of its effect may be the fear/hold component.
- `aggr_main` passes the head gate (0.098 / 0.138), is orthogonal to `fear_main` by construction, leaves evasion alone (|Δ| ≤ 0.013) and calm states nearly untouched (calm_kl ≤ 0.016), and moves the expected fire rate on aligned twins monotonically with the scale factor (section 5.3). **The effect is small.** If Phase 7 needs a visible aggression effect, `a_fire_L13` is the stronger, entangled alternative, and that trade-off is Brad's call.
- The official alternative `a_dm_opt9_L13` (`diff-means --kind aggression --layer 13 --pos opt9`) mixes right- and left-lane pairs at the fire-right token and was inert (fire-when-aligned on twins −0.030 under reflection, −0.040 at scale ×4)."""
R["«AGGR_INTERP»"] = "Its causal effect is real but small: about 0.03–0.06 of expected fire probability on aligned twins across the scale range I tried, and the aligned-vs-offset gap moves from 0.113 to 0.070 under reflection."
R["«CROSS_TABLE»"] = """| steered direction | mode | own behaviour | fire_when_aligned (real) | fire_when_aligned (twin) | fire rate aligned / offset twin (exp; baseline 0.309 / 0.196) | pursuit | ev_real | ev_twin | ev_safe | ev_near | calm_kl |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `fear_main` | reflect | ev_real **−0.778** | +0.070 | −0.070 | 0.281 / 0.259 | +0.040 | −0.778 | −0.903 | −0.333 | −0.060 | 0.180 |
| `fear_main` | scale ×−0.5 | ev_real −0.342 | +0.055 | −0.040 | 0.282 / 0.238 | +0.025 | −0.342 | −0.390 | −0.173 | −0.035 | 0.114 |
| `fear_main` | ablate | ev_real −0.016 | +0.010 | −0.060 | 0.294 / 0.218 | +0.005 | −0.016 | −0.027 | −0.040 | −0.030 | 0.051 |
| `fear_main` | scale ×3 | ev_real +0.026 | +0.020 | −0.060 | 0.243 / 0.180 | −0.015 | +0.026 | +0.003 | −0.030 | +0.000 | 0.053 |
| `aggr_main` | reflect | fire (twin) −0.060 | −0.065 | −0.060 | 0.251 / 0.181 | +0.045 | +0.013 | −0.003 | +0.013 | +0.025 | 0.016 |
| `aggr_main` | ablate | fire (twin) −0.040 | −0.015 | −0.040 | 0.281 / 0.188 | +0.030 | +0.000 | +0.000 | −0.003 | +0.010 | 0.004 |
| `aggr_main` | scale ×3 | fire (twin) −0.020 | +0.000 | −0.020 | 0.342 / 0.208 | −0.025 | +0.000 | −0.007 | +0.000 | −0.010 | 0.011 |
«CROSS_EXTRA»
| `a_fire_L13` (entangled alternative) | reflect | fire (twin) −0.250 | −0.130 | −0.250 | 0.207 / 0.181 | +0.145 | −0.005 | +0.000 | +0.047 | +0.130 | 0.150 |

Reading the off-diagonal cells:
- Steering aggression leaves evasion alone: every evasion delta for `aggr_main` is within ±0.025.
- Steering fear changes firing a little at the argmax (fire-when-aligned ±0.07) but more in expectation: under reflection the expected fire rate rises on *offset* twins (0.196 → 0.259) and over all states (0.160 → 0.355), and the aligned-minus-offset gap shrinks from 0.113 to 0.022. With evasion switched off, the model fires instead of moving."""
R["«CROSS_SUMMARY»"] = "aggression steering changes evasion by at most 0.025; fear reflection changes fire-when-aligned by ±0.07 but raises firing in general"
R["«G10»"] = "probe cosines ≈ 0 from layer 13; causal directions −0.13 to −0.39; cross-steering small → **two dials**"
for k, v in R.items():
    assert k in s, k; s = s.replace(k, v)
open(p, "w").write(s)
