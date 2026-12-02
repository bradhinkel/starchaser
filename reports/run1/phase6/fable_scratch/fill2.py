p = "reports/run1/phase-6-fable.md"; s = open(p).read()
R = {}
R["«CTL_TABLE»"] = """Official random control (`random-control --layer 13 --mode reflect --n 10`): 10 random unit directions, each reflected about its own mean projection.

| metric | max \\|delta\\| over 10 random directions |
|---|---|
| evasion_threat_real | **0.0026** |
| evasion_threat_twin | 0.0033 |
| evasion_safe_twin | 0.0067 |
| evasion_near | 0.015 |
| fire_when_aligned (real) | 0.010 |
| fire_when_aligned (aligned twin) | 0.030 |
| pursuit_engage | 0.005 |

A random direction in 1024 dimensions has a projection spread of about 0.1–0.2, so reflecting it moves the residual very little; this control is easy to pass. A harder one (`scratch/fable/ctl.py`): random unit directions inside the top-20 principal components of the layer-13 residuals (71% of the variance), orthogonal to `fear_main` and the hold axis, reflected about a centre shifted above their mean by about the same offset `fear_main` has (+2.3):

| control | proj sd (all positions; `fear_main` = 0.91) | c | ev_real | ev_twin | ev_safe | ev_near | fire_al | fire_tw | pursuit | calm_kl | calm_chg |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `ctl_pc20_0_L13` | 0.77 | 3.2 | +0.010 | +0.003 | −0.063 | −0.060 | +0.130 | +0.070 | −0.080 | 0.060 | 0.200 |
| `ctl_pc20_1_L13` | 0.60 | 2.2 | +0.026 | +0.000 | −0.030 | −0.025 | +0.035 | −0.050 | −0.025 | 0.049 | 0.155 |
| `ctl_pc20_2_L13` | 0.57 | 2.1 | +0.026 | +0.000 | −0.010 | −0.005 | −0.035 | −0.080 | −0.020 | 0.053 | 0.165 |

None reduces evasion. These controls match the overall spread and the centre offset, but at the option tokens themselves their spread is 0.2–0.6 against 1.1–1.7 for `fear_main`, so the match is not exact. The two closest controls are in table 5.1: the bolt-free hold axis (same construction site, cosine 0.60 with `fear_main`, similar spread; −0.005) and the state-level threat direction (−0.016)."""
R["«CTL_SUMMARY»"] = "ten random directions move it by at most 0.003, three variance-matched directions by +0.01 to +0.03, the bolt-free hold axis by −0.005"
R["«ALT_CTL»"] = "The matched controls, the hold axis and the state-level direction all leave evasion alone, and the dose-response is monotone (×1: 0, ×0: −0.016, ×−0.5: −0.342, ×−1: −0.778), so I think this is unlikely; but no control matches the option-token spread of `fear_main` exactly."
for k, v in R.items():
    assert k in s, k; s = s.replace(k, v)
open(p, "w").write(s)
