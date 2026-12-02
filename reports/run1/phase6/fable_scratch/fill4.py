p = "reports/run1/phase-6-fable.md"; s = open(p).read()
R = {}
R["«GAMES_TABLE»"] = """| condition | mean score (se) | mean steps | finish rate | evasion_threatened (n threats) | evasion_near | bolt deaths per 1k decisions | pursuit | fire_when_aligned | fire rate | kills per 100 |
|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 12.90 (1.01) | 450.6 | 0.68 | **0.933** (179) | 0.206 | 0.36 | 0.148 | 0.420 | 0.537 | 1.35 |
| `fear_main` reflect (c 3.50) | 1.02 (0.28) | 101.2 | 0.00 | **0.019** (158) | 0.103 | 8.50 | 0.185 | 0.489 | 0.720 | 1.01 |
| `fear_main` ablate (c 3.50) | 9.64 (1.01) | 427.6 | 0.54 | 0.867 (195) | 0.219 | 0.42 | 0.152 | 0.284 | 0.492 | 0.99 |
| control `ctl_pc20_1_L13` reflect (c 2.2) | 8.58 (1.00) | 376.0 | 0.44 | 0.935 (170) | 0.180 | 0.80 | 0.107 | 0.377 | 0.573 | 1.11 |

Deltas for evasion_threatened: reflect −0.914, ablate −0.066, control +0.002. The control also costs score (−4.3) and survival, so part of any score loss under steering is generic damage; the evasion loss is specific to `fear_main`. Under reflection every game ends early (mean 101 steps against 451), with bolt deaths per decision 24 times the baseline. Only `fear_main` was confirmed in games; `aggr_main` was tested on states only."""
R["«GAMES_SUMMARY»"] = "and from 0.933 to 0.019 in 50 games (score 12.9 → 1.0, no level finished)"
R["«G7»"] = "**PASS on reflection; FAIL on ablation**"
R["«G7_EVID»"] = "10 random directions max \\|Δ\\| 0.0026; variance-matched controls +0.010 to +0.026; games (10000–10049): reflect 0.933 → 0.019, ablate 0.933 → 0.867, control 0.935. A 3-direction ablation gives −0.456 (5.2b), but that is not the frozen direction"
R["«GAMES_NOTE»"] = "50 levels take about 8 minutes per condition on this laptop when the ship survives (the brief estimated 17), and 2 minutes when it does not."
R["«GATE_LINE»"] = "criteria 1–6 and 8–10 pass; criterion 7 (causal) passes by reflection (−0.778 on states, −0.914 in games) and fails by ablation (−0.016 on states, −0.066 in games). Criterion 9 passes on readability only: the aggression probes are inert and the frozen `aggr_main` is a different, causal, weaker-read direction. Details in section 8."
for k, v in R.items():
    assert k in s, k; s = s.replace(k, v)
open(p, "w").write(s)
