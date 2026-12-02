"""Gate 6 addendum: option-scope calibration on the Phase 6 fixed states (test-split levels; no reserved levels)."""
import json, time, numpy as np, yaml
from interp import steer as ST
y = yaml.safe_load(open("tests/causal_tests.yaml")); D = y["directions"]
def d(n): return np.load(D[n]["file"]), D[n]["mu"]
s = ST.load_scorer("starpilot")
base = ST.state_condition(s, "starpilot")
K = ["evasion_threat_real", "evasion_threat_twin", "evasion_safe_twin", "evasion_near", "fire_when_aligned_aligned",
     "fire_when_aligned_aligned_twin", "fire_rate_aligned_twin_exp", "fire_rate_offset_twin_exp", "pursuit_engage", "fire_rate_all_exp", "calm_kl", "calm_action_change"]
C = [("fear_main reflect", "fear_main", "reflect", 1.0), ("fear_main x-0.5", "fear_main", "scale", -0.5),
     ("aggr_main x-4", "aggr_main", "scale", -4.0), ("fear_sub3 ablate", "fear_sub3_L13", "ablate", 0.0),
     ("ctl7_fear reflect", "ctl7_fear_main", "reflect", 1.0), ("ctl7_aggr x-4", "ctl7_aggr_main", "scale", -4.0),
     ("ctl7_sub3 ablate", "ctl7_sub3", "ablate", 0.0)]
out = open("runs/phase6/calib_options.jsonl", "a")
print("baseline", {k: round(base[k], 3) for k in K if k in base}, flush=True)
for name, n, mode, a in C:
    t0 = time.time(); v, mu = d(n)
    m = ST.state_condition(s, "starpilot", 13, v, mode, a, mu, scope="options")
    r = dict(name=name, dir=n, mode=mode, alpha=a, mu=mu, scope="options",
             values={k: m.get(k) for k in K}, delta={k: (m[k] - base[k]) for k in K if k in base and k in m})
    out.write(json.dumps(r, default=float) + "\n"); out.flush()
    print(name, {k: round(v_, 3) for k, v_ in r["values"].items() if v_ is not None}, f"{time.time()-t0:.0f}s", flush=True)
