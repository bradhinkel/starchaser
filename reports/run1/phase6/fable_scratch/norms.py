"""Residual norms and a direction's projection statistics by position on real states. usage: norms.py LAYER DIR..."""
import sys, numpy as np
from interp import probe as PB
L = int(sys.argv[1]); c = PB.Cache("starpilot", "steps")
idx = np.sort(np.random.default_rng(0).choice(len(c.meta), 3000, replace=False)); thr = c.y("bolt_threat_8")[idx]
X = {p: c.x(L, p, idx) for p in c.positions}
print(f"L{L} residual norm mean by position: " + " ".join(f"{p}:{np.linalg.norm(X[p], axis=1).mean():.1f}" for p in c.positions))
for d in sys.argv[2:]:
    v, info = PB.load_direction(d)
    print(f"{d} (c={info['midpoint_c']:+.2f}) proj mean no-threat / threat by position: " + " ".join(f"{p}:{(X[p][~thr] @ v).mean():+.2f}/{(X[p][thr] @ v).mean():+.2f}" for p in c.positions))
