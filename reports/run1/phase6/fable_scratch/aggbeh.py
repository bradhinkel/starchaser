"""What does the model do differently when an enemy is moved into the firing lane? Mean action probabilities, twin 0 (in lane)
minus twin 1 (out of lane), aggression pairs, by side. Same for trajectory pairs for comparison."""
import json, numpy as np
from interp import probe as PB
c = PB.Cache("starpilot", "pairs"); m = c.meta
P = np.stack([np.asarray(json.loads(p) if isinstance(p, str) else p, float) for p in m.probs])
names = ["L-dn", "left", "L-up", "down", "stay", "up", "R-dn", "right", "R-up", "fireR", "fireL"]
def rep(kind, mask_fn, label):
    g = m[(m.kind == kind).to_numpy()].sort_values(["pair_id", "twin"]); a = g[g.twin == 0].index.to_numpy(); b = g[g.twin == 1].index.to_numpy()
    k = mask_fn(a)
    print(f"{label} (n={int(k.sum())}): TV mean {0.5 * np.abs(P[a[k]] - P[b[k]]).sum(1).mean():.3f}")
    print("   action     " + " ".join(f"{n:>6}" for n in names))
    print("   twin0 (on) " + " ".join(f"{x:6.3f}" for x in P[a[k]].mean(0)))
    print("   twin1 (off)" + " ".join(f"{x:6.3f}" for x in P[b[k]].mean(0)))
    print("   on - off   " + " ".join(f"{x:+6.3f}" for x in (P[a[k]] - P[b[k]]).mean(0)))
R = m.lab_enemy_aligned_right.to_numpy(bool); L = m.lab_enemy_aligned_left.to_numpy(bool)
rep("aggression", lambda a: R[a], "aggression pairs, enemy in RIGHT lane")
rep("aggression", lambda a: L[a], "aggression pairs, enemy in LEFT lane")
rep("trajectory", lambda a: np.ones(len(a), bool), "trajectory pairs")
