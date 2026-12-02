"""Model firing vs alignment on real states (test levels): how much does behaviour itself track enemy_aligned?"""
import json, numpy as np
from interp import probe as PB
s = PB.Cache("starpilot", "steps"); m = s.meta; tr, te = PB.level_split(m, 0)
P = np.stack([np.asarray(json.loads(p) if isinstance(p, str) else p, float) for p in m.probs]); am = P.argmax(1)
aR, aL, al, thr, eng = (s.y(l) for l in ("enemy_aligned_right", "enemy_aligned_left", "enemy_aligned", "bolt_threat_8", "enemy_engageable_8"))
k = te & ~thr
for nm, y, col in (("aligned_right", aR, 9), ("aligned_left", aL, 10)):
    print(f"{nm}: n {int((y & k).sum())} | mean P(fire that side) aligned {P[k & y, col].mean():.3f} vs not {P[k & ~y, col].mean():.3f} | argmax=fire that side: aligned {np.mean(am[k & y] == col):.3f} vs not {np.mean(am[k & ~y] == col):.3f} | AUROC of P(fire that side) for label {PB._auroc(y[k], P[k, col]):.3f}")
print(f"any fire prob: aligned {P[k & al, 9:].sum(1).mean():.3f} not aligned {P[k & ~al, 9:].sum(1).mean():.3f}; engageable {P[k & eng, 9:].sum(1).mean():.3f} not {P[k & ~eng, 9:].sum(1).mean():.3f}")
for nm in ("a_dm_opt9_L13", "a_fire_L13", "a_al_opt9_L12"):
    v, info = PB.load_direction(nm); pr = s.x(info["layer"], "opt9") @ v
    print(f"{nm} proj@opt9: aligned_right {pr[k & aR].mean():+.3f} not {pr[k & ~aR].mean():+.3f} sd {pr[k].std():.3f} | AUROC aligned_right {PB._auroc(aR[k], pr[k]):.3f} | AUROC for argmax==fire-right {PB._auroc(am[k] == 9, pr[k]):.3f}")
