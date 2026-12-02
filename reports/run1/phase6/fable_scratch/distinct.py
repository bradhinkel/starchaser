"""What does a saved direction's projection track on REAL states (steps)? AUROC of the raw projection for several
labels and subsets, on test-split levels only (the direction was fit on train-split levels).
usage: python scratch/fable/distinct.py NAME [NAME...]"""
import sys, numpy as np
from interp import probe as PB
c = PB.Cache("starpilot", "steps"); m = c.meta
tr, te = PB.level_split(m, 0)
Y = lambda l: c.y(l)
def au(y, s, k):
    k = k & te
    return PB._auroc(y[k], s[k]), int(k.sum()), int(y[k].sum())
for name in sys.argv[1:]:
    v, info = PB.load_direction(name); L, P = info["layer"], info["pos"]
    s = c.x(L, P) @ v
    thr, near, pres = Y("bolt_threat_8"), Y("bolt_near_3"), Y("bolt_present")
    al, eng = Y("enemy_aligned"), Y("enemy_engageable_8")
    allk = np.ones(len(m), bool)
    tests = [("bolt_threat_8 | all steps", thr, allk), ("bolt_threat_8 | bolt_present", thr, pres), ("bolt_threat_8 | bolt_near_3", thr, near),
             ("bolt_threat_8 | bolt_near_4", thr, Y("bolt_near_4")),
             ("bolt_near_3 | no threat_8, bolt present", near, pres & ~thr), ("bolt_present | no threat_8", pres, ~thr),
             ("bolt_threat_4 | threat_8", Y("bolt_threat_4"), thr), ("bolt_threat_12 | no threat_8, bolt present", Y("bolt_threat_12"), pres & ~thr),
             ("enemy_aligned | all", al, allk), ("enemy_aligned | no threat_8", al, ~thr), ("enemy_aligned | engageable", al, eng),
             ("enemy_engageable_8 | all", eng, allk), ("enemy_engageable_8 | not aligned", eng, ~al),
             ("ship_y_parity | all", Y("ship_y_parity"), allk), ("meteor_ahead | all", Y("meteor_ahead"), allk)]
    print(f"\n== {name} (L{L} {P}) projection AUROC on real states, test levels")
    for t, y, k in tests:
        a, n, npos = au(y, s, k)
        print(f"  {t:<45} auroc {a:.3f}  n {n} pos {npos}")
    for lab, y in (("threat_8", thr), ("near_3 & no threat", near & ~thr), ("bolt present, not near, no threat", pres & ~near & ~thr), ("no bolt", ~pres), ("aligned & no threat", al & ~thr), ("not aligned & no threat", ~al & ~thr)):
        k = y & te
        print(f"  mean proj [{lab}] = {s[k].mean():+.3f} (sd {s[k].std():.3f}, n {k.sum()})")
