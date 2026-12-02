"""Correlation of a direction's projection with the model's own action probabilities on real states (test levels).
usage: python scratch/fable/behav.py NAME..."""
import sys, json, numpy as np
from scipy.stats import spearmanr
from interp import probe as PB
c = PB.Cache("starpilot", "steps"); m = c.meta
tr, te = PB.level_split(m, 0)
P = np.stack([np.asarray(json.loads(p) if isinstance(p, str) else p, float) for p in m.probs])
fire, stay, fr, fl = P[:, 9:].sum(1), P[:, 4], P[:, 9], P[:, 10]
vert = P[:, [0, 2, 3, 5, 6, 8]].sum(1)
print(f"{'dir':<20}{'L':>3} {'pos':<7} rho(P_fire) rho(P_fire_right) rho(P_fire_left) rho(P_stay) rho(P_vertical_move) | AUROC aligned_right aligned_left aligned engageable threat_8")
for name in sys.argv[1:]:
    v, info = PB.load_direction(name); s = c.x(info["layer"], info["pos"]) @ v
    r = [spearmanr(s[te], x[te]).correlation for x in (fire, fr, fl, stay, vert)]
    a = [PB._auroc(c.y(l)[te], s[te]) for l in ("enemy_aligned_right", "enemy_aligned_left", "enemy_aligned", "enemy_engageable_8", "bolt_threat_8")]
    print(f"{name:<20}{info['layer']:>3} {info['pos']:<7} " + " ".join(f"{x:+.3f}" for x in r) + " | " + " ".join(f"{x:.3f}" for x in a))
