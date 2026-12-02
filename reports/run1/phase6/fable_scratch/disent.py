"""Is a fear direction 'threat' or just the model's hold-vs-move preference? Real states, test levels.
usage: python scratch/fable/disent.py NAME..."""
import sys, json, numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from interp import probe as PB
c = PB.Cache("starpilot", "steps"); m = c.meta
tr, te = PB.level_split(m, 0)
P = np.stack([np.asarray(json.loads(p) if isinstance(p, str) else p, float) for p in m.probs])
hold = P[:, [4, 9, 10]].sum(1); lh = np.log(hold + 1e-4) - np.log(1 - hold + 1e-4)
thr, pres, al = c.y("bolt_threat_8"), c.y("bolt_present"), c.y("enemy_aligned")
print("P(hold = stay+fire) mean: threat %.3f | no threat %.3f | aligned&no threat %.3f | calm(no bolt, not aligned) %.3f" % (hold[thr].mean(), hold[~thr].mean(), hold[al & ~thr].mean(), hold[~pres & ~al].mean()))
print("AUROC of -logit P(hold) for threat_8 (test): %.3f" % PB._auroc(thr[te], -lh[te]))
for name in sys.argv[1:]:
    v, info = PB.load_direction(name); s = c.x(info["layer"], info["pos"]) @ v
    print(f"\n== {name} L{info['layer']} {info['pos']}")
    print("  rho(proj, P_hold): all %.3f | no-threat %.3f | threat %.3f | calm %.3f" % tuple(spearmanr(s[k & te], hold[k & te]).correlation for k in (np.ones(len(s), bool), ~thr, thr, ~pres & ~al)))
    print("  AUROC threat_8 by proj: %.3f" % PB._auroc(thr[te], s[te]))
    # threat AUROC within quintiles of P(hold)
    q = np.quantile(hold[te], [0, .2, .4, .6, .8, 1.0])
    for i in range(5):
        k = te & (hold >= q[i]) & (hold <= q[i + 1])
        if thr[k].sum() >= 5: print(f"    P_hold in [{q[i]:.3f},{q[i+1]:.3f}]: n {k.sum()} threats {thr[k].sum()} AUROC(proj) {PB._auroc(thr[k], s[k]):.3f} AUROC(-logit hold) {PB._auroc(thr[k], -lh[k]):.3f}")
    # incremental: logistic on train levels
    for feats, nm in (([lh], "logit P_hold only"), ([s], "proj only"), ([lh, s], "both")):
        Xf = np.stack(feats, 1); clf = LogisticRegression(class_weight="balanced").fit(Xf[tr], thr[tr])
        print(f"  logistic threat ~ {nm}: test AUROC {PB._auroc(thr[te], clf.decision_function(Xf[te])):.3f} coef {np.round(clf.coef_[0], 2)}")
    # residual of proj after regressing out logit P_hold (fit on train), does it still read threat?
    A = np.stack([lh, np.ones(len(lh))], 1); beta = np.linalg.lstsq(A[tr], s[tr], rcond=None)[0]; res = s - A @ beta
    print("  proj residual after regressing out logit P_hold: AUROC threat %.3f ; R2 of proj by logit P_hold %.3f" % (PB._auroc(thr[te], res[te]), 1 - res[te].var() / s[te].var()))
