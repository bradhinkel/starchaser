"""Option-level aggression: 'this fire option has a target in its lane'.
dR = mean twin diff at opt9 (fire-right) over right-lane aggression pairs; dL = same at opt10 (fire-left) over left-lane pairs
(train split). a_fire_L{L} = normalised (dR + dL)/2. Reports cos(dR, dL), cross-token/cross-side twin AUROCs (test split), and
AUROC on real states (test levels): aligned_right from the projection at opt9, aligned_left at opt10, and the 'wrong-side' controls.
usage: python scratch/fable/firedir.py LAYERS [--save] [other dirs for cosine]"""
import sys, json, numpy as np
from interp import probe as PB
layers = [int(x) for x in sys.argv[1].split(",")]; save = "--save" in sys.argv; others = [a for a in sys.argv[2:] if a != "--save"]
c = PB.Cache("starpilot", "pairs"); m = c.meta
tr, te = PB.level_split(m, 0)
g = m[(m.kind == "aggression").to_numpy()].sort_values(["pair_id", "twin"]); a = g[g.twin == 0].index.to_numpy(); b = g[g.twin == 1].index.to_numpy()
R = m.lab_enemy_aligned_right.to_numpy(bool)[a]; Lf = m.lab_enemy_aligned_left.to_numpy(bool)[a]; atr, ate = tr[a], te[a]
s = PB.Cache("starpilot", "steps"); sm = s.meta; str_, ste = PB.level_split(sm, 0)
aR, aL, thr = s.y("enemy_aligned_right"), s.y("enemy_aligned_left"), s.y("bolt_threat_8")
P = np.stack([np.asarray(json.loads(p) if isinstance(p, str) else p, float) for p in sm.probs])
def auc(q0, q1): return PB._auroc(np.r_[np.ones(len(q0)), np.zeros(len(q1))].astype(bool), np.r_[q0, q1])
from scipy.stats import spearmanr
for L in layers:
    X9, X10 = c.x(L, "opt9"), c.x(L, "opt10")
    dR = (X9[a[R & atr]] - X9[b[R & atr]]).mean(0); dL = (X10[a[Lf & atr]] - X10[b[Lf & atr]]).mean(0)
    d = (dR + dL) / 2; v = d / np.linalg.norm(d)
    cs = dR @ dL / np.linalg.norm(dR) / np.linalg.norm(dL)
    t = lambda X, k: (auc(X[a[k & ate]] @ v, X[b[k & ate]] @ v), float(np.mean(X[a[k & ate]] @ v > X[b[k & ate]] @ v)))
    print(f"L{L}: |dR| {np.linalg.norm(dR):.3f} |dL| {np.linalg.norm(dL):.3f} cos(dR@opt9, dL@opt10) {cs:+.3f} | twin AUROC/consistency: right pairs@opt9 %.3f/%.3f, left pairs@opt10 %.3f/%.3f, right pairs@opt10 (wrong token) %.3f/%.3f, left pairs@opt9 (wrong token) %.3f/%.3f" % (*t(X9, R), *t(X10, Lf), *t(X10, R), *t(X9, Lf)))
    S9, S10 = s.x(L, "opt9") @ v, s.x(L, "opt10") @ v
    k = ste & ~thr
    print(f"    real states (test, no threat): AUROC aligned_right by proj@opt9 {PB._auroc(aR[k], S9[k]):.3f}, aligned_left by proj@opt10 {PB._auroc(aL[k], S10[k]):.3f}, wrong side: aligned_left@opt9 {PB._auroc(aL[k], S9[k]):.3f}, aligned_right@opt10 {PB._auroc(aR[k], S10[k]):.3f}; rho(proj@opt9, P_fire_right) {spearmanr(S9[k], P[k, 9]).correlation:+.3f}, rho(proj@opt10, P_fire_left) {spearmanr(S10[k], P[k, 10]).correlation:+.3f}")
    on = np.r_[X9[a[R & atr]] @ v, X10[a[Lf & atr]] @ v]; off = np.r_[X9[b[R & atr]] @ v, X10[b[Lf & atr]] @ v]
    for o in others:
        w, info = PB.load_direction(o)
        if info["layer"] == L: print(f"    cos(a_fire_L{L}, {o}) = {float(v @ w):+.3f}")
    if save:
        np.save(f"runs/phase6/dirs/a_fire_L{L}.npy", v.astype(np.float32))
        json.dump(dict(method="custom option-level aggression diff-means: mean of [fire-right token, right-lane aggression pairs twin0-twin1] and [fire-left token, left-lane pairs] (scratch/fable/firedir.py)",
                       tag="starpilot", items="pairs", kind="aggression", layer=L, pos="opt9", fit_positions=["opt9", "opt10"], pos_note="pos = read-out position for tools",
                       midpoint_c=float((on.mean() + off.mean()) / 2), proj_on_mean=float(on.mean()), proj_off_mean=float(off.mean()), proj_sd=float(np.r_[on, off].std()), norm=float(np.linalg.norm(d)), cos_dR_dL=float(cs)),
                  open(f"runs/phase6/dirs/a_fire_L{L}.json", "w"), indent=1)
        print(f"    saved a_fire_L{L}: c {(on.mean() + off.mean()) / 2:+.3f} on {on.mean():+.3f} off {off.mean():+.3f} sd {np.r_[on, off].std():.3f}")
