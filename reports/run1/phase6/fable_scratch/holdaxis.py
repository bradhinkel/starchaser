"""Compare the fear diff-means direction with a generic 'hold-preference' axis at the same layer/position, and save
(a) the hold axis and (b) the fear direction with the hold axis projected out, as custom directions.
hold axis = mean residual of low-P(hold) minus high-P(hold) real states (bottom vs top quartile), using only
train-split, NO-BOLT states (so it contains no bolt-threat information by construction).
usage: python scratch/fable/holdaxis.py FEAR_DIR"""
import sys, json, numpy as np
from interp import probe as PB
name = sys.argv[1]
v, info = PB.load_direction(name); L, pos = info["layer"], info["pos"]
c = PB.Cache("starpilot", "steps"); m = c.meta
tr, te = PB.level_split(m, 0)
P = np.stack([np.asarray(json.loads(p) if isinstance(p, str) else p, float) for p in m.probs])
hold = P[:, [4, 9, 10]].sum(1)
pres, thr = c.y("bolt_present"), c.y("bolt_threat_8")
X = c.x(L, pos)
k = tr & ~pres
lo, hi = np.quantile(hold[k], [.25, .75])
d = X[k & (hold <= lo)].mean(0) - X[k & (hold >= hi)].mean(0)
u = d / np.linalg.norm(d)
print(f"{name} L{L} {pos}: hold axis norm {np.linalg.norm(d):.3f} (no-bolt train states, low-hold n={int((k & (hold <= lo)).sum())}, high-hold n={int((k & (hold >= hi)).sum())})")
print(f"cos(fear dir, hold axis) = {v @ u:+.3f}")
w = v - (v @ u) * u; w /= np.linalg.norm(w)
cp = PB.Cache("starpilot", "pairs")
def rep(nm, vec):
    s = X @ vec
    out = f"  {nm:<12} steps test: AUROC threat_8 {PB._auroc(thr[te], s[te]):.3f} | threat mean {s[thr & te].mean():+.2f} no-threat {s[~thr & te].mean():+.2f} sd {s[te].std():.2f}"
    for kind in ("trajectory", "lateral", "distance", "aggression"):
        r = PB.pair_auroc(cp, vec, L, pos, kind)
        out += f" | {kind[:4]} {r['twin_auroc']:.3f}/{r['pair_consistency']:.3f} gap {r['mean_gap']:+.2f}"
    print(out)
rep("fear", v); rep("hold axis", u); rep("fear_perp", w)
def save(nm, vec, method, extra):
    mm = cp.meta; g = mm[(mm.kind == "trajectory").to_numpy() & PB.level_split(mm, 0)[0]].sort_values(["pair_id", "twin"])
    Xp = cp.x(L, pos); a, b = g[g.twin == 0].index.to_numpy(), g[g.twin == 1].index.to_numpy()
    pa, pb = float((Xp[a] @ vec).mean()), float((Xp[b] @ vec).mean())
    np.save(f"runs/phase6/dirs/{nm}.npy", vec.astype(np.float32))
    json.dump(dict(method=method, tag="starpilot", layer=L, pos=pos, proj_on_mean=pa, proj_off_mean=pb, midpoint_c=(pa + pb) / 2,
                   proj_sd=float(np.r_[Xp[a] @ vec, Xp[b] @ vec].std()), steps_mean_proj=float((X[tr] @ vec).mean()), **extra), open(f"runs/phase6/dirs/{nm}.json", "w"), indent=1)
    print(f"saved {nm}: c={(pa + pb) / 2:+.3f} on {pa:+.3f} off {pb:+.3f} steps mean {float((X[tr] @ vec).mean()):+.3f}")
sfx = f"{pos}_L{L}"
save(f"hold_{sfx}", u, "custom: low-minus-high P(hold) class means on no-bolt train states (scratch/fable/holdaxis.py)", dict(source="steps"))
save(f"f_perp_{sfx}", w, f"custom: {name} with hold_{sfx} projected out (scratch/fable/holdaxis.py)", dict(source=name, cos_fear_hold=float(v @ u)))
