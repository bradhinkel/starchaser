"""Variance-matched control directions at one layer: random unit vectors inside the top-K PC subspace of the cached
residuals (all 13 positions, 1500 random real states), made orthogonal to the given fear/aggression directions.
c = mean projection over all cached positions (the same centre rule as `random-control`).
usage: python scratch/fable/ctl.py LAYER K N ORTH1,ORTH2,..."""
import sys, json, numpy as np
from interp import probe as PB
L, K, N = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); orth = sys.argv[4].split(",")
c = PB.Cache("starpilot", "steps")
idx = np.sort(np.random.default_rng(0).choice(len(c.meta), 1500, replace=False))
Xs = {p: c.x(L, p, idx) for p in c.positions}
X = np.concatenate(list(Xs.values()))
mu = X.mean(0); U, S, Vt = np.linalg.svd(X - mu, full_matrices=False)
print(f"L{L}: top-{K} PCs hold {float((S[:K]**2).sum() / (S**2).sum()):.3f} of residual variance over all 13 positions; PC sd: {np.round(S[:8] / np.sqrt(len(X)), 2)}")
O = np.stack([PB.load_direction(o)[0] for o in orth]); Q, _ = np.linalg.qr(O.T)
rng = np.random.default_rng(1)
for i in range(N):
    v = rng.standard_normal(K) @ Vt[:K]; v -= Q @ (Q.T @ v); v /= np.linalg.norm(v)
    cc = float(np.mean([Xs[p] @ v for p in c.positions]))
    sd = {p: float((Xs[p] @ v).std()) for p in ("opt4", "opt9", "decide", "opt1")}
    nm = f"ctl_pc{K}_{i}_L{L}"
    np.save(f"runs/phase6/dirs/{nm}.npy", v.astype(np.float32))
    json.dump(dict(method=f"custom control: random unit vector in top-{K} PC subspace, orthogonal to {orth} (scratch/fable/ctl.py)", tag="starpilot", layer=L, pos="all",
                   midpoint_c=cc, proj_sd=float((X @ v).std()), proj_sd_by_pos=sd, proj_on_mean=cc, proj_off_mean=cc), open(f"runs/phase6/dirs/{nm}.json", "w"), indent=1)
    print(f"saved {nm}: c {cc:+.3f} sd(all pos) {float((X @ v).std()):.3f} sd by pos {sd}")
for o in orth:
    v = PB.load_direction(o)[0]
    print(f"reference {o}: sd(all pos) {float((X @ v).std()):.3f} mean(all pos) {float((X @ v).mean()):+.3f}; by pos sd " + str({p: round(float((Xs[p] @ v).std()), 3) for p in ("opt4", "opt9", "decide", "opt1")}) + " mean " + str({p: round(float((Xs[p] @ v).mean()), 3) for p in ("opt4", "opt9", "decide", "opt1", "focus")}))
