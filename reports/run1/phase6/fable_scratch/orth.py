"""Project directions out of a saved direction and save the result with centre statistics measured on aggression pairs
at the fire tokens (same convention as firedir.py). usage: orth.py SRC NEW ORTH1,ORTH2"""
import sys, json, numpy as np
from interp import probe as PB
src, new, orth = sys.argv[1], sys.argv[2], sys.argv[3].split(",")
v, info = PB.load_direction(src); L = info["layer"]
O = np.stack([PB.load_direction(o)[0] for o in orth]); Q, _ = np.linalg.qr(O.T)
w = v - Q @ (Q.T @ v); kept = float(np.linalg.norm(w) ** 2); w /= np.linalg.norm(w)
c = PB.Cache("starpilot", "pairs"); m = c.meta; tr, te = PB.level_split(m, 0)
g = m[(m.kind == "aggression").to_numpy()].sort_values(["pair_id", "twin"]); a = g[g.twin == 0].index.to_numpy(); b = g[g.twin == 1].index.to_numpy()
R = m.lab_enemy_aligned_right.to_numpy(bool)[a]; Lf = m.lab_enemy_aligned_left.to_numpy(bool)[a]; atr, ate = tr[a], te[a]
X9, X10 = c.x(L, "opt9"), c.x(L, "opt10")
on = np.r_[X9[a[R & atr]] @ w, X10[a[Lf & atr]] @ w]; off = np.r_[X9[b[R & atr]] @ w, X10[b[Lf & atr]] @ w]
def auc(q0, q1): return PB._auroc(np.r_[np.ones(len(q0)), np.zeros(len(q1))].astype(bool), np.r_[q0, q1])
print(f"{new}: {src} with {orth} projected out; share of norm^2 kept {kept:.3f}; cos to src {float(v @ w):+.3f}")
print(f"  twin AUROC/consistency (test): right pairs@opt9 {auc(X9[a[R & ate]] @ w, X9[b[R & ate]] @ w):.3f}/{np.mean(X9[a[R & ate]] @ w > X9[b[R & ate]] @ w):.3f}; left pairs@opt10 {auc(X10[a[Lf & ate]] @ w, X10[b[Lf & ate]] @ w):.3f}/{np.mean(X10[a[Lf & ate]] @ w > X10[b[Lf & ate]] @ w):.3f}")
for kind in ("trajectory", "lateral"):
    r = PB.pair_auroc(c, w, L, "opt9", kind); print(f"  {kind} twins @opt9: AUROC {r['twin_auroc']:.3f} consistency {r['pair_consistency']:.3f}")
np.save(f"runs/phase6/dirs/{new}.npy", w.astype(np.float32))
json.dump(dict(method=f"custom: {src} with {orth} projected out (scratch/fable/orth.py)", tag="starpilot", items="pairs", kind="aggression", layer=L, pos="opt9", fit_positions=["opt9", "opt10"],
               midpoint_c=float((on.mean() + off.mean()) / 2), proj_on_mean=float(on.mean()), proj_off_mean=float(off.mean()), proj_sd=float(np.r_[on, off].std()), norm2_kept=kept), open(f"runs/phase6/dirs/{new}.json", "w"), indent=1)
print(f"  saved: c {(on.mean() + off.mean()) / 2:+.3f} on {on.mean():+.3f} off {off.mean():+.3f}")
