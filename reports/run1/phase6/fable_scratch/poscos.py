"""Cosine between diff-means directions across positions at one layer (do all option tokens share one axis?).
usage: python scratch/fable/poscos.py TAG KIND LAYER"""
import sys, numpy as np
from interp import probe as PB
tag, kind, L = sys.argv[1], sys.argv[2], int(sys.argv[3])
c = PB.Cache(tag, "pairs")
ps = c.positions
d = {p: PB.diff_means(c, kind, L, p) for p in ps}
print(f"{tag} {kind} L{L}: per-pos norm of mean twin diff, test twin AUROC, midpoint_c; then cosine matrix")
for p in ps: print(f"{p:>7} norm {d[p]['norm']:.3f} auroc {d[p]['test_twin_auroc']:.3f} cons {d[p]['test_pair_consistency']:.3f} c {d[p]['midpoint_c']:+.3f} on {d[p]['proj_on_mean']:+.3f} off {d[p]['proj_off_mean']:+.3f} sd {d[p]['proj_sd']:.3f}")
V = np.stack([d[p]["direction"] for p in ps])
print("        " + " ".join(f"{p:>6}" for p in ps))
for i, p in enumerate(ps): print(f"{p:>7} " + " ".join(f"{x:+.2f} " for x in V[i] @ V.T))
# how does the opt4 direction score twins at every other position, and where is each position's centre along it
v = d["opt4"]["direction"] if kind != "aggression" else d["opt9"]["direction"]
ref = "opt4" if kind != "aggression" else "opt9"
print(f"\n{ref} direction applied at each position: twin AUROC (test), on-mean, off-mean")
for p in ps:
    r = PB.pair_auroc(c, v, L, p, kind)
    X = c.x(L, p); m = c.meta; k = (m.kind == kind).to_numpy()
    on, off = (X[k & (m.twin == 0).to_numpy()] @ v).mean(), (X[k & (m.twin == 1).to_numpy()] @ v).mean()
    print(f"{p:>7} auroc {r['twin_auroc']:.3f} gap {r['mean_gap']:+.3f} on {on:+.3f} off {off:+.3f}")
