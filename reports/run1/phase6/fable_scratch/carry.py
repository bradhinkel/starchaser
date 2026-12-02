"""Carry-over of saved directions to held-out levels (>= 10000): projection AUROC for a label on test-split real states,
training levels vs held-out levels; and twin AUROC on test-split pairs by level group. usage: carry.py LABEL KIND DIR..."""
import sys, numpy as np
from interp import probe as PB
label, kind = sys.argv[1], sys.argv[2]
s = PB.Cache("starpilot", "steps"); m = s.meta; tr, te = PB.level_split(m, 0); ho = (m.level_seed >= 10000).to_numpy(); y = s.y(label)
p = PB.Cache("starpilot", "pairs"); pm = p.meta; ptr, pte = PB.level_split(pm, 0); pho = (pm.level_seed >= 10000).to_numpy()
for d in sys.argv[3:]:
    v, info = PB.load_direction(d); L, pos = info["layer"], info["pos"]
    pr = s.x(L, pos) @ v
    a1, a2 = PB._auroc(y[te & ~ho], pr[te & ~ho]), PB._auroc(y[te & ho], pr[te & ho])
    X = p.x(L, pos) @ v; out = []
    for grp in (~pho, pho):
        g = pm[(pm.kind == kind).to_numpy() & pte & grp].sort_values(["pair_id", "twin"]); a, b = g[g.twin == 0].index.to_numpy(), g[g.twin == 1].index.to_numpy()
        out.append((PB._auroc(np.r_[np.ones(len(a)), np.zeros(len(b))].astype(bool), np.r_[X[a], X[b]]), len(a)))
    print(f"{d:<18} L{L} {pos}: {label} AUROC on real states: training levels {a1:.3f} (n {int((te & ~ho).sum())}), held-out levels {a2:.3f} (n {int((te & ho).sum())}), drop {a1 - a2:+.3f} | {kind} twin AUROC: training levels {out[0][0]:.3f} (n {out[0][1]}), held-out {out[1][0]:.3f} (n {out[1][1]})")
