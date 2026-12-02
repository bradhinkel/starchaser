"""Aggression pairs by side. For each layer x pos: diff-means (train-split pairs) for all / right-lane / left-lane pairs,
test twin AUROC + pair consistency, and cosine(right dir, left dir).  usage: python scratch/fable/aggr_sweep.py pos1,pos2"""
import sys, numpy as np
from interp import probe as PB
c = PB.Cache("starpilot", "pairs"); m = c.meta
tr, te = PB.level_split(m, 0)
ag = (m.kind == "aggression").to_numpy()
g = m[ag].sort_values(["pair_id", "twin"]); a = g[g.twin == 0].index.to_numpy(); b = g[g.twin == 1].index.to_numpy()
right = m.lab_enemy_aligned_right.to_numpy(bool)[a]; left = m.lab_enemy_aligned_left.to_numpy(bool)[a]
print("aggression pairs:", len(a), "twin0 aligned right", right.sum(), "left", left.sum(), "both", (right & left).sum(), "twin1 aligned", m.lab_enemy_aligned.to_numpy(bool)[b].sum())
import json as _j; P0 = np.stack([np.asarray(_j.loads(p) if isinstance(p, str) else p, float) for p in m.probs]); print("model fire prob (9+10): twin0 %.3f twin1 %.3f; fire-right twin0|right %.3f twin1 %.3f; fire-left twin0|left %.3f twin1 %.3f" % (
    P0[a][:, 9:].sum(1).mean(), P0[b][:, 9:].sum(1).mean(), P0[a][right, 9].mean(), P0[b][right, 9].mean(), P0[a][left, 10].mean(), P0[b][left, 10].mean()))
atr, ate = tr[a], te[a]
def auc(q0, q1): return PB._auroc(np.r_[np.ones(len(q0)), np.zeros(len(q1))].astype(bool), np.r_[q0, q1])
for pos in sys.argv[1].split(","):
    print(f"\n== pos={pos}  cols: norm_all AUROC/cons(all) | right-only dir on right pairs | left-only dir on left pairs | right dir on left pairs | cos(R,L)")
    for L in c.layers:
        X = c.x(L, pos); D = X[a] - X[b]
        out = []
        dirs = {}
        for nm, k in (("all", np.ones(len(a), bool)), ("R", right & ~left), ("L", left & ~right)):
            d = D[k & atr].mean(0); n = np.linalg.norm(d); u = d / n; dirs[nm] = u
            q0, q1 = X[a[k & ate]] @ u, X[b[k & ate]] @ u
            out.append((n, auc(q0, q1), np.mean(q0 > q1)))
        kL = left & ~right & ate
        x = auc(X[a[kL]] @ dirs["R"], X[b[kL]] @ dirs["R"])
        print(f"{L:>3}  {out[0][0]:6.3f} {out[0][1]:.3f}/{out[0][2]:.3f} | {out[1][0]:6.3f} {out[1][1]:.3f}/{out[1][2]:.3f} | {out[2][0]:6.3f} {out[2][1]:.3f}/{out[2][2]:.3f} | {x:.3f} | {dirs['R'] @ dirs['L']:+.3f}", flush=True)
