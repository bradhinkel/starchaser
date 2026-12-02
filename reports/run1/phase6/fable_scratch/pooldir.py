"""Pooled-position diff-means direction: mean twin0-twin1 difference (train-split pairs of KIND) averaged over a set of
positions. Reports per-position twin AUROC (test split), on/off means; saves NAME with c = mean over the positions of
the per-position on/off midpoints.  usage: python scratch/fable/pooldir.py KIND LAYER NAME pos1,pos2,..."""
import sys, json, numpy as np
from interp import probe as PB
kind, L, name, poss = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4].split(",")
c = PB.Cache("starpilot", "pairs"); m = c.meta
tr, te = PB.level_split(m, 0); sel = (m.kind == kind).to_numpy()
def tw(mask):
    g = m[sel & mask].sort_values(["pair_id", "twin"]); return g[g.twin == 0].index.to_numpy(), g[g.twin == 1].index.to_numpy()
a, b = tw(tr); ta, tb = tw(te)
X = {p: c.x(L, p) for p in c.positions}
d = np.mean([(X[p][a] - X[p][b]).mean(0) for p in poss], 0); v = d / np.linalg.norm(d)
print(f"{name}: pooled {kind} diff-means L{L} over {poss}; norm {np.linalg.norm(d):.3f}")
mids, ons, offs = [], [], []
for p in c.positions:
    qa, qb = X[p][ta] @ v, X[p][tb] @ v
    au = PB._auroc(np.r_[np.ones(len(qa)), np.zeros(len(qb))].astype(bool), np.r_[qa, qb])
    on, off = float((X[p][a] @ v).mean()), float((X[p][b] @ v).mean())
    if p in poss: mids.append((on + off) / 2); ons.append(on); offs.append(off)
    print(f"  {p:>7} twin AUROC {au:.3f} cons {np.mean(qa > qb):.3f} on {on:+.3f} off {off:+.3f} {'*' if p in poss else ''}")
allp = np.concatenate([np.r_[X[p][a] @ v, X[p][b] @ v] for p in poss])
np.save(f"runs/phase6/dirs/{name}.npy", v.astype(np.float32))
json.dump(dict(method=f"custom: {kind} diff-means pooled over positions {poss} (scratch/fable/pooldir.py)", tag="starpilot", layer=L, pos="decide", fit_positions=poss, pos_note="pos = read-out position for tools; direction fit on fit_positions", kind=kind,
               midpoint_c=float(np.mean(mids)), proj_on_mean=float(np.mean(ons)), proj_off_mean=float(np.mean(offs)), proj_sd=float(allp.std()), norm=float(np.linalg.norm(d))),
          open(f"runs/phase6/dirs/{name}.json", "w"), indent=1)
print(f"saved {name} c={np.mean(mids):+.3f}")
for o in sys.argv[5:]:
    print(f"cos to {o}: {float(v @ PB.load_direction(o)[0]):+.3f}")
