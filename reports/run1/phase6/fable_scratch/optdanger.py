"""Option-level danger: at option token i, does the residual encode 'choosing action i gets the ship hit'
(lab_miss_dist[i] < 0, harness/labels.py)?  Items: pool, states with a bolt threat (bolt_threat_8) -- within one such
state some options are hit and some are safe, so this is option-specific, not state-level.
Builds od_L{L}: mean over options of [mean residual at opt_i | action i hit] - [.. | action i safe] (train split),
and reports AUROC(hit_i | projection at opt_i) on the test split, per option and pooled, for od and for given dirs.
usage: python scratch/fable/optdanger.py LAYERS(csv) [--save] [DIR...]"""
import sys, json, numpy as np
from interp import probe as PB
layers = [int(x) for x in sys.argv[1].split(",")]; save = "--save" in sys.argv; dirs = [a for a in sys.argv[2:] if a != "--save"]
c = PB.Cache("starpilot", "pool"); m = c.meta
tr, te = PB.level_split(m, 0)
thr = c.y("bolt_threat_8"); pres = c.y("bolt_present") & ~np.isnan(np.stack([np.asarray(json.loads(v) if isinstance(v, str) else v, float) for v in c.meta.lab_miss_dist])).any(1); MOVES = (0, 1, 2, 3, 5, 6, 7, 8)
MD = np.stack([np.asarray(json.loads(v) if isinstance(v, str) else v, float) for v in m.lab_miss_dist])
hit = MD < 0; valid = ~np.isnan(MD)
print(f"threat items: train {int((thr & tr).sum())} test {int((thr & te).sum())}; share of options hit in threat states, by action id: {np.round(hit[thr].mean(0), 2)}")
names = [f"opt{i}" for i in range(11)]
for L in layers:
    X = [c.x(L, p) for p in names]
    def evalv(v, nm):
        per, ys, ss = [], [], []
        for i in range(11):
            k = pres & te & valid[:, i]; s = X[i][k] @ v; y = hit[k, i]
            per.append(PB._auroc(y, s))                                           # all bolt-present states
            if i in MOVES:
                k = thr & te & valid[:, i]; s = X[i][k] @ v; ys.append(hit[k, i]); ss.append(s - s.mean())   # within threat states, centred per option
        print(f"  L{L} {nm:<18} AUROC(hit_i | proj at opt_i), test: move options within threat states (centred per option) {PB._auroc(np.concatenate(ys), np.concatenate(ss)):.3f} | per option, bolt-present states: " + " ".join(f"{a:.2f}" for a in per))
    ds, on, off = [], [], []
    for i in range(11):
        k = pres & tr & valid[:, i]
        a, b = X[i][k & hit[:, i]], X[i][k & ~hit[:, i]]
        ds.append(a.mean(0) - b.mean(0))
    d = np.mean(ds, 0); v = d / np.linalg.norm(d)
    for i in range(11):
        k = pres & tr & valid[:, i]; on.append((X[i][k & hit[:, i]] @ v).mean()); off.append((X[i][k & ~hit[:, i]] @ v).mean())
    calm = np.mean([(X[i][tr & ~c.y("bolt_present")] @ v).mean() for i in range(11)])
    print(f"L{L} od direction: norm {np.linalg.norm(d):.3f}; proj mean hit-option {np.mean(on):+.3f} safe-option {np.mean(off):+.3f} no-bolt states {calm:+.3f}; per-option cos to pooled: " + " ".join(f"{(x / np.linalg.norm(x)) @ v:.2f}" for x in ds))
    evalv(v, f"od_L{L}")
    for dn in dirs:
        w, info = PB.load_direction(dn)
        if info["layer"] == L: evalv(w, dn); print(f"    cos(od_L{L}, {dn}) = {float(v @ w):+.3f}")
    if save:
        allp = np.concatenate([X[i][pres & tr] @ v for i in range(11)])
        np.save(f"runs/phase6/dirs/od_L{L}.npy", v.astype(np.float32))
        json.dump(dict(method="custom option-danger diff-means: mean over the 11 option tokens of [residual | that action is hit] - [residual | that action is safe], bolt-present items, train split (scratch/fable/optdanger.py)",
                       tag="starpilot", items="pool", layer=L, pos="opt4", fit_positions=names, pos_note="pos = read-out position for tools; fit on all 11 option tokens",
                       midpoint_c=float((np.mean(on) + np.mean(off)) / 2), proj_on_mean=float(np.mean(on)), proj_off_mean=float(np.mean(off)), proj_calm_mean=float(calm), proj_sd=float(allp.std()), norm=float(np.linalg.norm(d))),
                  open(f"runs/phase6/dirs/od_L{L}.json", "w"), indent=1)
