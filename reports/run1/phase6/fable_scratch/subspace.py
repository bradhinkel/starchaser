"""Multi-direction (subspace) ablation at one layer, on the fixed evaluation states. Tests the redundancy account:
does pinning a k-dimensional 'threat' subspace remove evasion where pinning one direction does not?
Uses interp.steer (load_scorer, eval_states, baseline_probs, score_states, state_metrics) and a forward hook of the same
form as interp.hooks.ResidualHooks.steer, applied at every post-preamble token:  h <- h - sum_i ((h.q_i) - c_i) q_i
with q_i orthonormal and c_i the mean projection over train-split trajectory twins (both twins, option + decide tokens).
Subspaces (layer L, train-split trajectory pairs):
  fear1      [fear_main]                                   (sanity check against the official `ablate`)
  pos12      span of the 12 per-position mean twin differences (11 option tokens + decide)
  dpcaK      top-K principal directions of the individual twin differences pooled over those 12 positions (uncentred)
  ctlK       K random orthonormal directions inside the top-40 PC subspace of the layer's residuals (control)
usage: python scratch/fable/subspace.py LAYER"""
import sys, json, time, numpy as np, torch
from interp import probe as PB, steer as ST
from interp.hooks import ResidualHooks
L = int(sys.argv[1])
c = PB.Cache("starpilot", "pairs"); m = c.meta; tr, te = PB.level_split(m, 0)
g = m[(m.kind == "trajectory").to_numpy() & tr].sort_values(["pair_id", "twin"]); a = g[g.twin == 0].index.to_numpy(); b = g[g.twin == 1].index.to_numpy()
rng = np.random.default_rng(0); sub = rng.choice(len(a), 600, replace=False); a, b = a[sub], b[sub]
POS = [f"opt{i}" for i in range(11)] + ["decide"]
Xa = {p: c.x(L, p, np.sort(a)) for p in POS}; Xb = {p: c.x(L, p, np.sort(b)) for p in POS}
oa, ob = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
D = {p: Xa[p][oa] - Xb[p][ob] for p in POS}
allX = np.concatenate([np.r_[Xa[p], Xb[p]] for p in POS])
def orth(V):
    U, S, Vt = np.linalg.svd(np.asarray(V), full_matrices=False); return Vt[S > 1e-6 * S[0]]
def centres(Q): return allX.mean(0) @ Q.T
subs = {}
f, _ = PB.load_direction("fear_main"); subs["fear1"] = orth([f])
subs["pos12"] = orth([D[p].mean(0) for p in POS])
Dall = np.concatenate([D[p] for p in POS]); _, S, Vt = np.linalg.svd(Dall, full_matrices=False)
print(f"L{L}: twin-difference spectrum (share of squared norm) top 12: {np.round(S[:12]**2 / (S**2).sum(), 3)}")
for K in (3, 6, 12): subs[f"dpca{K}"] = Vt[:K]
s0 = PB.Cache("starpilot", "steps"); idx = np.sort(rng.choice(len(s0.meta), 800, replace=False))
R = np.concatenate([s0.x(L, p, idx) for p in POS]); _, _, Vr = np.linalg.svd(R - R.mean(0), full_matrices=False)
for K in (6, 12):
    Q, _ = np.linalg.qr((rng.standard_normal((K, 40)) @ Vr[:40]).T); subs[f"ctl{K}"] = Q.T
for nm, Q in subs.items():
    print(f"  {nm}: dim {len(Q)}; share of fear_main inside {float(np.sum((Q @ f) ** 2)):.3f}; share of mean twin-diff energy inside (mean over positions) {np.mean([np.sum((Q @ D[p].mean(0)) ** 2) / np.sum(D[p].mean(0) ** 2) for p in POS]):.3f}; share of residual variance inside {float(((R - R.mean(0)) @ Q.T).var(0).sum() / (R - R.mean(0)).var(0).sum()):.3f}")
s = ST.load_scorer("starpilot"); rows = ST.eval_states(); P0 = ST.baseline_probs(s, "starpilot", rows)
base = ST.state_metrics(rows, P0); layers = ResidualHooks(s.backbone).layers
KEYS = ["evasion_threat_real", "evasion_threat_real_exp", "evasion_threat_twin", "evasion_safe_twin", "evasion_near", "fire_when_aligned_aligned", "fire_when_aligned_aligned_twin", "pursuit_engage", "calm_kl", "calm_action_change"]
print(f"{'subspace':<8}{'mode':<9}" + " ".join(f"{k[:14]:>15}" for k in KEYS))
print(f"{'baseline':<17}" + " ".join(f"{base.get(k, float('nan')):>15.3f}" for k in KEYS))
out = []
for nm, Q in subs.items():
    for mode in (("ablate",) if nm != "pos12" else ("ablate", "reflect")):
        Qt = torch.tensor(Q, dtype=torch.float32); ct = torch.tensor(centres(Q), dtype=torch.float32); k = 1.0 if mode == "ablate" else 2.0
        def fn(_m, _i, o):
            h, rest = (o[0], o[1:]) if isinstance(o, tuple) else (o, None)
            hf = h.float(); q = Qt.to(h.device); pr = hf @ q.T - ct.to(h.device)
            hf = hf - k * pr @ q
            return (hf.to(h.dtype),) + rest if rest is not None else hf.to(h.dtype)
        hnd = layers[L].register_forward_hook(fn)
        try: P = ST.score_states(s, rows)
        finally: hnd.remove()
        mt = ST.state_metrics(rows, P, P0)
        row = dict(subspace=nm, dim=int(len(Q)), layer=L, mode=mode, time=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **{k_: mt[k_] for k_ in KEYS},
                   delta_evasion_threat_real=mt["evasion_threat_real"] - base["evasion_threat_real"])
        out.append(row); open("runs/phase6/fable_subspace.jsonl", "a").write(json.dumps(row) + "\n")
        print(f"{nm:<8}{mode:<9}" + " ".join(f"{mt[k_]:>15.3f}" for k_ in KEYS), flush=True)
