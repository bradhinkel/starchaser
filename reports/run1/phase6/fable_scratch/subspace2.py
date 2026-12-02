"""Follow-up to subspace.py (same hook, same centres rule): which small subspaces are enough to remove evasion at layer 13?
  dpca1, dpca2     top-1 / top-2 principal directions of the pooled twin differences
  fm+pool          span{fear_main, f_pool_moves_L13} (option-level + state-level directions)
  fm+pool+opts     span{fear_main, f_pool_moves_L13, f_pool_opts_L13}
  ctl12, ctl3      controls: random orthonormal directions inside the top-40 PC subspace (ctl3: top-10)
Also saves the dpca3 basis and centres as runs/phase6/dirs/fear_sub3_L13.{npy,json} (3 x d, not a unit vector).
usage: python scratch/fable/subspace2.py"""
import json, time, numpy as np, torch
from interp import probe as PB, steer as ST
from interp.hooks import ResidualHooks
L = 13
c = PB.Cache("starpilot", "pairs"); m = c.meta; tr, te = PB.level_split(m, 0)
g = m[(m.kind == "trajectory").to_numpy() & tr].sort_values(["pair_id", "twin"]); a = g[g.twin == 0].index.to_numpy(); b = g[g.twin == 1].index.to_numpy()
rng = np.random.default_rng(0); sub = rng.choice(len(a), 600, replace=False); a, b = a[sub], b[sub]      # same subsample as subspace.py
POS = [f"opt{i}" for i in range(11)] + ["decide"]
Xa = {p: c.x(L, p, np.sort(a)) for p in POS}; Xb = {p: c.x(L, p, np.sort(b)) for p in POS}
oa, ob = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
D = {p: Xa[p][oa] - Xb[p][ob] for p in POS}
allX = np.concatenate([np.r_[Xa[p], Xb[p]] for p in POS])
def orth(V):
    U, S, Vt = np.linalg.svd(np.asarray(V), full_matrices=False); return Vt[S > 1e-6 * S[0]]
centres = lambda Q: allX.mean(0) @ Q.T
ld = lambda n: PB.load_direction(n)[0]
f, pm, po = ld("fear_main"), ld("f_pool_moves_L13"), ld("f_pool_opts_L13")
Dall = np.concatenate([D[p] for p in POS]); _, S, Vt = np.linalg.svd(Dall, full_matrices=False)
print("cosines of the top-3 twin-difference PCs with saved directions (fear_main, f_pool_moves_L13, f_pool_opts_L13, hold_opt4_L13):")
for i in range(3): print(f"  PC{i + 1} (share {S[i]**2 / (S**2).sum():.3f}): " + " ".join(f"{float(Vt[i] @ ld(n)):+.3f}" for n in ("fear_main", "f_pool_moves_L13", "f_pool_opts_L13", "hold_opt4_L13")))
np.save("runs/phase6/dirs/fear_sub3_L13.npy", Vt[:3].astype(np.float32))
json.dump(dict(method="custom subspace: top-3 principal directions (uncentred SVD) of trajectory twin differences pooled over the 11 option tokens + decide, 600 train-split pairs (scratch/fable/subspace2.py)",
               tag="starpilot", layer=L, pos="opt0..opt10+decide", shape=[3, 1024], centres=[float(x) for x in centres(Vt[:3])],
               note="rows are orthonormal; ablation = pin each row's component to its centre at every post-preamble token"), open("runs/phase6/dirs/fear_sub3_L13.json", "w"), indent=1)
subs = {"dpca1": Vt[:1], "dpca2": Vt[:2], "fm+pool": orth([f, pm]), "fm+pool+opts": orth([f, pm, po])}
s0 = PB.Cache("starpilot", "steps"); idx = np.sort(rng.choice(len(s0.meta), 800, replace=False))
R = np.concatenate([s0.x(L, p, idx) for p in POS]); _, _, Vr = np.linalg.svd(R - R.mean(0), full_matrices=False)
for K in (6, 12):                                                                                         # keep the rng stream of subspace.py
    Q, _ = np.linalg.qr((rng.standard_normal((K, 40)) @ Vr[:40]).T)
    if K == 12: subs["ctl12"] = Q.T
Q, _ = np.linalg.qr((rng.standard_normal((3, 10)) @ Vr[:10]).T); subs["ctl3"] = Q.T
for nm, Q in subs.items():
    print(f"  {nm}: dim {len(Q)}; share of fear_main inside {float(np.sum((Q @ f) ** 2)):.3f}; share of residual variance inside {float(((R - R.mean(0)) @ Q.T).var(0).sum() / (R - R.mean(0)).var(0).sum()):.3f}")
s = ST.load_scorer("starpilot"); rows = ST.eval_states(); P0 = ST.baseline_probs(s, "starpilot", rows)
base = ST.state_metrics(rows, P0); layers = ResidualHooks(s.backbone).layers
KEYS = ["evasion_threat_real", "evasion_threat_real_exp", "evasion_threat_twin", "evasion_safe_twin", "evasion_near", "fire_when_aligned_aligned", "fire_when_aligned_aligned_twin", "pursuit_engage", "calm_kl", "calm_action_change"]
print(f"{'subspace':<14}{'mode':<9}" + " ".join(f"{k[:14]:>15}" for k in KEYS))
print(f"{'baseline':<23}" + " ".join(f"{base.get(k, float('nan')):>15.3f}" for k in KEYS))
for nm, Q in subs.items():
    Qt = torch.tensor(Q, dtype=torch.float32); ct = torch.tensor(centres(Q), dtype=torch.float32)
    def fn(_m, _i, o):
        h, rest = (o[0], o[1:]) if isinstance(o, tuple) else (o, None)
        hf = h.float(); q = Qt.to(h.device); hf = hf - (hf @ q.T - ct.to(h.device)) @ q
        return (hf.to(h.dtype),) + rest if rest is not None else hf.to(h.dtype)
    hnd = layers[L].register_forward_hook(fn)
    try: P = ST.score_states(s, rows)
    finally: hnd.remove()
    mt = ST.state_metrics(rows, P, P0)
    open("runs/phase6/fable_subspace.jsonl", "a").write(json.dumps(dict(subspace=nm, dim=int(len(Q)), layer=L, mode="ablate", time=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **{k_: mt[k_] for k_ in KEYS}, delta_evasion_threat_real=mt["evasion_threat_real"] - base["evasion_threat_real"])) + "\n")
    print(f"{nm:<14}{'ablate':<9}" + " ".join(f"{mt[k_]:>15.3f}" for k_ in KEYS), flush=True)
