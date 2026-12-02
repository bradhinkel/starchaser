"""Phase 7 control directions (no model, cache only). Deterministic: seeds are fixed here and logged in each json.

    python -m interp.controls          # writes runs/phase6/dirs/ctl7_*.{npy,json} and prints a summary

Every Phase 7 intervention is applied to the option tokens only (Gate 6 decision), so control statistics use the 11
cached option positions (opt0..opt10) of 1500 random real states (steps cache, seed 0):
  ctl7_<target>   variance-matched control for one test direction: among 200 random unit vectors in the top-20 PC
                  subspace (made orthogonal to every frozen direction), the one whose projection SD over the option
                  positions is closest to the target's. c = its mean projection over the option positions.
  ctl7_sub3       3 orthonormal random directions in the top-10 PC subspace, orthogonal to fear_sub3_L13 and the frozen
                  directions; centres = mean projections over the option positions (control for the rank-3 ablation).
  random centres  for T4's isotropic random directions (interp.steer.random_direction, seeds 1000..1009): mean projection
                  over the option positions, written to ctl7_random_centres.json.
"""
from __future__ import annotations

import json

import numpy as np

from interp import probe as PB

LAYER = 13
OPTS = [f"opt{i}" for i in range(11)]
FROZEN = ["fear_main", "aggr_main", "near_perp"]
TARGETS = ["fear_main", "aggr_main", "near_perp"]


def _dirs():
    return {n: PB.load_direction(n)[0] for n in FROZEN}


def main():
    from interp.steer import random_direction
    c = PB.Cache("starpilot", "steps")
    idx = np.sort(np.random.default_rng(0).choice(len(c.meta), 1500, replace=False))
    X = np.concatenate([c.x(LAYER, p, idx) for p in OPTS]).astype(np.float64)
    mu = X.mean(0)
    _, S, Vt = np.linalg.svd(X - mu, full_matrices=False)
    D = _dirs()
    sub3 = np.load(PB.DIRS / "fear_sub3_L13.npy")
    Q, _ = np.linalg.qr(np.vstack([*D.values(), sub3]).T)
    rng = np.random.default_rng(7)
    cands = []
    for _ in range(200):
        v = rng.standard_normal(20) @ Vt[:20]
        v -= Q @ (Q.T @ v)
        cands.append(v / np.linalg.norm(v))
    cands = np.array(cands)
    sds = (X @ cands.T).std(0)
    out = {}
    for t in TARGETS:
        tsd = float((X @ D[t]).std())
        i = int(np.argmin(np.abs(sds - tsd)))
        v = cands[i]
        info = dict(method=f"Phase 7 variance-matched control for {t}: candidate {i} of 200 random unit vectors in the top-20 PC "
                           f"subspace at L{LAYER} (option positions, 1500 states, seed 0; candidates seed 7), orthogonal to "
                           f"{FROZEN} and fear_sub3_L13; closest option-position projection SD to the target (interp/controls.py)",
                    tag="starpilot", layer=LAYER, pos="options", target=t, target_proj_sd_options=tsd,
                    proj_sd_options=float(sds[i]), midpoint_c=float((X @ v).mean()),
                    cos_to_frozen={n: float(v @ d) for n, d in D.items()})
        np.save(PB.DIRS / f"ctl7_{t}.npy", v.astype(np.float32))
        (PB.DIRS / f"ctl7_{t}.json").write_text(json.dumps(info, indent=1))
        out[f"ctl7_{t}"] = info
    # rank-3 control
    r3 = np.random.default_rng(8).standard_normal((3, 10)) @ Vt[:10]
    r3 = (r3.T - Q @ (Q.T @ r3.T))
    B, _ = np.linalg.qr(r3)
    B = B.T
    info = dict(method=f"Phase 7 control for the rank-3 ablation: 3 orthonormal random directions in the top-10 PC subspace at L{LAYER} "
                       f"(option positions; seed 8), orthogonal to {FROZEN} and fear_sub3_L13 (interp/controls.py)",
                tag="starpilot", layer=LAYER, pos="options", shape=list(B.shape), centres=[float(x) for x in (X @ B.T).mean(0)],
                proj_sd_options=[float(x) for x in (X @ B.T).std(0)],
                fear_sub3_proj_sd_options=[float(x) for x in (X @ sub3.T).std(0)])
    np.save(PB.DIRS / "ctl7_sub3.npy", B.astype(np.float32))
    (PB.DIRS / "ctl7_sub3.json").write_text(json.dumps(info, indent=1))
    out["ctl7_sub3"] = info
    d = X.shape[1]
    rc = {str(1000 + k): float((X @ random_direction(d, 1000 + k)).mean()) for k in range(10)}
    (PB.DIRS / "ctl7_random_centres.json").write_text(json.dumps(dict(layer=LAYER, pos="options", centres=rc), indent=1))
    out["random_centres"] = rc
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
