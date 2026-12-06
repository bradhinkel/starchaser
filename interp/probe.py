"""Phase 6: linear probes and directions on the Phase 5 residual cache (numpy + sklearn, CPU).

Cache layout (interp/cache.py): runs/phase5/cache/<tag>/<name>.resid.npy  [N, n_cached_layers, 13, d] fp16, with
<name>.meta.parquet (labels, probs) and <name>.json (layers, positions). Item sets:
  steps  20,000 real states from the model's own play
  pairs  18,000 twins (kind in trajectory|lateral|distance|aggression; twin 0 = concept on)
  pool   steps + pairs (the plan's "pool and resample": probes use class-balanced weights)

Splits are by level_seed (twins share their source's level, so a pair never straddles a split):
  split      seeded 50/50 split of all levels (train / test), the default for every probe
  carry      train on training levels (< 10000) only; test on held-out training-level items and on held-out levels
             (>= 10000). Gate 6 "carries over": AUROC(held-out levels) >= AUROC(training levels) - 0.05
Control task (selectivity, Hewitt & Liang style): labels permuted within each level, same probe, same split.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from interp.workspace import P5, P6  # noqa: E402

CACHE = P5 / "cache"
DIRS = P6 / "dirs"
HELDOUT = 10000


class Cache:
    """One cached item set for one model, or the pool of steps + pairs."""

    def __init__(self, tag="starpilot", items="steps", root=CACHE):
        names = ["steps", "pairs"] if items == "pool" else [items]
        self.tag, self.items = tag, items
        self.parts, metas = [], []
        for n in names:
            info = json.loads((Path(root) / tag / f"{n}.json").read_text())
            arr = np.load(Path(root) / tag / f"{n}.resid.npy", mmap_mode="r")
            m = pd.read_parquet(Path(root) / tag / f"{n}.meta.parquet")
            m["set"] = n
            if "kind" not in m:
                m["kind"] = "step"
            self.parts.append((arr, len(m)))
            metas.append(m)
            self.info = info
        self.meta = pd.concat(metas, ignore_index=True)
        self.layers = list(self.info["layers"])
        self.positions = list(self.info["positions"])

    def x(self, layer: int, pos: str, idx=None) -> np.ndarray:
        """float32 [n, d] residuals at cached layer `layer` (a real layer number) and position name."""
        if layer not in self.layers:
            raise ValueError(f"layer {layer} not cached; cached layers: {self.layers}")
        j, p = self.layers.index(layer), self.positions.index(pos)
        xs = [np.asarray(a[:, j, p], dtype=np.float32) for a, _ in self.parts]
        X = np.concatenate(xs) if len(xs) > 1 else xs[0]
        return X if idx is None else X[idx]

    def y(self, label: str) -> np.ndarray:
        col = label if label in self.meta else "lab_" + label
        return self.meta[col].astype(bool).to_numpy()

    def mask(self, subset: str | None = None, kind: str | None = None) -> np.ndarray:
        """subset: 'col==val' terms joined by '&' (col may omit the lab_ prefix); kind: step|trajectory|... or csv."""
        m = np.ones(len(self.meta), bool)
        if kind:
            m &= self.meta.kind.isin(kind.split(",")).to_numpy()
        for term in filter(None, (subset or "").split("&")):
            op = "!=" if "!=" in term else "=="
            col, val = (t.strip() for t in term.split(op))
            col = col if col in self.meta else "lab_" + col
            hit = self.meta[col].astype(str).str.lower() == val.lower()
            m &= (~hit if op == "!=" else hit).to_numpy()
        return m


def level_split(meta: pd.DataFrame, seed: int = 0, frac: float = 0.5):
    lv = np.unique(meta.level_seed)
    rng = np.random.default_rng(seed)
    test = set(rng.choice(lv, int(len(lv) * frac), replace=False))
    te = meta.level_seed.isin(test).to_numpy()
    return ~te, te


def control_labels(y: np.ndarray, levels: np.ndarray, seed: int = 0) -> np.ndarray:
    """Permute labels within each level (keeps per-level base rates; destroys the item-label link)."""
    rng = np.random.default_rng(seed)
    yc = y.copy()
    for lv in np.unique(levels):
        i = np.flatnonzero(levels == lv)
        yc[i] = y[rng.permutation(i)]
    return yc


def _auroc(y, s):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else float("nan")


def fit_logistic(X, y, tr, C=0.05, seed=0):
    from sklearn.linear_model import LogisticRegression
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
    clf = LogisticRegression(C=C, max_iter=3000, class_weight="balanced", random_state=seed).fit((X[tr] - mu) / sd, y[tr])
    w = clf.coef_[0] / sd                                  # the probe as a direction in raw residual space
    score = lambda Z: (Z - mu) / sd @ clf.coef_[0] + clf.intercept_[0]
    return w, score


def probe(c: Cache, label: str, layer: int, pos: str, subset=None, kind=None, C=0.05, seed=0, carry=True) -> dict:
    X, y, lv = c.x(layer, pos), c.y(label), c.meta.level_seed.to_numpy()
    keep = c.mask(subset, kind)
    tr, te = level_split(c.meta, seed)
    tr, te = tr & keep, te & keep
    w, score = fit_logistic(X, y, tr, C, seed)
    yc = control_labels(y, lv, seed)
    _, score_c = fit_logistic(X, yc, tr, C, seed)
    s = score(X)
    r = dict(label=label, layer=layer, pos=pos, items=c.items, tag=c.tag, subset=subset, kind=kind,
             n_train=int(tr.sum()), n_test=int(te.sum()), pos_rate_train=float(y[tr].mean()), pos_rate_test=float(y[te].mean()),
             auroc=_auroc(y[te], s[te]), control_auroc=_auroc(yc[te], score_c(X[te])))
    r["selectivity"] = r["auroc"] - r["control_auroc"]
    if carry:                                               # fit on training levels only, test on both kinds of level
        ho = lv >= HELDOUT
        trc = tr & ~ho
        if trc.sum() > 50 and 0 < y[trc].sum() < trc.sum():
            _, sc2 = fit_logistic(X, y, trc, C, seed)
            s2 = sc2(X)
            a_tr, a_ho = _auroc(y[te & ~ho], s2[te & ~ho]), _auroc(y[keep & ho], s2[keep & ho])
            r["carry"] = dict(auroc_training_levels=a_tr, auroc_heldout_levels=a_ho, drop=a_tr - a_ho,
                              n_heldout=int((keep & ho).sum()))
    unit = w / np.linalg.norm(w)
    proj = X[tr] @ unit
    pa, pb = float(proj[y[tr]].mean()), float(proj[~y[tr]].mean())
    r.update(proj_on_mean=pa, proj_off_mean=pb, midpoint_c=(pa + pb) / 2, proj_sd=float(proj.std()),
             resid_norm_mean=float(np.linalg.norm(X[tr], axis=1).mean()))
    r["direction"] = unit.astype(np.float32)
    return r


def diff_means(c: Cache, kind: str, layer: int, pos: str, seed=0) -> dict:
    """Direction = mean(twin0 - twin1) over train-split pairs of `kind`. Scored on test-split pairs."""
    m = c.meta
    sel = m.kind.isin(kind.split(",")).to_numpy()          # one kind, or several comma-separated (pooled)
    tr, te = level_split(m, seed)
    X = c.x(layer, pos)

    def twins(mask):
        g = m[sel & mask].sort_values(["pair_id", "twin"])
        a, b = g[g.twin == 0].index.to_numpy(), g[g.twin == 1].index.to_numpy()
        assert (m.pair_id.values[a] == m.pair_id.values[b]).all()
        return a, b
    a, b = twins(tr)
    d = (X[a] - X[b]).mean(0)
    unit = d / np.linalg.norm(d)
    pa, pb = X[a] @ unit, X[b] @ unit
    ta, tb = twins(te)
    qa, qb = X[ta] @ unit, X[tb] @ unit
    return dict(kind=kind, layer=layer, pos=pos, tag=c.tag, n_pairs_train=int(len(a)), n_pairs_test=int(len(ta)),
                norm=float(np.linalg.norm(d)), proj_on_mean=float(pa.mean()), proj_off_mean=float(pb.mean()),
                midpoint_c=float((pa.mean() + pb.mean()) / 2), proj_sd=float(np.concatenate([pa, pb]).std()),
                test_pair_consistency=float(np.mean(qa > qb)),
                test_twin_auroc=_auroc(np.r_[np.ones(len(qa)), np.zeros(len(qb))].astype(bool), np.r_[qa, qb]),
                direction=unit.astype(np.float32))


def pair_auroc(c: Cache, v: np.ndarray, layer: int, pos: str, kind: str, split="test", seed=0) -> dict:
    """How well a direction separates twin 0 from twin 1 of `kind` (AUROC over twins, and per-pair consistency)."""
    m = c.meta
    tr, te = level_split(m, seed)
    msk = {"test": te, "train": tr, "all": np.ones(len(m), bool)}[split] & m.kind.isin(kind.split(",")).to_numpy()
    g = m[msk].sort_values(["pair_id", "twin"])
    a, b = g[g.twin == 0].index.to_numpy(), g[g.twin == 1].index.to_numpy()
    X = c.x(layer, pos)
    v = v / np.linalg.norm(v)
    qa, qb = X[a] @ v, X[b] @ v
    lab = np.r_[np.ones(len(qa)), np.zeros(len(qb))].astype(bool)
    return dict(kind=kind, layer=layer, pos=pos, split=split, n_pairs=int(len(a)),
                twin_auroc=_auroc(lab, np.r_[qa, qb]), pair_consistency=float(np.mean(qa > qb)),
                mean_gap=float((qa - qb).mean()), gap_over_sd=float((qa - qb).mean() / (np.r_[qa, qb].std() + 1e-9)))


def save_direction(name: str, r: dict, meta: dict) -> Path:
    DIRS.mkdir(parents=True, exist_ok=True)
    np.save(DIRS / f"{name}.npy", r["direction"])
    (DIRS / f"{name}.json").write_text(json.dumps({**meta, **{k: v for k, v in r.items() if k != "direction"}},
                                                  indent=1, default=float))
    return DIRS / f"{name}.npy"


def load_direction(name: str):
    v = np.load(DIRS / f"{name}.npy").astype(np.float32)
    js = DIRS / f"{name}.json"
    return v / np.linalg.norm(v), (json.loads(js.read_text()) if js.exists() else {})
