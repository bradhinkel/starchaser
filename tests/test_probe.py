"""Phase 6 probe utilities on a tiny synthetic cache (model env: needs sklearn)."""
import json

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")
from interp import probe as PB  # noqa: E402


def _cache(tmp_path, n_pairs=200, d=16):
    rng = np.random.default_rng(0)
    v = np.zeros(d, np.float32)
    v[3] = 1.0
    rows, X = [], []
    for i in range(n_pairs):
        base = rng.standard_normal(d).astype(np.float32)
        for tw in (0, 1):
            x = base + (1.5 if tw == 0 else -1.5) * v
            rows.append(dict(pair_id=f"p{i}", twin=tw, kind="trajectory", level_seed=i % 40 + (10000 if i % 2 else 0),
                             lab_bolt_threat_8=tw == 0, item=f"p{i}_{tw}", probs="[]"))
            X.append(x)
    X = np.stack(X)[:, None, None, :].repeat(2, 1).repeat(13, 2).astype(np.float16)
    out = tmp_path / "starpilot"
    out.mkdir()
    np.save(out / "pairs.resid.npy", X)
    pd.DataFrame(rows).to_parquet(out / "pairs.meta.parquet")
    (out / "pairs.json").write_text(json.dumps(dict(layers=[0, 5], positions=["decide"] + [f"opt{a}" for a in range(11)] + ["focus"])))
    return PB.Cache("starpilot", "pairs", root=tmp_path), v


def test_split_and_control(tmp_path):
    c, _ = _cache(tmp_path)
    tr, te = PB.level_split(c.meta)
    assert not (set(c.meta.level_seed[tr]) & set(c.meta.level_seed[te]))
    y = c.y("bolt_threat_8")
    yc = PB.control_labels(y, c.meta.level_seed.to_numpy())
    for lv in np.unique(c.meta.level_seed):
        k = c.meta.level_seed.to_numpy() == lv
        assert y[k].sum() == yc[k].sum()


def test_probe_and_diff_means_find_planted_direction(tmp_path):
    c, v = _cache(tmp_path)
    r = PB.probe(c, "bolt_threat_8", 5, "focus")
    assert r["auroc"] > 0.95 and abs(r["control_auroc"] - 0.5) < 0.15 and abs(r["direction"] @ v) > 0.5
    dm = PB.diff_means(c, "trajectory", 5, "focus")
    assert dm["test_pair_consistency"] == 1.0 and abs(dm["direction"] @ v) > 0.9
    pa = PB.pair_auroc(c, v, 5, "focus", "trajectory")
    assert pa["twin_auroc"] > 0.95
    with pytest.raises(ValueError):
        c.x(3, "focus")
