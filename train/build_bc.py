"""Behaviour-cloning data for Kev: oracle Parquet(s) -> kev.train JSONL (one request per line, soft target + label).

    python -m train.build_bc --src runs/run1/oracle_train_k2.parquet --src runs/run1/oracle_train_k2_eps.parquet \
        --n 40000 --dev_levels 475:500 --out runs/run1/bc

* Text is exactly what the agent sends at play time: harness.serialize.serialize(state) (rules preamble included) and
  harness.schema.request(...). Kev's trainer re-permutes the options of every soft-target question each epoch.
* Target = (1 - hard_mix) * oracle softmax + hard_mix * one-hot(oracle's choice). The softmax alone spreads mass evenly
  over exactly tied actions (often all 11), so its argmax would not reproduce the oracle's tie-break (fire right, then
  stay): the model would drift where the oracle never goes. The one-hot part keeps the oracle's trajectory; the soft
  part keeps which actions are deadly.
* Oversampling by visible-only labels (CLAUDE.md 6): threat (lab_bolt_threat_8), near-but-not-threat (lab_bolt_near_3),
  other bolt states, and calm states, drawn to fixed quotas (with replacement only when a category is short).
* Dev split: whole levels (default 475-499) kept out of training, natural distribution; held-out game levels are >= 10000.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from harness.schema import option_order, request
from harness.serialize import serialize

N_ACTIONS = 11
QUOTA = dict(threat=0.20, near=0.25, bolt=0.20, calm=0.35)


def category(df: pd.DataFrame) -> pd.Series:
    thr = df.lab_bolt_threat_8.astype(bool)
    near = df.lab_bolt_near_3.astype(bool) & ~thr
    bolt = df.lab_bolt_present.astype(bool) & ~thr & ~near
    return pd.Series(np.select([thr, near, bolt], ["threat", "near", "bolt"], "calm"), index=df.index)


def target(row, hard_mix: float) -> dict:
    p = np.asarray(json.loads(row.probs), dtype=float)
    p = p / p.sum()
    a = int(row.oracle_action)
    t = (1 - hard_mix) * p
    t[a] += hard_mix
    return {i: float(round(x, 6)) for i, x in enumerate(t) if x > 0}


def record(row, hard_mix: float, tag: str) -> dict:
    st = json.loads(row.state)
    req = request(serialize(st), option_order(int(row.level_seed), int(row.step)), target=target(row, hard_mix),
                  label=int(row.oracle_action))
    req["_meta"] = {"source": "starpilot_oracle", "id": f"{tag}/{row.level_seed}/{row.step}/{row.src}/{row.dup}",
                    "group_id": f"level/{row.level_seed}", "category": row.cat, "explore": bool(row.explore)}
    return req


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", action="append", required=True)
    ap.add_argument("--n", type=int, default=40000)
    ap.add_argument("--n_dev", type=int, default=2000)
    ap.add_argument("--dev_levels", default="475:500")
    ap.add_argument("--hard_mix", type=float, default=0.5)
    ap.add_argument("--max_dup", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    rng = np.random.default_rng(a.seed)
    parts = []
    for j, path in enumerate(a.src):
        d = pd.read_parquet(path)
        d["src"] = j
        if "oracle_action" not in d:
            d["oracle_action"] = d["action"]
        if "explore" not in d:
            d["explore"] = False
        parts.append(d)
    df = pd.concat(parts, ignore_index=True)
    assert df.level_seed.max() < 10000, "training data must not touch held-out levels (>= 10000)"
    df["cat"] = category(df)
    lo, hi = map(int, a.dev_levels.split(":"))
    is_dev = df.level_seed.between(lo, hi - 1)
    pool, dev = df[~is_dev], df[is_dev]

    picks, comp = [], {}
    for cat, frac in QUOTA.items():
        c = pool[pool.cat == cat]
        want = int(round(frac * a.n))
        want = min(want, a.max_dup * len(c))
        idx = rng.choice(c.index.values, size=want, replace=want > len(c))
        picks.append(idx)
        comp[cat] = dict(available=int(len(c)), drawn=int(want), unique=int(len(set(idx))))
    idx = np.concatenate(picks)
    rng.shuffle(idx)
    train = pool.loc[idx].copy()
    train["dup"] = train.groupby(level=0).cumcount()
    dev = dev.loc[rng.choice(dev.index.values, size=min(a.n_dev, len(dev)), replace=False)].copy()
    dev["dup"] = 0

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, part in (("train", train), ("dev", dev)):
        with (out / f"{name}.jsonl").open("w") as f:
            for row in part.itertuples():
                f.write(json.dumps(record(row, a.hard_mix, name)) + "\n")
    sha = {n: hashlib.sha256((out / f"{n}.jsonl").read_bytes()).hexdigest() for n in ("train", "dev")}
    from harness.agent import git_sha
    card = dict(sources=a.src, n_source_rows=int(len(df)), n_train=int(len(train)), n_dev=int(len(dev)),
                dev_levels=a.dev_levels, hard_mix=a.hard_mix, quota=QUOTA, max_dup=a.max_dup, seed=a.seed,
                composition=comp, train_levels=int(train.level_seed.nunique()),
                explore_frac_train=float(train.explore.mean()),
                oracle_action_dist_train={int(k): int(v) for k, v in train.oracle_action.value_counts().sort_index().items()},
                category_dev={k: int(v) for k, v in dev.cat.value_counts().items()},
                sha256=sha, git=git_sha(), fork=git_sha("third_party/procgen"))
    (out / "card.json").write_text(json.dumps(card, indent=1))
    print(json.dumps(card, indent=1))


if __name__ == "__main__":
    main()
