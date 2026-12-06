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
DEADLY = 20.0      # an action whose oracle value is below -DEADLY dies in every simulated continuation
QUOTA = dict(threat=0.20, near=0.25, bolt=0.20, calm=0.35)


def category(df: pd.DataFrame) -> pd.Series:
    thr = df.lab_bolt_threat_8.astype(bool)
    near = df.lab_bolt_near_3.astype(bool) & ~thr
    bolt = df.lab_bolt_present.astype(bool) & ~thr & ~near
    return pd.Series(np.select([thr, near, bolt], ["threat", "near", "bolt"], "calm"), index=df.index)


FIRE_RIGHT, FIRE_LEFT, STAY, TIE_TOL = 9, 10, 4, 1e-6


def teacher_action(row, delta: float) -> int:
    """Round 4 blended teacher: the code player's action if the oracle's values put it within delta of the best,
    else the oracle's choice (delta < 0, or no code_action/oracle_values on the row: the oracle's)."""
    a = int(row.oracle_action)
    ca, ov = getattr(row, "code_action", None), getattr(row, "oracle_values", None)
    if delta < 0 or ca is None or not isinstance(ov, str):
        return a
    v = np.asarray(json.loads(ov), dtype=float)
    return int(ca) if v[int(ca)] >= v.max() - delta else a


def target(row, hard_mix: float, tie_spread: bool = False, delta: float = -1.0) -> dict:
    """(1 - hard_mix) * softmax + hard_mix on the oracle's choice. With tie_spread, when the oracle's choice is a move
    (not fire-right/stay) that is exactly tied with other moves, the hard part is shared equally by those tied actions:
    the oracle's order among equal moves is arbitrary and unlearnable."""
    p = np.asarray(json.loads(row.probs), dtype=float)
    p = p / p.sum()
    a = teacher_action(row, delta)
    t = (1 - hard_mix) * p
    tied = [a]
    if tie_spread and a == int(row.oracle_action) and a not in (FIRE_RIGHT, STAY) and isinstance(getattr(row, "oracle_values", None), str):
        v = np.asarray(json.loads(row.oracle_values), dtype=float)
        tied = [i for i in range(N_ACTIONS) if v[i] >= v[a] - TIE_TOL]
    for i in tied:
        t[i] += hard_mix / len(tied)
    return {i: float(round(x, 6)) for i, x in enumerate(t) if x > 0}


def record(row, hard_mix: float, tag: str, tie_spread: bool = False, coords: str = "abs", delta: float = -1.0) -> dict:
    st = json.loads(row.state)
    req = request(serialize(st, coords=coords), option_order(int(row.level_seed), int(row.step)),
                  target=target(row, hard_mix, tie_spread, delta), label=teacher_action(row, delta))
    req["_meta"] = {"source": "starpilot_oracle", "id": f"{tag}/{row.level_seed}/{row.step}/{row.src}/{row.dup}",
                    "group_id": f"level/{row.level_seed}", "category": row.cat, "explore": bool(row.explore),
                    "dagger": bool(getattr(row, "dagger", False))}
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
    ap.add_argument("--dagger", action="append", default=[], help="oracle-labelled MODEL states (oracle/label_states.py)")
    ap.add_argument("--critical_dup", type=int, default=2, help="copies of DAgger states where the model's action was "
                    "deadly (value < -DEADLY) but an escape existed")
    ap.add_argument("--calm_frac", type=float, default=1.0, help="fraction of non-critical DAgger calm states kept")
    ap.add_argument("--bolt_frac", type=float, default=1.0, help="fraction of non-critical DAgger bolt states kept")
    ap.add_argument("--threat_dup", type=int, default=1, help="copies of every DAgger threat state (lab_bolt_threat_8)")
    ap.add_argument("--tie_spread", action="store_true")
    ap.add_argument("--blend_delta", type=float, default=-1.0, help="round 4 blended teacher (needs code_action from "
                    "oracle/augment_teacher.py); < 0 = plain oracle labels")
    ap.add_argument("--regret_dup", default=None, help="R:N, N copies of non-critical DAgger states whose regret "
                    "(best oracle value - value of the model's action) is >= R")
    ap.add_argument("--threat_col", default="lab_bolt_threat_8", help="label column whose DAgger states get --threat_dup")
    ap.add_argument("--aim_dup", type=int, default=1, help="copies of DAgger states where an enemy is lined up and the "
                    "teacher fires toward it (needs lab_enemy_aligned_* from oracle/augment_teacher.py; round 5)")
    ap.add_argument("--coords", default="abs", choices=["abs", "rel"], help="serializer coordinates (harness/serialize.py)")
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
    dag_card = {}
    if a.dagger:
        dg = pd.concat([pd.read_parquet(x) for x in a.dagger], ignore_index=True)
        assert dg.level_seed.max() < 10000
        dg = dg[~dg.level_seed.between(lo, hi - 1)].copy()          # dev levels stay out
        dg["src"], dg["cat"] = len(a.src), category(dg)
        V = np.array([json.loads(v) for v in dg.oracle_values])
        best, mine = V.max(1), V[np.arange(len(dg)), dg.action.astype(int).values]
        hopeless = best < -DEADLY
        critical = (mine < -DEADLY) & ~hopeless
        drop_calm = (dg.cat == "calm").values & ~critical & (np.random.default_rng([a.seed, 7]).random(len(dg)) >= a.calm_frac)
        drop_bolt = (dg.cat == "bolt").values & ~critical & (np.random.default_rng([a.seed, 8]).random(len(dg)) >= a.bolt_frac)
        drop_calm = drop_calm | drop_bolt
        keep = dg[~hopeless & ~drop_calm]
        crit = dg[critical]
        thr = keep[keep[a.threat_col].astype(bool)] if a.threat_col != "lab_bolt_threat_8" else keep[keep.cat == "threat"]
        reg = keep.iloc[:0]
        if a.regret_dup:
            R, N = a.regret_dup.split(":")
            regret = pd.Series(best - mine, index=dg.index)
            reg = keep[(regret.loc[keep.index] >= float(R)).values & ~critical[dg.index.get_indexer(keep.index)]]
            reg = pd.concat([reg] * (int(N) - 1)) if int(N) > 1 else reg.iloc[:0]
        aim = keep.iloc[:0]
        if a.aim_dup > 1:
            ta = np.array([teacher_action(r, a.blend_delta) for r in keep.itertuples()])
            aim = keep[((ta == FIRE_RIGHT) & keep.lab_enemy_aligned_right.astype(bool).values)
                       | ((ta == FIRE_LEFT) & keep.lab_enemy_aligned_left.astype(bool).values)]
        extra = pd.concat([keep] + [crit] * (a.critical_dup - 1) + [thr] * (a.threat_dup - 1) + [reg]
                          + [aim] * (a.aim_dup - 1))
        dag_card = dict(sources=a.dagger, rows=int(len(dg)), hopeless_dropped=int(hopeless.sum()), calm_frac=a.calm_frac, bolt_frac=a.bolt_frac, calm_dropped=int((drop_calm & ~drop_bolt & ~hopeless).sum()), bolt_dropped=int((drop_bolt & ~hopeless).sum()),
                        critical=int(critical.sum()), critical_dup=a.critical_dup, threat_dup=a.threat_dup, threat_col=a.threat_col,
                        threat_rows=int(len(thr)), aim_dup=a.aim_dup, aim_rows=int(len(aim)), regret_dup=a.regret_dup, regret_extra=int(len(reg)), added=int(len(extra)),
                        category={k: int(v) for k, v in keep.cat.value_counts().items()})
        train = pd.concat([train, extra])
        train = train.iloc[rng.permutation(len(train))]
        train["dup"] = train.groupby(level=0).cumcount()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, part in (("train", train), ("dev", dev)):
        with (out / f"{name}.jsonl").open("w") as f:
            for row in part.itertuples():
                f.write(json.dumps(record(row, a.hard_mix, name, a.tie_spread, a.coords,
                                          a.blend_delta if name == "train" else -1.0)) + "\n")
    sha = {n: hashlib.sha256((out / f"{n}.jsonl").read_bytes()).hexdigest() for n in ("train", "dev")}
    from harness.agent import git_sha
    card = dict(sources=a.src, n_source_rows=int(len(df)), n_train=int(len(train)), n_dev=int(len(dev)),
                dev_levels=a.dev_levels, hard_mix=a.hard_mix, quota=QUOTA, max_dup=a.max_dup, seed=a.seed,
                composition=comp, dagger=dag_card, tie_spread=a.tie_spread, blend_delta=a.blend_delta,
                teacher_is_code_train=float(np.mean([teacher_action(r, a.blend_delta) != int(r.oracle_action)
                                                     for r in train.itertuples()])) if a.blend_delta >= 0 else 0.0, coords=a.coords, train_levels=int(train.level_seed.nunique()),
                explore_frac_train=float(train.explore.mean()),
                oracle_action_dist_train={int(k): int(v) for k, v in train.oracle_action.value_counts().sort_index().items()},
                category_dev={k: int(v) for k, v in dev.cat.value_counts().items()},
                sha256=sha, git=git_sha(), fork=git_sha("third_party/procgen"))
    (out / "card.json").write_text(json.dumps(card, indent=1))
    print(json.dumps(card, indent=1))


if __name__ == "__main__":
    main()
