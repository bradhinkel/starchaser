"""Dev-set check that does not depend on the training target (model env, GPU).

    python -m eval.devcheck --run checkpoints/dagger1/kev0.8b-starpilot-dagger1 --dev runs/run1/bc/dev.jsonl \
        --src runs/run1/oracle_train_k2.parquet --src runs/run1/oracle_train_k2_eps.parquet [--coords abs] [--n 600]

Each dev record (built by train/build_bc.py from whole dev levels) is re-serialized with --coords and scored. Its
_meta id "dev/<level>/<step>/<src>/<dup>" points back to the oracle row, whose per-action values give:
  fatal_pick   : the model's argmax dies in every simulated continuation (value < -20) while some action does not
  regret       : best value - value of the model's argmax (0 = as good as the oracle's choice)
  oracle_match : argmax == the oracle's exact choice (depends on the oracle's tie order; reported for continuity)
Broken down by category (threat / near / bolt / calm). Writes <out>.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from harness.schema import NAME_TO_ID, option_order, request
from harness.serialize import preamble, serialize

DEADLY = 20.0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--dev", required=True)
    ap.add_argument("--src", action="append", required=True, help="the oracle Parquets the dev set was built from, in order")
    ap.add_argument("--coords", default="abs")
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    recs = [json.loads(l) for l in open(a.dev)][: a.n]
    srcs = [pd.read_parquet(s, columns=["level_seed", "step", "state", "oracle_values"]).set_index(["level_seed", "step"])
            for s in a.src]
    rows, reqs = [], []
    for r in recs:
        _, lv, step, src, _ = r["_meta"]["id"].split("/")
        o = srcs[int(src)].loc[(int(lv), int(step))]
        st = json.loads(o.state)
        reqs.append(request(serialize(st, coords=a.coords), option_order(int(lv), int(step))))
        rows.append(dict(cat=r["_meta"]["category"], values=np.asarray(json.loads(o.oracle_values)),
                         oracle=NAME_TO_ID[r["questions"]["action"]["label"]]))
    from harness.scorer import KevScorer, ScorerConfig
    s = KevScorer(ScorerConfig(run=a.run, dtype="bf16"))
    pt = preamble(a.coords) + "\n"
    res = []
    for i in range(0, len(reqs), a.batch):
        res += s.score(reqs[i:i + a.batch], prefix_text=pt)
    for row, sc in zip(rows, res):
        pick = NAME_TO_ID[sc["keys"][int(np.asarray(sc["probs"]).argmax())]]
        v = row.pop("values")
        row.update(pick=pick, fatal_pick=bool(v[pick] < -DEADLY and v.max() >= -DEADLY), regret=float(v.max() - v[pick]),
                   oracle_match=bool(pick == row["oracle"]), escapable=bool(v.max() >= -DEADLY))
    d = pd.DataFrame(rows)
    esc = d[d.escapable]
    out = dict(run=a.run, dev=a.dev, coords=a.coords, n=len(d),
               fatal_pick=float(esc.fatal_pick.mean()), median_regret=float(d.regret.median()),
               oracle_match=float(d.oracle_match.mean()),
               by_cat={c: dict(n=int(len(g)), fatal_pick=float(g[g.escapable].fatal_pick.mean()),
                               oracle_match=float(g.oracle_match.mean())) for c, g in d.groupby("cat")})
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
