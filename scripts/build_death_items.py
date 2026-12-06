"""Phase 6 redo death diagnostic: the last N decisions of every game the model lost (Brad approved, 2026-12-06).

    python scripts/build_death_items.py --src runs/dagger5/bc_heldout.parquet --src runs/dagger5/bc_trainlv.parquet \
        --last 10 --out runs/phase5r5/deaths.parquet

Writes the cache item format (interp.cache select) plus: steps_to_death (1 = the final decision), death_type,
death_kind, and the full current labels (harness.labels incl. collision_miss_dist, lethal_near_3), recomputed with k=2.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from harness import labels as LB
from interp.cache import focus_of_step

KIND = {2: "bolt", 3: "bolt", 4: "ram", 7: "ram", 8: "ram", 5: "meteor"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", action="append", required=True)
    p.add_argument("--last", type=int, default=10)
    p.add_argument("--k", type=int, default=2)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    parts = []
    for s in a.src:
        d = pd.read_parquet(s)
        d = d[[c for c in d.columns if not c.startswith("lab_")]]
        d["src"] = s
        end = d[d.done.astype(bool)]
        lost = end[(end.death_type >= 0) & ~end.level_complete.fillna(False).astype(bool)]
        for ep, row in lost.set_index("episode").iterrows():
            g = d[d.episode == ep].sort_values("step").tail(a.last).copy()
            g["steps_to_death"] = range(len(g), 0, -1)
            g["death_type"] = int(row.death_type)
            g["death_kind"] = KIND.get(int(row.death_type), f"type{int(row.death_type)}")
            parts.append(g)
    d = pd.concat(parts, ignore_index=True)
    L = pd.DataFrame([LB.compute(json.loads(s), k=a.k) for s in d.state])
    L.columns = [f"lab_{c}" for c in L.columns]
    d = pd.concat([d.reset_index(drop=True), L], axis=1)
    foc = [focus_of_step(json.loads(s)) for s in d.state]
    d["focus_line"], d["focus_kind"] = [f for f, _ in foc], [k for _, k in foc]
    d["item"] = [f"d{i:05d}" for i in range(len(d))]
    d["order"] = d.order.map(lambda o: o if isinstance(o, str) else json.dumps(list(o)))
    for c in ("lab_miss_dist", "lab_safe_hold", "lab_collision_miss_dist"):
        d[c] = d[c].map(lambda v: [None if (isinstance(x, float) and x != x) else x for x in v])
    keep = ["item", "src", "level_seed", "episode", "step", "action", "order", "text", "focus_line", "focus_kind", "state",
            "steps_to_death", "death_type", "death_kind"] + [c for c in d.columns if c.startswith("lab_")]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    d[keep].to_parquet(a.out)
    last = d[d.steps_to_death == 1]
    card = dict(src=a.src, last=a.last, items=len(d), deaths=int(len(last)),
                by_kind=last.death_kind.value_counts().to_dict(),
                heldout_deaths=int((last.level_seed >= 10000).sum()),
                collision_threat_8_share=float(d.lab_collision_threat_8.mean()))
    Path(a.out).with_suffix(".json").write_text(json.dumps(card, indent=1))
    print(card)


if __name__ == "__main__":
    main()
