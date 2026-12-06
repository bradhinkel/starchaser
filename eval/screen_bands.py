"""Where on screen an agent spends its time and where it dies (DAgger round 4 plan, reports/run1/dagger4-plan.md §4).

    python -m eval.screen_bands runs/dagger3rel/bc_heldout.parquet runs/dagger4/bc_heldout.parquet

The 16 x 16 screen is cut into quarters along x (left -> right, the ship flies right) and, separately, along y. For
each quarter: the share of decisions with the ship there, and the share of deaths whose last decision was there.
Deaths by type use Procgen's death_type: 2, 3 bolts; 4, 7, 8 enemy ships (rams); 5 meteors.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

QUARTERS = ("0-4", "4-8", "8-12", "12-16")
DEATH_KIND = {2: "bolt", 3: "bolt", 4: "ram", 7: "ram", 8: "ram", 5: "meteor"}


def bands(df: pd.DataFrame) -> dict:
    ship = [json.loads(s)["ship"] for s in df.state]
    x = np.array([s["x"] for s in ship])
    y = np.array([s["y"] for s in ship])
    qx = np.clip((x // 4).astype(int), 0, 3)
    qy = np.clip((y // 4).astype(int), 0, 3)
    dead = (df.done.astype(bool) & (df.death_type >= 0)).to_numpy()
    out = {"decisions": int(len(df)), "deaths": int(dead.sum())}
    for name, q in (("x", qx), ("y", qy)):
        out[f"time_{name}"] = {QUARTERS[i]: round(float((q == i).mean()), 3) for i in range(4)}
        out[f"deaths_{name}"] = {QUARTERS[i]: round(float((q[dead] == i).mean()), 3) if dead.any() else None
                                 for i in range(4)}
    kinds = df.loc[dead, "death_type"].map(lambda t: DEATH_KIND.get(int(t), f"type{int(t)}"))
    out["deaths_by_kind"] = {k: int(v) for k, v in kinds.value_counts().items()}
    out["mean_x"], out["mean_y"] = round(float(x.mean()), 2), round(float(y.mean()), 2)
    return out


def main(argv=None):
    paths = (argv or sys.argv[1:])
    res = {p: bands(pd.read_parquet(p, columns=["state", "done", "death_type"])) for p in paths}
    print(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    main()
