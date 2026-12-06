"""Add the code player's choice and the collision-course label to oracle-labelled states (CPU).

    python -m oracle.augment_teacher --src runs/dagger3/label_greedy.parquet --out runs/dagger4/aug/dagger3_greedy.parquet

Adds, per row (computed from the logged state only, visible entities only, as the model sees them):
  code_action         the tier 2 code player's action (harness.code_player.Code2, frozen at d28dc0f)
  lab_collision_ttc, lab_collision_threat_8   harness.labels: any visible lethal object on course to hit (fear scope)
  lab_enemy_aligned_right, lab_enemy_aligned_left   harness.labels: an enemy in the ship's shot lane on that side
train.build_bc --teacher blend then uses code_action where the oracle's own search rates it nearly as good as its
best action (DAgger round 4, reports/run1/dagger4-plan.md).
"""
from __future__ import annotations

import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

import pandas as pd


def _work(args):
    states, k = args
    from harness import labels as LB
    from harness.code_player import Code2
    p = Code2(k=k)
    out = []
    for s in states:
        st = json.loads(s)
        L = LB.compute(st, k=k)
        out.append((int(p.act(st)), float(L["collision_ttc"]), bool(L["collision_threat_8"]),
                    bool(L["enemy_aligned_right"]), bool(L["enemy_aligned_left"])))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--procs", type=int, default=20)
    a = ap.parse_args(argv)
    t0 = time.perf_counter()
    df = pd.read_parquet(a.src)
    S = df.state.tolist()
    chunks = [(S[i:i + 500], a.k) for i in range(0, len(S), 500)]
    with Pool(a.procs) as pool:
        res = [r for part in pool.map(_work, chunks) for r in part]
    df["code_action"] = [r[0] for r in res]
    df["lab_collision_ttc"] = [r[1] for r in res]
    df["lab_collision_threat_8"] = [r[2] for r in res]
    df["lab_enemy_aligned_right"] = [r[3] for r in res]           # round 5 aimed-shot weighting (build_bc --aim_dup)
    df["lab_enemy_aligned_left"] = [r[4] for r in res]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(a.out, index=False)
    from harness.agent import git_sha
    meta = dict(src=a.src, rows=len(df), k=a.k, collision_rate=float(df.lab_collision_threat_8.mean()),
                aligned_rate=float((df.lab_enemy_aligned_right | df.lab_enemy_aligned_left).mean()),
                code_agrees_oracle=float((df.code_action == df.get("oracle_action", df.action)).mean()),
                wall_s=round(time.perf_counter() - t0, 1), git=git_sha())
    Path(a.out).with_suffix(".json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
