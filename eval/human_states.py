"""Replay recorded human sessions from their level seeds and rebuild the labelled decision table (one row per step,
k = 1), in the same format as harness.run_games, so eval.metrics can score humans like any other agent.

    python -m eval.human_states --sessions data/humans/*-p1-* --out runs/run1/human_p1.parquet
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

from game.env import level_env
from game.state_export import decode


def replay_episode(f: str, ep_id: int) -> list[dict]:
    rec = pd.read_parquet(f).sort_values("step")
    seed = int(rec.level_seed.iloc[0])
    env = level_env(seed)
    st = decode(env.get_info()[0])
    rows = []
    for a, r_rec in zip(rec.action, rec.reward):
        row = dict(env=0, episode=ep_id, level_seed=seed, step=st["meta"]["step"], action=int(a), order="[]", probs="[]",
                   n_tokens=0, prefix_tokens=0, reward=0.0, done=False, death_type=-1, state=json.dumps(st),
                   source=f)
        env.act(np.array([int(a)], dtype=np.int32))
        r, _, first = env.observe()
        row["reward"] = float(r[0])
        info = env.get_info()[0]
        st = decode(info)
        if first[0]:
            ev = st["event"]
            row.update(done=True, death_type=ev["death_type"], episode_len=ev["episode_len"], level_complete=ev["level_complete"])
            rows.append(row)
            break
        rows.append(row)
    return rows


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--sessions", nargs="+", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    rows, ep = [], 0
    for s in a.sessions:
        for f in sorted(glob.glob(str(Path(s) / "ep*.parquet"))):
            rows += replay_episode(f, ep)
            ep += 1
    df = pd.DataFrame(rows)
    from harness.run_games import add_labels
    df = add_labels(df, 1)
    for c in ("lab_miss_dist", "lab_safe_hold", "lab_collision_miss_dist"):
        df[c] = df[c].map(lambda v: [None if (isinstance(x, float) and x != x) else x for x in v])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(a.out, index=False)
    print(f"{ep} episodes, {len(df)} decisions -> {a.out}")


if __name__ == "__main__":
    main()
