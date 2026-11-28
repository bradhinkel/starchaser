"""Replay recorded human episodes from (level_seed, actions) and check the score and length match.

    python -m game.replay_check [data/humans/<session> ...]    # default: every session
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

from game.env import level_env, play_actions

ROOT = Path(__file__).resolve().parents[1]


def check_episode(path: Path, distribution_mode: str) -> dict:
    df = pd.read_parquet(path).sort_values("step")
    seed = int(df.level_seed.iloc[0])
    total, n, done, _ = play_actions(level_env(seed, distribution_mode), df.action.tolist())
    rec_total, rec_n = float(df.reward.sum()), len(df)
    return dict(file=str(path.relative_to(ROOT)), level_seed=seed, recorded=(rec_total, rec_n),
                replayed=(total, n), match=(abs(total - rec_total) < 1e-6 and n == rec_n and done))


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    sessions = [Path(s).resolve() for s in argv] or sorted(p for p in (ROOT / "data/humans").iterdir() if p.is_dir())
    results = []
    for s in sessions:
        cfg = json.loads((s / "config.json").read_text())
        for ep in sorted(s.glob("ep*.parquet")):
            r = check_episode(ep, cfg["distribution_mode"])
            results.append(r)
            print(("OK  " if r["match"] else "FAIL"), r)
    print(f"{sum(r['match'] for r in results)}/{len(results)} episodes replay exactly")
    return results


if __name__ == "__main__":
    main()
