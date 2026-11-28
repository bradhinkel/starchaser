"""Play Starpilot with the keyboard (Procgen's interactive window, 15 steps/s) and record every episode.

    source scripts/env.sh
    python -m game.record_human --player p1 [--episodes 10] [--distribution-mode hard]

Keys (Procgen defaults): arrow keys move, D = fire right, A = fire left. Esc quits.
Each finished episode is written to data/humans/<session>/ep<NNN>.parquet with one row per step:
player, session, episode, level_seed, step, action, reward, done. An episode is replayable from
(level_seed, actions) alone -- see game/replay_check.py.
Player IDs are pseudonymous (p1, p2, ...). Do not use real names.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from gym3 import Wrapper
from procgen.interactive import ProcgenInteractive

from game.env import EnvConfig, make_env

ROOT = Path(__file__).resolve().parents[1]


class RecordingWrapper(Wrapper):
    def __init__(self, env, out_dir: Path, player: str, session: str, max_episodes: int | None):
        super().__init__(env)
        self.out_dir, self.player, self.session = out_dir, player, session
        self.max_episodes = max_episodes
        self.episode = 0
        self.rows: list[dict] = []
        self.level_seed = int(env.get_info()[0]["level_seed"])
        self.scores: list[tuple[float, int]] = []

    def act(self, ac):
        self._pending = int(np.asarray(ac).reshape(-1)[0])
        super().act(ac)
        rew, _, first = super().observe()
        self.rows.append(dict(player=self.player, session=self.session, episode=self.episode,
                              level_seed=self.level_seed, step=len(self.rows), action=self._pending,
                              reward=float(rew[0]), done=bool(first[0])))
        if first[0]:
            self._flush()

    def _flush(self):
        df = pd.DataFrame(self.rows)
        path = self.out_dir / f"ep{self.episode:03d}.parquet"
        df.to_parquet(path, index=False)
        score, n = float(df.reward.sum()), len(df)
        self.scores.append((score, n))
        print(f"episode {self.episode}: level {self.level_seed} score {score:g} steps {n} -> {path.name}", flush=True)
        self.episode += 1
        self.rows = []
        self.level_seed = int(self.env.get_info()[0]["level_seed"])  # already reset to the next episode
        if self.max_episodes and self.episode >= self.max_episodes:
            self._summary()
            raise SystemExit(0)

    def _summary(self):
        s = np.array([x[0] for x in self.scores]) if self.scores else np.zeros(0)
        n = np.array([x[1] for x in self.scores]) if self.scores else np.zeros(0)
        info = dict(player=self.player, session=self.session, episodes=len(self.scores),
                    mean_score=float(s.mean()) if len(s) else None, mean_steps=float(n.mean()) if len(n) else None,
                    scores=[x[0] for x in self.scores], steps=[x[1] for x in self.scores])
        (self.out_dir / "summary.json").write_text(json.dumps(info, indent=1))
        print(json.dumps(info))


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--player", required=True, help="pseudonymous id, e.g. p1")
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--distribution-mode", default="hard")
    p.add_argument("--start-level", type=int, default=0)
    p.add_argument("--num-levels", type=int, default=0)
    p.add_argument("--rand-seed", type=int, default=None, help="default: time-based, logged")
    p.add_argument("--tps", type=int, default=15)
    a = p.parse_args(argv)
    seed = a.rand_seed if a.rand_seed is not None else int(time.time()) % 100000
    session = time.strftime("%Y%m%d-%H%M%S") + f"-{a.player}"
    out = ROOT / "data/humans" / session
    out.mkdir(parents=True, exist_ok=True)
    cfg = EnvConfig(num=1, distribution_mode=a.distribution_mode, start_level=a.start_level,
                    num_levels=a.num_levels, rand_seed=seed, render_hires=True)
    (out / "config.json").write_text(json.dumps(dict(cfg.__dict__, tps=a.tps)))
    env = RecordingWrapper(make_env(cfg), out, a.player, session, a.episodes)
    print(f"session {session}  rand_seed {seed}  -> {out}")
    ia = ProcgenInteractive(env, info_key="rgb", width=768, height=768, tps=a.tps)
    try:
        ia.run()
    finally:
        if env.scores and not (out / "summary.json").exists():
            env._summary()


if __name__ == "__main__":
    main()
