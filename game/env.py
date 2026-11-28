"""Thin wrapper around the StarChaser Procgen fork's Starpilot env.

Facts this relies on (see reports/starpilot-notes.md):
  * An episode is fully determined by its level seed: Game::reset() does rand_gen.seed(current_level_seed).
    So env(start_level=s, num_levels=1) plus the action list replays an episode exactly.
  * gym3 semantics: act(a) then observe(); on a terminal step the env auto-resets, so the observation and
    info after a `first=True` step already belong to the next episode.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from procgen import ProcgenGym3Env

ENV_NAME = "starpilot"

# Starpilot's distinct actions (Procgen's 15 combos; 11-14 duplicate 9 = fire right). See starpilot-notes.md.
ACTIONS = {
    0: "left-down", 1: "left", 2: "left-up",
    3: "down", 4: "stay", 5: "up",
    6: "right-down", 7: "right", 8: "right-up",
    9: "fire-right", 10: "fire-left",
}
DISTINCT_ACTIONS = tuple(ACTIONS)


@dataclass
class EnvConfig:
    num: int = 1
    distribution_mode: str = "hard"
    start_level: int = 0
    num_levels: int = 0          # 0 = unbounded level set
    rand_seed: int = 0
    render_hires: bool = False   # adds info["rgb"] at 512x512
    extra: dict = field(default_factory=dict)

    def kwargs(self) -> dict:
        kw = dict(num=self.num, env_name=ENV_NAME, distribution_mode=self.distribution_mode,
                  start_level=self.start_level, num_levels=self.num_levels, rand_seed=self.rand_seed,
                  **self.extra)
        if self.render_hires:
            kw["render_mode"] = "rgb_array"
        return kw


def make_env(cfg: EnvConfig) -> ProcgenGym3Env:
    return ProcgenGym3Env(**cfg.kwargs())


def level_env(level_seed: int, distribution_mode: str = "hard", render_hires: bool = False, **extra) -> ProcgenGym3Env:
    """A single-env that plays exactly one level, for replay and evaluation on fixed levels."""
    return make_env(EnvConfig(num=1, distribution_mode=distribution_mode, start_level=int(level_seed),
                              num_levels=1, render_hires=render_hires, extra=extra))


def play_actions(env: ProcgenGym3Env, actions, stop_at_done: bool = True):
    """Step env (num=1) through `actions`. Returns (total_reward, steps_taken, done, rewards)."""
    rewards = []
    done = False
    for a in actions:
        env.act(np.array([int(a)], dtype=np.int32))
        rew, _, first = env.observe()
        rewards.append(float(rew[0]))
        if first[0]:
            done = True
            if stop_at_done:
                break
    return float(sum(rewards)), len(rewards), done, rewards
