"""Gate 0 determinism checks.

1. Replay: an episode played on the unbounded level set (random actions standing in for a human) is replayed from
   its level seed alone (start_level=seed, num_levels=1) and gives the same rewards and length.
2. set_state: save a state, play 100 random actions, restore, replay the same actions, identical trajectory (20/20).
"""
import numpy as np

from game.env import EnvConfig, level_env, make_env, play_actions


def _record_episode(env, rng, max_steps=1000):
    seed = int(env.get_info()[0]["level_seed"])
    actions, rewards = [], []
    for _ in range(max_steps):
        a = int(rng.integers(0, 15))
        env.act(np.array([a], dtype=np.int32))
        rew, _, first = env.observe()
        actions.append(a)
        rewards.append(float(rew[0]))
        if first[0]:
            return seed, actions, rewards
    raise AssertionError("episode did not end")


def test_replay_from_level_seed():
    rng = np.random.default_rng(0)
    env = make_env(EnvConfig(rand_seed=123))
    for _ in range(5):
        seed, actions, rewards = _record_episode(env, rng)
        total, n, done, rr = play_actions(level_env(seed), actions)
        assert done and n == len(actions)
        assert rr == rewards, f"level {seed}: replay rewards differ"


def _obs_traj(env, actions):
    out = []
    for a in actions:
        env.act(np.array([a], dtype=np.int32))
        rew, ob, first = env.observe()
        out.append((float(rew[0]), bool(first[0]), ob["rgb"][0].copy()))
    return out


def test_set_state_roundtrip():
    rng = np.random.default_rng(1)
    ok = 0
    for trial in range(20):
        env = level_env(1000 + trial)
        play_actions(env, rng.integers(0, 15, size=int(rng.integers(0, 60))), stop_at_done=True)
        state = env.get_state()
        acts = [int(a) for a in rng.integers(0, 15, size=100)]
        t1 = _obs_traj(env, acts)
        env.set_state(state)
        t2 = _obs_traj(env, acts)
        same = all(r1 == r2 and f1 == f2 and np.array_equal(o1, o2) for (r1, f1, o1), (r2, f2, o2) in zip(t1, t2))
        ok += same
    assert ok == 20, f"set_state determinism {ok}/20"
