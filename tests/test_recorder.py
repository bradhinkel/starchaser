"""The human recorder writes replayable Parquet episodes (driven programmatically, no window)."""
import numpy as np
import pandas as pd
import pytest

from game.env import EnvConfig, level_env, make_env, play_actions
from game.record_human import RecordingWrapper


def test_recorder_episodes_replay(tmp_path):
    env = RecordingWrapper(make_env(EnvConfig(rand_seed=7)), tmp_path, "p0", "test", max_episodes=3)
    rng = np.random.default_rng(3)
    with pytest.raises(SystemExit):
        for _ in range(5000):
            env.act(np.array([int(rng.integers(0, 15))], dtype=np.int32))
    files = sorted(tmp_path.glob("ep*.parquet"))
    assert len(files) == 3 and (tmp_path / "summary.json").exists()
    for f in files:
        df = pd.read_parquet(f)
        assert df.done.iloc[-1] and not df.done.iloc[:-1].any()
        total, n, done, _ = play_actions(level_env(int(df.level_seed.iloc[0])), df.action.tolist())
        assert done and n == len(df) and abs(total - df.reward.sum()) < 1e-6
