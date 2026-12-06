"""DAgger labelling: oracle labels for the states a MODEL visited (CPU, game env).

    python -m oracle.label_states --src runs/dagger1/play_100_475.parquet --k 2 --out runs/dagger1/label_100_475.parquet

Each level is replayed from its seed with the model's logged actions (k frames each). Episodes are fully determined by
the level seed and the actions (game/env.py), and every replayed state is checked against the logged state text before
it is labelled, so a label is never attached to the wrong state. At each state the oracle runs the same search as
oracle/rollout_oracle.py (`decide`, same parameters) and the row records:
  action = the model's executed action, oracle_action = the oracle's choice, probs / oracle_values = the oracle's.
The search's random continuations use their own RNG stream ([seed, level, 2]), separate from the oracle runs.
"""
from __future__ import annotations

import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from game.env import level_env
from game.state_export import decode
from oracle.rollout_oracle import DEFAULTS, N_ACTIONS, _act, decide


def label_level(args):
    level, steps, actions, states, k, p, seed = args
    rng = np.random.default_rng([seed, level, 2])
    env = level_env(level)
    st = decode(env.get_info()[0])
    rows, mismatch = [], 0
    for step, a, logged in zip(steps, actions, states):
        if json.dumps(st) != logged:
            mismatch += 1
            break
        S = env.get_state()
        a_or, vals, target = decide(env, S, k, rng, p)
        rows.append(dict(level_seed=level, episode=level, env=0, step=int(step), action=int(a), oracle_action=int(a_or),
                         explore=False, dagger=True, order=json.dumps(list(range(N_ACTIONS))),
                         probs=json.dumps([round(float(x), 5) for x in target]),
                         oracle_values=json.dumps([round(float(v), 4) for v in vals]), state=logged))
        done = False
        for _ in range(k):
            _, done = _act(env, int(a))
            if done:
                break
        if done:
            break
        st = decode(env.get_info()[0])
    return rows, dict(level=level, labelled=len(rows), logged=len(steps), mismatch=mismatch)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", action="append", required=True)
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--procs", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    for key, v in DEFAULTS.items():
        ap.add_argument(f"--{key.replace('_', '-')}", type=type(v), default=v)
    a = ap.parse_args(argv)
    p = {key: getattr(a, key) for key in DEFAULTS}
    df = pd.concat([pd.read_parquet(s) for s in a.src], ignore_index=True)
    assert df.level_seed.max() < 10000, "DAgger data must come from training levels only"
    jobs = []
    for lv, g in df.groupby("level_seed"):
        g = g.sort_values("step")
        jobs.append((int(lv), g.step.tolist(), g.action.astype(int).tolist(), g.state.tolist(), a.k, p, a.seed))
    t0 = time.perf_counter()
    with Pool(a.procs) as pool:
        res = pool.map(label_level, jobs, chunksize=1)
    out = pd.DataFrame([r for rr, _ in res for r in rr])
    info = pd.DataFrame([i for _, i in res])
    from harness.run_games import add_labels
    out = add_labels(out, a.k)
    for c in ("lab_miss_dist", "lab_safe_hold", "lab_collision_miss_dist"):
        if c in out:
            out[c] = out[c].map(lambda v: [None if (isinstance(x, float) and x != x) else x for x in v])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(a.out, index=False)
    from harness.agent import git_sha
    meta = dict(src=a.src, k=a.k, params=p, seed=a.seed, levels=len(info), logged=int(info.logged.sum()),
                labelled=int(info.labelled.sum()), levels_with_mismatch=int((info.mismatch > 0).sum()),
                oracle_agrees_with_model=float((out.action == out.oracle_action).mean()),
                wall_s=time.perf_counter() - t0, git=git_sha(), fork=git_sha("third_party/procgen"))
    Path(a.out).with_suffix(".json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
