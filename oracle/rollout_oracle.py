"""Rollout oracle: search on the real simulator (CPU, game env). Full state, including occluded entities.

    python -m oracle.rollout_oracle --levels 10000:10100 --k 1 --out runs/run1/oracle_k1.parquet [--procs 20]

At each decision: get_state S; for every action a and every continuation policy c, set_state(S), play a for k steps,
then c until the horizon H; return = sum of gamma^t r_t, minus DEATH if the ship dies (a finish ends the episode with
+10 and no penalty). value(a) = max_c return + ROBUST * mean_c return (prefer actions that work under more futures).
The oracle plays argmax value and logs soft targets softmax(value / TAU) in action-id order. Exact ties are common
(often every action scores 0 over the horizon); they break by TIE_PRIORITY: fire right (free, may hit something), stay,
fire left, then moves. (Lowest-id tie-breaking made the ship drift to the bottom-left corner: action 0 on 49% of
decisions.)
Continuations: stay; hold a; and two seeded random move sequences (fixed per decision, shared across actions).
Because set_state restores the RNGs too, the chosen action's future is exactly one of the simulated ones.
--eps (DAgger-lite, for behaviour-cloning data): with probability eps the EXECUTED action is a uniform random one, but the
row is still labelled by the oracle (`oracle_action`, `probs`), so the data shows how to recover from off-policy states.
Scores from an eps > 0 run are not oracle scores.
--blend-delta D (DAgger round 4 teacher, reports/run1/dagger4-plan.md): play the tier 2 code player's action
(harness.code_player.Code2 on the visible state) whenever the search values it within D of the best action, else the
oracle's. D < 0 (default) is the plain oracle.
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

N_ACTIONS, STAY = 11, 4
TIE_PRIORITY = (9, 4, 10, 7, 1, 5, 3, 8, 2, 6, 0)
TIE_TOL = 1e-6
DEFAULTS = dict(H=20, gamma=0.98, death=50.0, robust=0.25, tau=1.0, n_random=2)


def _act(env, a):
    env.act(np.array([a], dtype=np.int32))
    r, _, first = env.observe()
    return float(r[0]), bool(first[0])


def rollout(env, S, first_plan, cont, H, gamma, death):
    env.set_state(S)
    ret = 0.0
    for t in range(H):
        a = first_plan[t] if t < len(first_plan) else cont[t]
        r, done = _act(env, a)
        ret += (gamma ** t) * r
        if done:
            if r < 10:            # died (a finish pays +10 and ends the episode)
                ret -= (gamma ** t) * death
            break
    return ret


def decide(env, S, k, rng, p):
    H = p["H"]
    randoms = [list(rng.integers(0, 9, size=H)) for _ in range(p["n_random"])]
    vals = np.zeros(N_ACTIONS)
    per = np.zeros((N_ACTIONS, 2 + p["n_random"]))
    for a in range(N_ACTIONS):
        conts = [[STAY] * H, [a] * H] + randoms
        for j, c in enumerate(conts):
            per[a, j] = rollout(env, S, [a] * k, c, H, p["gamma"], p["death"])
        vals[a] = per[a].max() + p["robust"] * per[a].mean()
    env.set_state(S)
    z = (vals - vals.max()) / p["tau"]
    target = np.exp(z) / np.exp(z).sum()
    best = vals.max()
    a = next(x for x in TIE_PRIORITY if vals[x] >= best - TIE_TOL)
    return a, vals, target


def blend(a_or, vals, code_a, delta):
    """The blended teacher: the code player's action if the oracle's search rates it within delta of the best."""
    return int(code_a) if delta >= 0 and vals[int(code_a)] >= vals.max() - delta else int(a_or)


def play_level(args):
    level, k, p, seed, eps, delta = args
    code = None
    if delta >= 0:
        from harness.code_player import Code2
        code = Code2(k=k)
    rng = np.random.default_rng([seed, level])
    erng = np.random.default_rng([seed, level, 1])   # separate stream: eps=0 runs are unchanged
    env = level_env(level)
    rows, t0 = [], time.perf_counter()
    st = decode(env.get_info()[0])
    total, done, step = 0.0, False, 0
    while not done:
        S = env.get_state()
        a_or, vals, target = decide(env, S, k, rng, p)
        if code is not None:
            a_or = blend(a_or, vals, code.act(st), delta)
        explore = bool(eps > 0 and erng.random() < eps)
        a = int(erng.integers(0, N_ACTIONS)) if explore else a_or
        row = dict(env=0, episode=level, level_seed=level, step=st["meta"]["step"], action=a, oracle_action=a_or, explore=explore,
                   order=json.dumps(list(range(N_ACTIONS))), probs=json.dumps([round(float(x), 5) for x in target]),
                   oracle_values=json.dumps([round(float(v), 4) for v in vals]), n_tokens=0, prefix_tokens=0,
                   reward=0.0, done=False, death_type=-1, state=json.dumps(st))
        for _ in range(k):
            r, done = _act(env, a)
            row["reward"] += r
            step += 1
            if done:
                ev = decode(env.get_info()[0])["event"]
                row.update(done=True, death_type=ev["death_type"], episode_len=ev["episode_len"],
                           level_complete=ev["level_complete"])
                break
        total += row["reward"]
        rows.append(row)
        if not done:
            st = decode(env.get_info()[0])
    return rows, dict(level=level, score=total, steps=step, seconds=time.perf_counter() - t0,
                      level_complete=bool(rows[-1].get("level_complete", False)), death_type=rows[-1]["death_type"])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", default="10000:10100")
    ap.add_argument("--k", type=int, default=1)
    ap.add_argument("--procs", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eps", type=float, default=0.0, help="probability the executed action is random (labels stay the oracle's)")
    for key, v in DEFAULTS.items():
        ap.add_argument(f"--{key.replace('_', '-')}", type=type(v), default=v)
    ap.add_argument("--blend-delta", type=float, default=-1.0, help="play the code player's action when within this "
                    "of the oracle's best value (round 4 teacher); < 0 = plain oracle")
    ap.add_argument("--no-labels", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    lo, hi = map(int, a.levels.split(":"))
    p = {key: getattr(a, key) for key in DEFAULTS}
    t0 = time.perf_counter()
    with Pool(a.procs) as pool:
        res = pool.map(play_level, [(lv, a.k, p, a.seed, a.eps, a.blend_delta) for lv in range(lo, hi)], chunksize=1)
    rows = [r for rr, _ in res for r in rr]
    eps = pd.DataFrame([e for _, e in res])
    df = pd.DataFrame(rows)
    if not a.no_labels:
        from harness.run_games import add_labels
        df = add_labels(df, a.k)
        for c in ("lab_miss_dist", "lab_safe_hold", "lab_collision_miss_dist"):
            df[c] = df[c].map(lambda v: [None if (isinstance(x, float) and x != x) else x for x in v])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(a.out, index=False)
    from harness.agent import git_sha
    meta = dict(levels=a.levels, k=a.k, params=p, seed=a.seed, eps=a.eps, blend_delta=a.blend_delta, explored=int(df.explore.sum()), git=git_sha(), fork=git_sha("third_party/procgen"),
                wall_s=time.perf_counter() - t0, decisions=len(df), episodes=len(eps),
                mean_score=float(eps.score.mean()), se_score=float(eps.score.std() / np.sqrt(len(eps))),
                mean_steps=float(eps.steps.mean()), finish_rate=float(eps.level_complete.mean()),
                deaths={int(k): int(v) for k, v in eps[~eps.level_complete].death_type.value_counts().items()},
                cpu_s_per_decision=float(eps.seconds.sum() / max(1, len(df))))
    Path(a.out).with_suffix(".json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
