"""Check harness/labels.py against the real simulator (game env, CPU).

    python -m harness.label_check --states 400 --out reports/run1/label_check.json

For sampled states of a wander policy (levels 10000+), fork the game with get_state/set_state and:
  1. Ship dynamics: play action a for k steps then `stay`, compare the exported ship position with labels.ship_traj
     at every step (until a death).
  2. Threat: play `stay` for 12 steps; did a bolt kill the ship, and when? Compare with bolt_threat_T (visible only)
     and bolt_threat_8_all (visible + occluded). Misses come from bolts fired after the decision, or from another
     entity killing the ship first; both are counted separately.
  3. Safety: for one random held action, compare labels.safe_hold[a] with "no bolt death within 12 steps".
"""
from __future__ import annotations

import argparse
import json
from collections import Counter

import numpy as np

from game.env import EnvConfig, make_env
from game.state_export import decode
from harness import labels as LB


def step(env, a):
    env.act(np.array([a], dtype=np.int32))
    _, _, first = env.observe()
    st = decode(env.get_info()[0])
    return st, bool(first[0])


def rollout(env, plan, steps):
    """-> list of ship (x, y) per step until death, death_type (-1 none), death step (inf none)."""
    pos = []
    for t in range(steps):
        a = plan[t] if t < len(plan) else LB.STAY
        st, done = step(env, a)
        if done:
            return pos, st["event"]["death_type"], t + 1
        pos.append((st["ship"]["x"], st["ship"]["y"]))
    return pos, -1, np.inf


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--states", type=int, default=400)
    p.add_argument("--k", type=int, default=1)
    p.add_argument("--start-level", type=int, default=10000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None)
    a = p.parse_args(argv)
    rng = np.random.default_rng(a.seed)
    env = make_env(EnvConfig(num=1, start_level=a.start_level, num_levels=200, rand_seed=a.seed))
    st, _ = step(env, LB.STAY)
    move, n, errs = 4, 0, []
    conf = Counter()          # (label, outcome) for bolt_threat_8 visible-only
    conf_all = Counter()
    ttc_err = []
    safe_conf = Counter()
    bolt_states = 0
    while n < a.states:
        # wander policy: hold a move for a few steps, fire sometimes
        for _ in range(int(rng.integers(3, 9))):
            if rng.random() < 0.3:
                move = int(rng.integers(0, 9))
            act = 9 if rng.random() < 0.15 else move
            st, done = step(env, act)
        if not st["ship"]["alive"] or st["meta"]["step"] < 2:
            continue
        lab = LB.compute(st, k=a.k)
        if lab["n_bolts"] == 0 and rng.random() < 0.7:
            continue          # oversample states with bolts
        bolt_states += lab["n_bolts"] > 0
        n += 1
        snap = env.get_state()
        # 1. dynamics for a random action
        act = int(rng.integers(0, LB.N_ACTIONS))
        plan = [act] * a.k if rng.random() < 0.5 else [act] * LB.H_MISS     # half "a then stay", half "hold a"
        pos, dt, ds = rollout(env, plan, LB.H_MISS)
        pred = LB.ship_traj(st["ship"], plan, LB.H_MISS)
        for t, (x, y) in enumerate(pos):
            errs.append(max(abs(x - pred[t, 0]), abs(y - pred[t, 1])))
        bolt_death = dt in LB.BOLTS and ds <= LB.H_MISS
        if lab["n_bolts"] > 0 and len(plan) == LB.H_MISS:
            safe_conf[(lab["safe_hold"][act], not bolt_death)] += 1
        env.set_state(snap)
        # 2. threat under stay
        _, dt, ds = rollout(env, [], 12)
        env.set_state(snap)
        outcome = ("bolt_death" if dt in LB.BOLTS else "other_death") if ds <= 8 else "alive_8"
        conf[(lab["bolt_threat_8"], outcome)] += 1
        conf_all[(lab["bolt_threat_8_all"], outcome)] += 1
        if dt in LB.BOLTS and np.isfinite(lab["ttc_min"]):
            ttc_err.append(ds - lab["ttc_min"])
        st = decode(env.get_info()[0])
    e = np.array(errs)
    def table(c):
        return {f"label={k[0]} outcome={k[1]}": v for k, v in sorted(c.items(), key=str)}
    tp = conf[(True, "bolt_death")]
    res = dict(
        states=n, states_with_bolts=bolt_states, k=a.k,
        ship_steps_compared=int(len(e)), ship_max_err=float(e.max()), ship_frac_err_lt_1e3=float((e < 1e-3).mean()),
        threat8_visible=table(conf), threat8_all=table(conf_all),
        threat8_precision=tp / max(1, sum(v for k, v in conf.items() if k[0])),
        threat8_recall_of_bolt_deaths=tp / max(1, sum(v for k, v in conf.items() if k[1] == "bolt_death")),
        ttc_exact_frac=float(np.mean(np.array(ttc_err) == 0)) if ttc_err else None,
        safe_action_vs_outcome={f"safe={k[0]} survived={k[1]}": v for k, v in sorted(safe_conf.items(), key=str)},
    )
    print(json.dumps(res, indent=1))
    if a.out:
        open(a.out, "w").write(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
