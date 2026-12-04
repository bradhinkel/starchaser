"""Model plays Starpilot through the game server: serialize -> score -> act (argmax or sample) -> hold k steps -> log.

    # terminal 1 (game env, py3.10):  python -m game.server --num 8 --start-level 10000 --num-levels 100 --rand-seed 0
    # terminal 2 (model env, py3.12): python -m harness.agent --episodes 16 --k 1 --run jaredpalmer/kev-0.8b --out runs/smoke.parquet

One row per decision: env, episode, level_seed, step, action, probs (option order), order, reward over the k held
steps, done, death_type, prompt tokens, timings, and the decoded state (JSON) for labels. Episodes are counted when
they END, so the batch keeps running until the requested number have finished.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

from game.client import GameClient
from harness.schema import ACTIONS, NAME_TO_ID, option_order, request
from harness.serialize import preamble, serialize


def git_sha(path=".") -> str:
    try:
        return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def play(scorer, client: GameClient, episodes: int, k: int = 1, sample: bool = False, seed: int = 0,
         max_steps: int = 1000, keep_text: bool = False, log_every: int = 0, coords: str = "abs") -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    num = client.info()["num"]
    obs = client.observe(states=True)
    ep_id = list(range(num))
    next_ep = num
    ep_seed = list(obs["level_seeds"])
    finished, rows, t_start = 0, [], time.perf_counter()
    pending = [None] * num   # last decision row per env, filled with reward/done as the held steps play out
    pt = preamble(coords) + "\n"
    while finished < episodes:
        states = obs["states"]
        reqs, orders = [], []
        for i in range(num):
            order = option_order(ep_seed[i], states[i]["meta"]["step"])
            orders.append(order)
            reqs.append(request(serialize(states[i], coords=coords), order))
        t0 = time.perf_counter()
        if getattr(scorer, "wants_states", False):     # code players (harness.code_player) read the decoded state
            scorer.states = states
        scored = scorer.score(reqs, prefix_text=pt)
        t_score = (time.perf_counter() - t0) / num
        actions = []
        for i, sc in enumerate(scored):
            p = sc["probs"]
            j = int(rng.choice(len(p), p=p / p.sum())) if sample else int(p.argmax())
            a = NAME_TO_ID[sc["keys"][j]]
            actions.append(a)
            row = dict(env=i, episode=ep_id[i], level_seed=ep_seed[i], step=states[i]["meta"]["step"], action=a,
                       order=json.dumps(orders[i]), probs=json.dumps([round(float(x), 5) for x in p]),
                       n_tokens=sc["n_tokens"], prefix_tokens=sc.get("prefix_tokens", 0), score_ms=t_score * 1e3,
                       reward=0.0, done=False, death_type=-1, state=json.dumps(states[i]))
            if keep_text:
                row["text"] = reqs[i]["state"]
            rows.append(row)
            pending[i] = row
        alive = [True] * num
        for _ in range(k):
            obs = client.step(actions, states=True)
            for i in range(num):
                if not alive[i]:
                    continue
                pending[i]["reward"] += obs["rewards"][i]
                if obs["firsts"][i]:
                    ev = obs["states"][i]["event"]
                    pending[i].update(done=True, death_type=ev["death_type"], episode_len=ev["episode_len"],
                                      level_complete=ev["level_complete"])
                    alive[i] = False
                    finished += 1
                    ep_id[i], next_ep = next_ep, next_ep + 1
                    ep_seed[i] = obs["level_seeds"][i]
            if not any(alive):
                break
            # an env whose episode ended mid-hold just starts its new episode with the held action (rare; logged)
        if log_every and len(rows) % log_every < num:
            el = time.perf_counter() - t_start
            print(f"{len(rows)} decisions, {finished} episodes, {len(rows) / el:.1f} decisions/s", flush=True)
    return pd.DataFrame(rows)


def play_levels(scorer, clients: list, levels: list[int], k: int = 1, sample: bool = False, seed: int = 0,
                coords: str = "abs", log_every: int = 0) -> pd.DataFrame:
    """Play each level in `levels` exactly once, `len(clients)` levels at a time, scoring all live states in one batch.

    Each client owns a 1-env game server. A slot resets its server to the next level (start_level=lv, num_levels=1,
    as the sequential --levels path does), plays until the episode ends, then takes the next level. Per level the
    sampler is np.random.default_rng(seed + lv), so the result equals one sequential `play(..., episodes=1)` per
    level, except for bf16 batch-padding noise in the scores (|dp| ~ 0.005; can rarely flip a near-tied argmax).
    Rows carry episode = level, env = slot.

    Measured 2026-12-04 (Kev 0.8B, laptop RTX 5070, 16 held-out levels): no speedup (24.1 vs 23.6 decisions/s), because
    scoring is GPU-bound at batch 1 (37 ms/state at batch 1, 41 ms at 8: eager DeltaNet path). 13/16 levels identical
    to sequential play; 3 diverge after 29-69 decisions through batch-padding noise. Kev 9B on an A40 (~430 new tokens
    per state after the cached preamble) is also near compute-bound, so expect at most a modest gain there.
    """
    todo = list(levels)[::-1]
    slots = []                                     # dict(client, lv, rng, ep_seed, obs) per active slot

    def start(i, c):
        lv = todo.pop()
        c.reset(start_level=lv, num_levels=1)
        obs = c.observe(states=True)
        return dict(i=i, c=c, lv=lv, rng=np.random.default_rng(seed + lv), ep_seed=obs["level_seeds"][0], obs=obs)

    for i, c in enumerate(clients):
        if todo:
            slots.append(start(i, c))
    rows, done_n, t_start, pt = [], 0, time.perf_counter(), preamble(coords) + "\n"
    while slots:
        reqs, orders = [], []
        for s in slots:
            st = s["obs"]["states"][0]
            order = option_order(s["ep_seed"], st["meta"]["step"])
            orders.append(order)
            reqs.append(request(serialize(st, coords=coords), order))
        t0 = time.perf_counter()
        if getattr(scorer, "wants_states", False):
            scorer.states = [s["obs"]["states"][0] for s in slots]
        scored = scorer.score(reqs, prefix_text=pt)
        t_score = (time.perf_counter() - t0) / len(slots)
        nxt = []
        for s, sc, order in zip(slots, scored, orders):
            p, st = sc["probs"], s["obs"]["states"][0]
            j = int(s["rng"].choice(len(p), p=p / p.sum())) if sample else int(p.argmax())
            a = NAME_TO_ID[sc["keys"][j]]
            row = dict(env=s["i"], episode=s["lv"], level_seed=s["ep_seed"], step=st["meta"]["step"], action=a,
                       order=json.dumps(order), probs=json.dumps([round(float(x), 5) for x in p]),
                       n_tokens=sc["n_tokens"], prefix_tokens=sc.get("prefix_tokens", 0), score_ms=t_score * 1e3,
                       reward=0.0, done=False, death_type=-1, state=json.dumps(st))
            rows.append(row)
            ended = False
            for _ in range(k):
                obs = s["c"].step([a], states=True)
                row["reward"] += obs["rewards"][0]
                if obs["firsts"][0]:
                    ev = obs["states"][0]["event"]
                    row.update(done=True, death_type=ev["death_type"], episode_len=ev["episode_len"],
                               level_complete=ev["level_complete"])
                    ended = True
                    break
            s["obs"] = obs
            if not ended:
                nxt.append(s)
            else:
                done_n += 1
                if todo:
                    nxt.append(start(s["i"], s["c"]))
        slots = nxt
        if log_every and len(rows) % log_every < len(scored):
            el = time.perf_counter() - t_start
            print(f"{len(rows)} decisions, {done_n}/{len(levels)} levels, {len(rows) / el:.1f} decisions/s", flush=True)
    return pd.DataFrame(rows)


def main(argv=None):
    from harness.scorer import make_scorer
    p = argparse.ArgumentParser()
    p.add_argument("--addr", default="tcp://127.0.0.1:5555")
    p.add_argument("--run", default="jaredpalmer/kev-0.8b")
    p.add_argument("--dtype", default="bf16")
    p.add_argument("--episodes", type=int, default=8)
    p.add_argument("--k", type=int, default=1)
    p.add_argument("--sample", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--keep-text", action="store_true")
    p.add_argument("--out", default="runs/agent.parquet")
    a = p.parse_args(argv)
    scorer = make_scorer({"run": a.run, "dtype": a.dtype})
    client = GameClient(a.addr)
    t0 = time.perf_counter()
    df = play(scorer, client, a.episodes, k=a.k, sample=a.sample, seed=a.seed, keep_text=a.keep_text, log_every=200)
    dt = time.perf_counter() - t0
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(a.out, index=False)
    eps = df[df.done]
    meta = dict(run=a.run, scorer=scorer.info(), server=client.info()["config"], k=a.k, sample=a.sample, seed=a.seed,
                git=git_sha(), fork=git_sha("third_party/procgen"), decisions=len(df), seconds=dt,
                decisions_per_s=len(df) / dt, episodes=int(len(eps)),
                mean_score=float(df.groupby("episode").reward.sum().loc[eps.episode].mean()) if len(eps) else None,
                mean_len=float(eps.episode_len.mean()) if len(eps) else None)
    Path(a.out).with_suffix(".json").write_text(json.dumps(meta, indent=1, default=str))
    print(json.dumps({k: v for k, v in meta.items() if k not in ("scorer", "server")}, default=str))


if __name__ == "__main__":
    main()
