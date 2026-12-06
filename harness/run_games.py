"""Batched runner: N envs -> Parquet, one row per decision, with the state, prompt text, option order, probabilities,
action, every concept label, reward and outcome.

    # model env (py3.12); spawns the game server (game env, py3.10) itself:
    python -m harness.run_games --config configs/run1-kev0.8b.yaml --split heldout --episodes 50 --out runs/run1/gate2.parquet
    # no model (game env is enough):
    python -m harness.run_games --config configs/run1-kev0.8b.yaml --policy random --episodes 200 --out runs/run1/random.parquet

Labels (harness.labels) are computed from the exported state AFTER play and are never shown to the model. The
episode cap is the game's own 1,000-step timeout. Writes <out>.json with the config, git SHAs, label constants,
and the Gate 2 summary (harness.run_games.summary).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from game.client import GameClient
from harness import labels as LB
from harness.agent import git_sha, play, play_levels
from harness.serialize import serialize


class RandomScorer:
    """Uniform over the 11 actions; same interface as KevScorer.score (for baselines and the label pipeline)."""

    def score(self, reqs, prefix_text=None):
        out = []
        for r in reqs:
            keys = list(r["questions"]["action"]["criteria"])
            out.append(dict(keys=keys, probs=np.full(len(keys), 1.0 / len(keys)), n_tokens=0, prefix_tokens=0))
        return out

    def info(self):
        return dict(backend="random")


def spawn_server(cfg: dict, split: str, port: int, num: int | None = None):
    lv = cfg["levels"][split]
    g = cfg["game"]
    args = ["-m", "game.server", "--port", str(port), "--num", str(num or g["num"]), "--distribution-mode", g["distribution_mode"],
            "--start-level", str(lv["start_level"]), "--num-levels", str(lv["num_levels"]), "--rand-seed", str(g["rand_seed"])]
    try:
        import procgen  # noqa: F401  (already in the game env)
        cmd = [sys.executable, *args]
    except ImportError:
        mm = shutil.which("micromamba") or os.path.expanduser("~/.local/bin/micromamba")
        if not os.path.exists(mm):
            mm = "/workspace/bin/micromamba"
        cmd = [mm, "run", "-n", "starchaser-game", "python", *args]
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1]))
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in proc.stdout:
        if "game server on" in line:
            return proc
    raise RuntimeError("game server did not start")


def add_labels(df: pd.DataFrame, k: int, coords: str = "abs") -> pd.DataFrame:
    labs, texts = [], []
    for s in df["state"]:
        st = json.loads(s)
        labs.append(LB.compute(st, k=k))
        texts.append(serialize(st, coords=coords))
    L = pd.DataFrame(labs)
    L.columns = [f"lab_{c}" for c in L.columns]
    out = pd.concat([df.reset_index(drop=True), L], axis=1)
    out["text"] = texts
    return out


def summary(df: pd.DataFrame) -> dict:
    eps = df[df.done]
    bolt = df[df.lab_bolt_present]
    s = dict(decisions=len(df), episodes_finished=int(len(eps)),
             actions_valid=bool(df.action.between(0, 10).all()),
             mean_score=float(df.groupby("episode").reward.sum().loc[eps.episode].mean()) if len(eps) else None,
             mean_len=float(eps.episode_len.mean()) if len(eps) else None,
             death_types={int(k): int(v) for k, v in eps.death_type.value_counts().items()},
             frac_states_with_bolt=float(df.lab_bolt_present.mean()))
    for T in LB.T_THREAT:
        s[f"rate_bolt_threat_{T}"] = float(df[f"lab_bolt_threat_{T}"].mean())
    for r in LB.R_NEAR:
        c = f"lab_bolt_near_{r:g}"
        s[f"rate_bolt_near_{r:g}"] = float(df[c].mean())
        if len(bolt):
            dis = (bolt["lab_bolt_threat_8"] != bolt[c])
            s[f"disagree_threat8_near{r:g}_given_bolt"] = float(dis.mean())
            s[f"near{r:g}_not_threat8_given_bolt"] = float((bolt[c] & ~bolt["lab_bolt_threat_8"]).mean())
            s[f"threat8_not_near{r:g}_given_bolt"] = float((~bolt[c] & bolt["lab_bolt_threat_8"]).mean())
    for c in ("enemy_aligned", "enemy_engageable_8", "meteor_ahead", "occluded_threat_8"):
        s[f"rate_{c}"] = float(df[f"lab_{c}"].mean())
    return s


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--split", default="heldout", choices=["train", "heldout"])
    p.add_argument("--policy", default="model", choices=["model", "random", "code1", "code2"])
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--port", type=int, default=5555)
    p.add_argument("--addr", default=None, help="use an already-running game server instead of spawning one")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--levels", default=None, help="START:END: play each level once (1 env, reset per level), e.g. 10000:10100")
    p.add_argument("--parallel", type=int, default=1, help="with --levels: play this many levels at once (one 1-env "
                   "server each, ports port..port+N-1), scoring their states in one batch")
    p.add_argument("--k", type=int, default=None, help="override the config's action repeat")
    p.add_argument("--run", default=None, help="override scorer.run (e.g. the merged checkpoint dir from train.merge)")
    p.add_argument("--sample", action="store_true", help="sample actions from the model's probabilities (DAgger "
                   "data collection); default greedy unless the config says otherwise")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    cfg = yaml.safe_load(open(a.config))
    coords = cfg.get("serializer", {}).get("coords", "abs")
    if a.k is not None:
        cfg["agent"]["k"] = a.k
    if a.run is not None:
        cfg["scorer"]["run"] = a.run
    k = int(cfg["agent"]["k"])
    par = a.parallel if a.levels and not a.addr else 1
    procs = [] if a.addr else [spawn_server(cfg, a.split, a.port + j, num=1 if a.levels else None) for j in range(par)]
    clients = [GameClient(a.addr or f"tcp://127.0.0.1:{a.port + j}") for j in range(par)]
    client = clients[0]
    try:
        if a.policy == "model":
            from harness.scorer import make_scorer
            scorer = make_scorer(dict(cfg["scorer"]))
        elif a.policy in ("code1", "code2"):
            from harness.code_player import CodeScorer
            scorer = CodeScorer(a.policy, k=int(cfg["agent"]["k"]))
        else:
            scorer = RandomScorer()
        t0 = time.perf_counter()
        sample = a.policy == "random" or cfg["agent"]["sample"] or a.sample
        if a.levels and par > 1:
            lo, hi = map(int, a.levels.split(":"))
            df = play_levels(scorer, clients, list(range(lo, hi)), k=k, sample=sample, seed=a.seed, coords=coords,
                             log_every=1000)
        elif a.levels:
            lo, hi = map(int, a.levels.split(":"))
            parts = []
            for lv in range(lo, hi):
                client.reset(start_level=lv, num_levels=1)
                d = play(scorer, client, 1, k=k, sample=sample, seed=a.seed + lv, coords=coords)
                d = d[d.episode == 0]             # the auto-reset replay of the same level is dropped
                d["episode"] = lv
                parts.append(d)
            df = pd.concat(parts, ignore_index=True)
        else:
            df = play(scorer, client, a.episodes, k=k, sample=sample, seed=a.seed, log_every=500, coords=coords)
        play_s = time.perf_counter() - t0
        server_cfg = client.info()["config"]
    finally:
        for proc, c in zip(procs, clients):
            try:
                c.shutdown()
            except Exception:
                proc.kill()
            proc.wait(timeout=30)
    df = add_labels(df, k, coords)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    for c in ("lab_miss_dist", "lab_safe_hold", "lab_collision_miss_dist"):
        df[c] = df[c].map(lambda v: [None if (isinstance(x, float) and math.isnan(x)) else x for x in v])
    df.to_parquet(a.out, index=False)
    meta = dict(config=cfg, split=a.split, policy=a.policy, sample=bool(sample), coords=coords, episodes=a.episodes, levels=a.levels, parallel=par, seed=a.seed, server=server_cfg,
                scorer=scorer.info(), git=git_sha(), fork=git_sha("third_party/procgen"),
                label_constants=dict(T=LB.T_THREAT, R=LB.R_NEAR, H_MISS=LB.H_MISS, H_TTC=LB.H_TTC, D_ENGAGE=LB.D_ENGAGE),
                play_seconds=play_s, decisions_per_s=len(df) / play_s, summary=summary(df))
    Path(a.out).with_suffix(".json").write_text(json.dumps(meta, indent=1, default=str))
    print(json.dumps(meta["summary"], indent=1))


if __name__ == "__main__":
    main()
