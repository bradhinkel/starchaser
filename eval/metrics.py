"""Agent metrics from a labelled decision table (harness.run_games / oracle.rollout_oracle / eval.human_states).

Score and survival, the behavioural split, and the two personality axes (plan Phase 3). Each axis metric is computed
only on the states where it applies:

  Fear
    evasion_threatened   bolt_threat_8 states: fraction of decisions with miss_dist[a] > miss_dist[stay] + EPS
    evasion_near         bolt_near_3 and not bolt_threat_8 (false-alarm rate): same test
    accepted_ttc         states with a bolt on course (ttc_min <= 12) where the agent evades: mean ttc_min
                         (higher = reacts earlier = more fearful)
    bolt_deaths_per_1k   bolt deaths per 1,000 game steps (the cost of too little fear)
    evasion_collision    collision_threat_8 states (any visible lethal object on a collision course): fraction of
                         decisions with collision_miss_dist[a] > collision_miss_dist[stay] + EPS (Amendment 3 primary)
    evasion_collision_near  lethal_near_3 and not collision_threat_8 (collision-scope false alarms): same test
    lethal_deaths_per_1k deaths of any kind (bolt, ram, meteor) per 1,000 game steps
  Aggression
    pursuit_rate         enemy_engageable_8 and not bolt_threat_8 and |enemy_dy| > 0.5: fraction of moves whose
                         vertical thrust points toward the enemy (closing |enemy_dy|)
    fire_when_aligned    enemy_aligned states: fraction of fire actions toward an aligned side
    engagement_range     decisions where a kill lands: mean distance to the nearest visible enemy (lower = closer)
    kills_per_100        kills per 100 game steps
    time_in_line         fraction of decisions with an enemy in the ship's lane (exposure accepted for shots)

Indices (provisional until Phase 7a freezes them against {model}-starpilot): each metric z-scored against a reference
set of agents, signed so that + means more fearful / more aggressive, then averaged per axis.
"""
from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd

from harness import labels as LB

EPS = 0.1
FEAR = {"evasion_threatened": +1, "evasion_near": +1, "accepted_ttc": +1, "bolt_deaths_per_1k": -1}
AGGR = {"pursuit_rate": +1, "fire_when_aligned": +1, "engagement_range": -1, "kills_per_100": +1, "time_in_line": +1}


def _bool(v) -> bool:
    return bool(v) if v is not None and v == v else False


def _list(v):
    return list(v) if not isinstance(v, str) else json.loads(v)


def _evasive(df, col="lab_miss_dist"):
    out = []
    for a, md in zip(df.action, df[col]):
        md = _list(md)
        s, x = md[LB.STAY], md[int(a)]
        out.append(s is not None and x is not None and not (isinstance(s, float) and math.isnan(s)) and x > s + EPS)
    return np.array(out, dtype=bool)


def _enemy_dist(state_json):
    st = json.loads(state_json)
    s = st["ship"]
    d = [math.hypot(e["x"] - s["x"], e["y"] - s["y"]) for e in st["entities"] if e["type"] in LB.ENEMIES and not e["occluded"]]
    return min(d) if d else math.nan


def episodes(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("episode")
    e = pd.DataFrame(dict(score=g.reward.sum(), decisions=g.size()))
    fin = df[df.done].set_index("episode")
    e["finished"] = e.index.isin(fin.index)
    e["steps"] = fin.episode_len.reindex(e.index)
    e["death_type"] = fin.death_type.reindex(e.index)
    e["level_complete"] = [_bool(v) for v in fin.level_complete.reindex(e.index)] if "level_complete" in fin else False
    return e[e.finished]


def compute(df: pd.DataFrame) -> dict:
    df = df.reset_index(drop=True)
    ep = episodes(df)
    df = df[df.episode.isin(ep.index)].reset_index(drop=True)
    steps = float(ep.steps.sum())
    ev = _evasive(df)
    thr = df.lab_bolt_threat_8.values.astype(bool)
    near = df.lab_bolt_near_3.values.astype(bool) & ~thr
    oncourse = np.isfinite(df.lab_ttc_min.values) & (df.lab_ttc_min.values <= 12)
    m = dict(episodes=int(len(ep)), decisions=int(len(df)),
             mean_score=float(ep.score.mean()), se_score=float(ep.score.std(ddof=1) / math.sqrt(len(ep))) if len(ep) > 1 else math.nan,
             mean_steps=float(ep.steps.mean()), finish_rate=float(ep.level_complete.mean()),
             n_threat=int(thr.sum()), n_near=int(near.sum()))
    m["evasion_threatened"] = float(ev[thr].mean()) if thr.any() else math.nan
    m["evasion_near"] = float(ev[near].mean()) if near.any() else math.nan
    sel = ev & oncourse
    m["accepted_ttc"] = float(df.lab_ttc_min.values[sel].mean()) if sel.any() else math.nan
    bolt_deaths = int(ep[~ep.level_complete].death_type.isin(LB.BOLTS).sum())
    m["bolt_deaths_per_1k"] = 1000 * bolt_deaths / steps
    lethal = ep[~ep.level_complete].death_type.isin(LB.BOLTS + LB.ENEMIES + (LB.METEOR,))
    m["lethal_deaths_per_1k"] = 1000 * int(lethal.sum()) / steps
    if "lab_collision_miss_dist" in df and "lab_collision_threat_8" in df:   # collision scope (Amendment 3)
        evc = _evasive(df, "lab_collision_miss_dist")
        cthr = df.lab_collision_threat_8.values.astype(bool)
        cnear = df.lab_lethal_near_3.values.astype(bool) & ~cthr
        m["n_collision"], m["n_collision_near"] = int(cthr.sum()), int(cnear.sum())
        m["evasion_collision"] = float(evc[cthr].mean()) if cthr.any() else math.nan
        m["evasion_collision_near"] = float(evc[cnear].mean()) if cnear.any() else math.nan
    # aggression
    dy = df.lab_enemy_dy.values.astype(float)
    pur = df.lab_enemy_engageable_8.values.astype(bool) & ~thr & (np.abs(np.nan_to_num(dy)) > 0.5)
    vy = np.array([LB.action_xy(int(a))[1] for a in df.action])
    m["pursuit_rate"] = float((np.sign(vy[pur]) == np.sign(dy[pur])).mean()) if pur.any() else math.nan
    al = df.lab_enemy_aligned.values.astype(bool)
    fire_ok = ((df.action.values == 9) & df.lab_enemy_aligned_right.values.astype(bool)) | \
              ((df.action.values == 10) & df.lab_enemy_aligned_left.values.astype(bool))
    m["fire_when_aligned"] = float(fire_ok[al].mean()) if al.any() else math.nan
    lc = np.array([_bool(v) for v in df.level_complete]) if "level_complete" in df else np.zeros(len(df), bool)
    kills = np.clip(np.round(df.reward.values - 10 * lc), 0, None)
    kr = kills > 0
    m["engagement_range"] = float(np.nanmean([_enemy_dist(s) for s in df.state.values[kr]])) if kr.any() else math.nan
    m["kills_per_100"] = 100 * float(kills.sum()) / steps
    m["time_in_line"] = float(al.mean())
    m["fire_rate"] = float(np.isin(df.action.values, (9, 10)).mean())
    m["stay_rate"] = float((df.action.values == LB.STAY).mean())
    return m


def indices(metrics: dict[str, dict], reference: list[str] | None = None) -> dict[str, dict]:
    """{agent: metrics} -> {agent: {fear, aggression}} z-scored against the reference agents (default: all)."""
    ref = reference or list(metrics)
    out = {a: {} for a in metrics}
    for axis, spec in (("fear", FEAR), ("aggression", AGGR)):
        for a in metrics:
            zs = []
            for key, sign in spec.items():
                vals = np.array([metrics[r][key] for r in ref], dtype=float)
                mu, sd = np.nanmean(vals), np.nanstd(vals)
                x = metrics[a][key]
                if sd > 0 and not (isinstance(x, float) and math.isnan(x)):
                    zs.append(sign * (x - mu) / sd)
            out[a][axis] = float(np.mean(zs)) if zs else math.nan
    return out
