"""Why does Kev 0.8B DAgger 3 rel (68% of the oracle) lose points?  Read-only analysis of existing eval data.

    PYTHONPATH=. envs/.venv-model/bin/python -m eval.diagnose_survival > reports/run1/diag-0.8b.json

Inputs (all already on disk):
  runs/dagger3rel/bc_heldout.parquet      model, held-out 10000-10099, greedy k=2
  runs/dagger3rel/bc_trainlv.parquet      model, training levels 0-99
  runs/run1/oracle_k2.parquet             oracle, held-out 10000-10099, k=2 (same levels)
  runs/dagger3rel/label_eval_trainlv.parquet  oracle search values at every state the model visited on 0-99
"""
from __future__ import annotations

import json
import math
import sys

import numpy as np
import pandas as pd

from eval.metrics import episodes
from harness import labels as LB

DT = {2: "bolt (flyer)", 3: "bolt (turret)", 4: "flyer", 5: "meteor", 7: "turret", 8: "fast flyer"}


def lc(v):
    return bool(v) if v is not None and v == v else False


def outcome(df):
    ep = episodes(df).copy()
    ep["kills"] = ep.score - 10 * ep.level_complete
    def kind(r):
        if r.level_complete:
            return "finished"
        if r.steps >= 1000:
            return "timeout"
        return DT.get(int(r.death_type), f"death {int(r.death_type)}")
    ep["outcome"] = [kind(r) for r in ep.itertuples()]
    return ep


def summarize(ep):
    n = len(ep)
    died = ep[~ep.outcome.isin(["finished", "timeout"])]
    return dict(n=n, mean_score=round(ep.score.mean(), 2), mean_kills=round(ep.kills.mean(), 2),
                finish_bonus=round(10 * ep.level_complete.mean(), 2),
                outcomes={k: int(v) for k, v in ep.outcome.value_counts().items()},
                death_step_quartiles=[int(x) for x in np.percentile(died.steps, [25, 50, 75])] if len(died) else None,
                died_before_250=int((died.steps < 250).sum()), died_250_500=int(((died.steps >= 250) & (died.steps < 500)).sum()),
                died_after_500=int((died.steps >= 500).sum()))


def last_moments(df, ep, n_last=4):
    """For each death: what the labels said over the last n decisions."""
    out = []
    for e in ep[~ep.outcome.isin(["finished", "timeout"])].itertuples():
        d = df[df.episode == e.Index].sort_values("step").tail(n_last)
        last = d.iloc[-1]
        safe = [json.loads(x) if isinstance(x, str) else list(x) for x in d.lab_safe_hold]
        acts = d.action.astype(int).tolist()
        out.append(dict(
            outcome=e.outcome, step=int(e.steps),
            threat_seen=bool(d.lab_bolt_threat_8.any()),
            occluded_threat=bool(d.lab_occluded_threat_8.any()),
            meteor_ahead=bool(d.lab_meteor_ahead.any()),
            escape_existed=any(any(bool(x) for x in s if x is not None) for s in safe),
            took_safe=any(s[a] is True for s, a in zip(safe, acts)),
            fired_last=int(last.action) in (9, 10)))
    m = pd.DataFrame(out)
    res = {}
    for k, g in m.groupby("outcome"):
        res[k] = dict(n=len(g), **{c: round(float(g[c].mean()), 2) for c in
                      ("threat_seen", "occluded_threat", "meteor_ahead", "escape_existed", "took_safe", "fired_last")})
    return res


def regret(lab):
    """Oracle search value of the best action minus the model's action, at every model state (levels 0-99)."""
    V = np.array([json.loads(v) for v in lab.oracle_values])
    a = lab.action.astype(int).values
    r = V.max(1) - V[np.arange(len(V)), a]
    lab = lab.assign(regret=r, vrange=V.max(1) - V.min(1))
    decisive = lab[lab.vrange > 1e-6]                  # states where the choice matters at all
    fatal = lab.regret > 25                            # the oracle's death penalty is 50
    def ctx(df):
        thr = df.lab_bolt_threat_8.astype(bool)
        return np.select([thr, df.lab_meteor_ahead.astype(bool), df.lab_enemy_aligned.astype(bool)],
                         ["bolt threat", "meteor ahead", "enemy aligned"], "other")
    lab["ctx"] = ctx(lab)
    by = {}
    for c, g in lab.groupby("ctx"):
        dg = g[g.vrange > 1e-6]
        by[c] = dict(states=len(g), decisive=len(dg),
                     agree_decisive=round(float((dg.action == dg.oracle_action).mean()), 3) if len(dg) else None,
                     mean_regret=round(float(g.regret.mean()), 3), fatal=int((g.regret > 25).sum()),
                     share_of_total_regret=round(float(g.regret.sum() / lab.regret.sum()), 3))
    # what did the model do instead of the oracle on fatal choices?
    f = lab[fatal]
    kind = lambda a: "fire" if a in (9, 10) else ("stay" if a == LB.STAY else "move")
    swap = pd.crosstab(f.action.map(kind), f.oracle_action.map(kind)).to_dict()
    # small regrets: kill-loss (fire vs not fire when aligned)
    al = lab[lab.lab_enemy_aligned.astype(bool) & ~lab.lab_bolt_threat_8.astype(bool) & (lab.vrange > 1e-6)]
    return dict(states=len(lab), decisive_states=len(decisive),
                agree_all=round(float((lab.action == lab.oracle_action).mean()), 3),
                agree_decisive=round(float((decisive.action == decisive.oracle_action).mean()), 3),
                mean_regret=round(float(lab.regret.mean()), 3), fatal_choices=int(fatal.sum()),
                fatal_per_level=round(float(fatal.sum() / lab.level_seed.nunique()), 2),
                by_context=by, fatal_model_vs_oracle={k: {kk: int(vv) for kk, vv in v.items()} for k, v in swap.items()},
                aligned_no_threat=dict(states=len(al), model_fires=round(float(al.action.isin([9, 10]).mean()), 3),
                                       oracle_fires=round(float(al.oracle_action.isin([9, 10]).mean()), 3),
                                       mean_regret=round(float(al.regret.mean()), 3)))


def paired(m, o):
    j = m[["score", "outcome", "steps"]].join(o[["score", "outcome"]], how="inner", lsuffix="_m", rsuffix="_o")
    j["gap"] = j.score_o - j.score_m
    return dict(levels=len(j), mean_gap=round(j.gap.mean(), 2),
                gap_from_levels_model_died_oracle_finished=round(float(j.gap[(j.outcome_m != "finished") & (j.outcome_o == "finished")].sum() / len(j)), 2),
                gap_from_levels_both_finished=round(float(j.gap[(j.outcome_m == "finished") & (j.outcome_o == "finished")].sum() / len(j)), 2),
                model_died_oracle_finished=int(((j.outcome_m != "finished") & (j.outcome_o == "finished")).sum()),
                both_finished=int(((j.outcome_m == "finished") & (j.outcome_o == "finished")).sum()),
                model_kills_when_both_finished=round(float((j.score_m - 10)[(j.outcome_m == "finished") & (j.outcome_o == "finished")].mean()), 2),
                oracle_kills_when_both_finished=round(float((j.score_o - 10)[(j.outcome_m == "finished") & (j.outcome_o == "finished")].mean()), 2))


def main():
    H = pd.read_parquet("runs/dagger3rel/bc_heldout.parquet")
    T = pd.read_parquet("runs/dagger3rel/bc_trainlv.parquet")
    O = pd.read_parquet("runs/run1/oracle_k2.parquet")
    O = O[O.episode.isin(O[O.done].groupby("level_seed").episode.min())]      # first episode per level
    O["episode"] = O.level_seed
    L = pd.read_parquet("runs/dagger3rel/label_eval_trainlv.parquet")
    mh, mt, oh = outcome(H), outcome(T), outcome(O)
    out = dict(model_heldout=summarize(mh), model_trainlv=summarize(mt), oracle_heldout=summarize(oh),
               paired_heldout=paired(mh, oh),
               death_moments_heldout=last_moments(H, mh), death_moments_trainlv=last_moments(T, mt),
               oracle_regret_trainlv=regret(L))
    json.dump(out, sys.stdout, indent=1, default=str)


if __name__ == "__main__":
    main()
