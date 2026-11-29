"""Gate 3: metrics for every agent, the action-repeat check, provisional indices, and the fear x aggression plot.

    python -m eval.gate3 --agent oracle=runs/run1/oracle_k1.parquet --agent human=runs/run1/human_p1.parquet ... \
        --krun 1=runs/run1/oracle_k1.parquet --krun 2=... --out reports/run1/gate3
"""
from __future__ import annotations

import argparse
import json
import math

import pandas as pd

from eval.metrics import AGGR, FEAR, compute, indices


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--agent", action="append", required=True, help="name=path.parquet")
    p.add_argument("--krun", action="append", default=[], help="k=path.parquet (oracle at each action repeat)")
    p.add_argument("--out", required=True, help="output prefix (writes .json and .png)")
    a = p.parse_args(argv)
    M = {}
    for spec in a.agent:
        name, path = spec.split("=", 1)
        M[name] = compute(pd.read_parquet(path))
        print(name, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in M[name].items()}, flush=True)
    K = {}
    for spec in a.krun:
        k, path = spec.split("=", 1)
        K[int(k)] = compute(pd.read_parquet(path))
    idx = indices(M)
    res = dict(metrics=M, indices=idx, krun={k: dict(mean_score=v["mean_score"], se=v["se_score"], finish_rate=v["finish_rate"],
                                                     evasion_threatened=v["evasion_threatened"], evasion_near=v["evasion_near"])
                                             for k, v in K.items()},
               index_spec=dict(fear=FEAR, aggression=AGGR, reference="all agents in this table (provisional)"))
    if 1 in K:
        res["krun_vs_k1"] = {k: v["mean_score"] / K[1]["mean_score"] for k, v in K.items()}
    json.dump(res, open(a.out + ".json", "w"), indent=1, default=float)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.4, 5.2), dpi=150)
    for name, v in idx.items():
        if math.isnan(v["fear"]) or math.isnan(v["aggression"]):
            continue
        ax.scatter(v["aggression"], v["fear"], s=70, zorder=3)
        ax.annotate(f"{name}\n{M[name]['mean_score']:.2f} pts", (v["aggression"], v["fear"]), textcoords="offset points",
                    xytext=(8, 4), fontsize=9)
    ax.margins(0.18)
    ax.axhline(0, color="0.8", lw=0.8, zorder=1)
    ax.axvline(0, color="0.8", lw=0.8, zorder=1)
    ax.set_xlabel("aggression index (z, + = more aggressive)")
    ax.set_ylabel("fear index (z, + = more fearful)")
    ax.set_title("Starpilot agents on the fear × aggression plane (provisional z-scores)", fontsize=10)
    ax.text(0.01, 0.01, "Human plays in real time (15 steps/s); the model and the oracle play turn by turn.",
            transform=ax.transAxes, fontsize=7, color="0.4")
    fig.tight_layout()
    fig.savefig(a.out + ".png")
    print(json.dumps(dict(indices=idx, krun_vs_k1=res.get("krun_vs_k1")), indent=1, default=float))


if __name__ == "__main__":
    main()
