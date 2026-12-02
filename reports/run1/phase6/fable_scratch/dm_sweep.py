"""Diff-means sweep on pairs: for each layer x pos, direction from train-split pairs of SRC kind, twin AUROC on
test-split pairs of every kind (same interp.probe functions as `diff-means` / `pair-auroc`).
usage: python scratch/fable/dm_sweep.py TAG pos1,pos2,..."""
import sys, json
import numpy as np
from interp import probe as PB
tag, poss = sys.argv[1], sys.argv[2].split(",")
c = PB.Cache(tag, "pairs")
kinds = ["trajectory", "lateral", "distance", "aggression"]
rows = []
for pos in poss:
    print(f"\n== {tag} pos={pos}: test twin AUROC of diff-means dir (src kind -> scored kind); T=trajectory L=lateral D=distance A=aggression")
    print("layer  norm_T   T>T   T>L   T>D   T>A |  L>L   L>T |  D>D   D>T |  A>A   A>T | cos(T,L) cos(T,D) cos(T,A)")
    for L in c.layers:
        d = {k: PB.diff_means(c, k, L, pos) for k in kinds}
        def sc(src, k): return PB.pair_auroc(c, d[src]["direction"], L, pos, k)["twin_auroc"]
        r = dict(tag=tag, pos=pos, layer=L, norm_T=d["trajectory"]["norm"], norm_A=d["aggression"]["norm"],
                 TT=sc("trajectory", "trajectory"), TL=sc("trajectory", "lateral"), TD=sc("trajectory", "distance"), TA=sc("trajectory", "aggression"),
                 LL=sc("lateral", "lateral"), LT=sc("lateral", "trajectory"), DD=sc("distance", "distance"), DT=sc("distance", "trajectory"),
                 AA=sc("aggression", "aggression"), AT=sc("aggression", "trajectory"),
                 cosTL=float(d["trajectory"]["direction"] @ d["lateral"]["direction"]), cosTD=float(d["trajectory"]["direction"] @ d["distance"]["direction"]),
                 cosTA=float(d["trajectory"]["direction"] @ d["aggression"]["direction"]))
        rows.append(r)
        print(f"{L:>5} {r['norm_T']:6.3f} {r['TT']:.3f} {r['TL']:.3f} {r['TD']:.3f} {r['TA']:.3f} | {r['LL']:.3f} {r['LT']:.3f} | {r['DD']:.3f} {r['DT']:.3f} | {r['AA']:.3f} {r['AT']:.3f} | {r['cosTL']:+.3f} {r['cosTD']:+.3f} {r['cosTA']:+.3f}", flush=True)
with open(f"runs/phase6/fable_dm_sweep_{tag}.jsonl", "a") as f:
    for r in rows: f.write(json.dumps(r) + "\n")
