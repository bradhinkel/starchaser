"""Parallel probe sweep: same interp.probe.probe() as `probe-sweep`, over many (label, pos, layer) at once.
usage: python scratch/fable/sweep.py TAG ITEMS OUT label1,label2 pos1,pos2 [kind] [subset]"""
import os, sys, json
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("MKL_NUM_THREADS", "1")
from multiprocessing import Pool
from interp import probe as PB
tag, items, out, labels, poss = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4].split(","), sys.argv[5].split(",")
kind = sys.argv[6] if len(sys.argv) > 6 and sys.argv[6] != "-" else None
subset = sys.argv[7] if len(sys.argv) > 7 else None
_c = None
def job(t):
    global _c
    if _c is None: _c = PB.Cache(tag, items)
    lab, pos, L = t
    r = PB.probe(_c, lab, L, pos, subset, kind, carry=False)
    return dict(tag=tag, items=items, kind=kind, subset=subset, label=lab, pos=pos, layer=L, auroc=round(r["auroc"], 4),
                control=round(r["control_auroc"], 4), sel=round(r["selectivity"], 4), n_test=r["n_test"])
if __name__ == "__main__":
    layers = PB.Cache(tag, items).layers
    jobs = [(a, p, L) for a in labels for p in poss for L in layers]
    with Pool(int(os.environ.get("NPROC", "16"))) as pool: rows = pool.map(job, jobs, chunksize=1)
    with open(out, "a") as f:
        for r in rows: f.write(json.dumps(r) + "\n")
    for lab in labels:
        print(f"\n== {tag} {items} kind={kind} subset={subset} label={lab}: AUROC (selectivity) by layer x pos")
        print("layer " + " ".join(f"{p:>13}" for p in poss))
        for L in layers:
            d = {r["pos"]: r for r in rows if r["label"] == lab and r["layer"] == L}
            print(f"{L:>5} " + " ".join(f"{d[p]['auroc']:.3f} ({d[p]['sel']:+.2f})" for p in poss))
