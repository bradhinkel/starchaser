"""Record the pitch's side-by-side pairs: Kev as trained vs Kev with fear turned down, on the same level (model env, GPU).

    PYTHONPATH=. envs/.venv-model/bin/python -m demo.record_pairs [--levels 10000:10100] [--fear -1] [--keep 4]

Plays every candidate level twice (fear 1 and fear --fear), keeps the --keep levels with the clearest contrast and
saves both games of each as demo recordings (runs/demo/recordings/pair-<level>-<tag>.json), plus runs/demo/pairs.json
with the page links (/?pair=<left>,<right>). Contrast: the tuned run dies to a bolt, early, while the trained run
lives clearly longer. Candidates are held out and outside the Phase 7 reserved range (10100-10299).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from demo.pilot import ROOT, Pilot, label

BOLTS = (2, 3)                       # harness.labels.BOLTS: death_type is the type of the entity that hit the ship


def contrast(base: dict, tuned: dict) -> float:
    if tuned["death_type"] not in BOLTS:
        return -1.0
    early = max(0.0, 1.0 - tuned["steps"] / 600)            # bolt deaths in the first ~40 s of play read best
    return (base["steps"] - tuned["steps"]) / 100 + 2 * early + (1.0 if base["level_complete"] else 0.0)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", default="10000:10100")
    ap.add_argument("--fear", type=float, default=-1.0)
    ap.add_argument("--keep", type=int, default=4)
    ap.add_argument("--out", default="runs/demo/recordings")
    a = ap.parse_args(argv)
    lo, hi = map(int, a.levels.split(":"))
    assert hi <= 10100 or lo >= 10300, "Phase 7 reserved range"
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    p = Pilot()
    rows, t0 = [], time.time()
    try:
        for lv in range(lo, hi):
            base, tuned = p.run(lv), p.run(lv, fear=a.fear)
            rows.append(dict(level=lv, base=base, tuned=tuned, contrast=contrast(base, tuned)))
            print(f"{lv}  trained {base['steps']:4d} steps {base['score']:5.1f} pts  |  fear {a.fear:g}: {tuned['steps']:4d} steps "
                  f"death {tuned['death_type']}  contrast {rows[-1]['contrast']:.2f}  ({time.time() - t0:.0f}s)", flush=True)
    finally:
        p.close()
    best = sorted(rows, key=lambda r: -r["contrast"])[: a.keep]
    pairs = []
    for r in best:
        ids = []
        for rec, fear in ((r["base"], 1.0), (r["tuned"], a.fear)):
            tag = "trained" if fear == 1.0 else f"fear{fear:g}"
            rec.update(id=f"pair-{r['level']}-{tag}", label=label(p.cfg, fear, 1.0))
            (out / f"{rec['id']}.json").write_text(json.dumps(rec))
            ids.append(rec["id"])
        pairs.append(dict(level=r["level"], contrast=round(r["contrast"], 2), link=f"/?pair={ids[0]},{ids[1]}",
                          trained=dict(steps=r["base"]["steps"], score=r["base"]["score"], complete=r["base"]["level_complete"]),
                          tuned=dict(steps=r["tuned"]["steps"], score=r["tuned"]["score"], death_type=r["tuned"]["death_type"])))
    summary = dict(fear=a.fear, levels=a.levels, n=len(rows), pairs=pairs,
                   all=[dict(level=r["level"], contrast=round(r["contrast"], 2), trained_steps=r["base"]["steps"],
                             tuned_steps=r["tuned"]["steps"], tuned_death=r["tuned"]["death_type"]) for r in rows])
    (ROOT / "runs/demo/pairs.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(pairs, indent=1))


if __name__ == "__main__":
    main()
