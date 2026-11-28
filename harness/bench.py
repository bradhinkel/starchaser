"""Gate 1 throughput benchmark: decisions/s for the scorer under several configurations.

    python -m harness.bench --run jaredpalmer/kev-9b --states runs/sample_texts.json --n 256 --out runs/run2/bench.json

Configurations: full pass vs preamble-prefix cache, at batch sizes 1/8/16/32; fused Triton kernels on the full pass
only (they do not support continuing from a cache: Kev's own prefix path is off by up to 0.37 with them, Phase 1
report). Also records prompt tokens, prefix agreement with the full pass, and peak VRAM.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

from harness.schema import option_order, request
from harness.scorer import make_scorer
from harness.serialize import PREAMBLE


def timed(s, reqs, bs, prefix):
    s.score(reqs[: min(bs, len(reqs))], prefix_text=prefix)   # warm-up
    torch.cuda.synchronize(); t0 = time.perf_counter()
    for i in range(0, len(reqs), bs):
        s.score(reqs[i:i + bs], prefix_text=prefix)
    torch.cuda.synchronize()
    return len(reqs) / (time.perf_counter() - t0)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="jaredpalmer/kev-0.8b")
    p.add_argument("--states", required=True)
    p.add_argument("--n", type=int, default=256)
    p.add_argument("--batches", default="1,8,16,32")
    p.add_argument("--fused", action="store_true", help="also time the fused full pass")
    p.add_argument("--out", default=None)
    a = p.parse_args(argv)
    texts = json.load(open(a.states))[: a.n]
    reqs = [request(t, option_order(0, i)) for i, t in enumerate(texts)]
    pt = PREAMBLE + "\n"
    res = dict(run=a.run, n=len(reqs), gpu=torch.cuda.get_device_name(0), configs=[])
    torch.cuda.reset_peak_memory_stats()
    s = make_scorer({"run": a.run, "dtype": "bf16", "fused": False})
    res["load_s"] = s.load_s
    full = s.score(reqs[:64]); pref = s.score(reqs[:64], prefix_text=pt)
    res["prompt_tokens_median"] = float(np.median([o["n_tokens"] for o in s.score(reqs, prefix_text=pt)]))
    res["prefix_tokens"] = pref[0]["prefix_tokens"]
    res["prefix_vs_full_max_dp"] = float(max(np.abs(x["probs"] - y["probs"]).max() for x, y in zip(full, pref)))
    res["prefix_vs_full_argmax_agree"] = float(np.mean([x["probs"].argmax() == y["probs"].argmax() for x, y in zip(full, pref)]))
    for bs in map(int, a.batches.split(",")):
        for prefix in (None, pt):
            r = timed(s, reqs, bs, prefix)
            res["configs"].append(dict(fused=False, prefix=prefix is not None, batch=bs, decisions_per_s=r))
            print(res["configs"][-1], flush=True)
    res["peak_vram_gb"] = torch.cuda.max_memory_allocated() / 1e9
    if a.fused:
        del s; torch.cuda.empty_cache()
        s = make_scorer({"run": a.run, "dtype": "bf16", "fused": True})
        for bs in map(int, a.batches.split(",")):
            r = timed(s, reqs, bs, None)
            res["configs"].append(dict(fused=True, prefix=False, batch=bs, decisions_per_s=r))
            print(res["configs"][-1], flush=True)
    best = max(res["configs"], key=lambda c: c["decisions_per_s"])
    res["best"] = best
    print(json.dumps({k: v for k, v in res.items() if k != "configs"}, indent=1))
    if a.out:
        open(a.out, "w").write(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
