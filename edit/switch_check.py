"""Gate 1: single-copy weight switching with a random-direction reflection edit (the real edit arrives in Phase 8).

    python -m edit.switch_check --run jaredpalmer/kev-0.8b --states runs/sample_texts.json [--layer 12] [--n 64]

Checks:
  1. edit == hook: the reflect_stream(0..L) weight variant gives the same probabilities as the hook reflection at L
     on the base weights (max |dp|, argmax agreement; bf16, so not bitwise).
  2. restore: switching back to base reproduces the original probabilities exactly (max |dp| == 0 expected).
  3. switch time (both directions), and peak VRAM with the model + one variant.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

from edit.wsp import WeightSwitch, layout_of, live_direction, reflect_stream
from harness.schema import option_order, request
from harness.scorer import make_scorer
from harness.serialize import PREAMBLE
from interp.hooks import ResidualHooks


def probs(scorer, reqs, bs=8):
    out = []
    for i in range(0, len(reqs), bs):
        out += [o["probs"] for o in scorer.score(reqs[i:i + bs], prefix_text=PREAMBLE + "\n")]
    return np.stack(out)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="jaredpalmer/kev-0.8b")
    p.add_argument("--states", required=True, help="JSON list of serialized state texts")
    p.add_argument("--layer", type=int, default=None)
    p.add_argument("--n", type=int, default=64)
    p.add_argument("--dtype", default="bf16")
    p.add_argument("--direction", choices=["random", "mean"], default="mean",
                   help="mean = the mean residual direction at layer L on these states (a reflection that matters)")
    p.add_argument("--out", default=None)
    a = p.parse_args(argv)
    torch.cuda.reset_peak_memory_stats()
    s = make_scorer({"run": a.run, "dtype": a.dtype})
    bb = s.backbone
    lay = layout_of(bb)
    L = a.layer if a.layer is not None else lay.n_layers // 2
    texts = json.load(open(a.states))[: a.n]
    reqs = [request(t, option_order(0, i)) for i, t in enumerate(texts)]

    p0 = probs(s, reqs)
    if a.direction == "random":
        g = torch.Generator().manual_seed(0)
        v = torch.randn(lay.d_model, generator=g)
    else:
        s.invalidate()
        with ResidualHooks(bb).capture([L]) as cap:
            s.score(reqs[:8])                      # full pass, no prefix: every position captured
        v = torch.cat([h.reshape(-1, h.shape[-1]) for h in cap[L]]).mean(0)
        s.invalidate()
    params = dict(bb.named_parameters())
    v, dead_removed, n_dead = live_direction(params, lay, v.to(next(bb.parameters()).device), L)
    t0 = time.perf_counter()
    variant = reflect_stream(params, lay, v, L, c=0.0, out_dtype="model")
    build_s = time.perf_counter() - t0
    sw = WeightSwitch(bb)
    sw.add("random_reflect", variant)
    del variant
    torch.cuda.synchronize(); t0 = time.perf_counter()
    sw.use("random_reflect"); s.invalidate(); torch.cuda.synchronize()
    t_on = time.perf_counter() - t0
    p1 = probs(s, reqs)
    torch.cuda.synchronize(); t0 = time.perf_counter()
    sw.use("base"); s.invalidate(); torch.cuda.synchronize()
    t_off = time.perf_counter() - t0
    p3 = probs(s, reqs)
    hooks = ResidualHooks(bb)
    s.invalidate()
    with hooks.steer(L, v, mode="reflect", c=0.0):
        p2 = probs(s, reqs)
    s.invalidate()
    res = dict(run=a.run, dtype=a.dtype, layer=L, direction=a.direction, n=len(reqs), d_model=lay.d_model, n_layers=lay.n_layers,
               tensors_in_variant=len(sw.variants["random_reflect"]), build_s=build_s, dead_channels=n_dead,
               dead_fraction_removed=dead_removed,
               edit_vs_hook_max_dp=float(np.abs(p1 - p2).max()),
               edit_vs_hook_argmax_agree=float((p1.argmax(1) == p2.argmax(1)).mean()),
               edit_vs_base_max_dp=float(np.abs(p1 - p0).max()),
               restore_max_dp=float(np.abs(p3 - p0).max()),
               switch_on_s=t_on, switch_off_s=t_off,
               peak_vram_gb=torch.cuda.max_memory_allocated() / 1e9)
    print(json.dumps(res, indent=1))
    if a.out:
        open(a.out, "w").write(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
