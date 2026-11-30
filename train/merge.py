"""Merge a trained Kev LoRA run into a full-weight bf16 checkpoint (Kev's own `weights="full"` layout), fingerprint it,
and check parity against the unmerged adapter.   Model env:

    python -m train.merge --run runs/run1/bc-kev0.8b --out checkpoints/run1/kev0.8b-starpilot --dev runs/run1/bc/dev.jsonl

The adapter is folded in fp32 (W + delta in fp32, one rounding to bf16), then saved with save_pretrained + head.pt
(weights="full", weights_dtype="bf16") + tokenizer, so kev.checkpoint loads it with nothing to merge: every later phase
(probes, edits, demo) sees exactly these tensors. The run directory (the adapter) is kept untouched.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch


def fingerprint(out: Path, n_names: int = 6) -> dict:
    from scripts.tensor_fingerprint import fingerprint_file
    shards = sorted(out.glob("model*.safetensors"))
    res = {}
    for sh in shards:
        res[sh.name] = fingerprint_file(sh, n_names=n_names)
    return res


def parity(ref_run: str, merged: Path, dev: str, n: int, device: str) -> dict:
    from harness.scorer import KevScorer, ScorerConfig
    reqs = []
    with open(dev) as f:
        for line in f:
            r = json.loads(line)
            q = r["questions"]["action"]
            reqs.append({"state": r["state"], "questions": {"action": {k: q[k] for k in ("type", "instructions", "criteria")}}})
            if len(reqs) >= n:
                break
    out = {}
    probs = {}
    for name, run, dt in (("adapter", ref_run, "fp32"), ("merged_bf16", str(merged), "bf16")):   # a bf16-trained adapter loads bf16
        s = KevScorer(ScorerConfig(run=run, dtype=dt, device=device))
        res = []
        for i in range(0, len(reqs), 16):
            res += s.score(reqs[i:i + 16])
        probs[name] = np.stack([r["probs"] for r in res])
        del s
        torch.cuda.empty_cache()
    a, b = probs["adapter"], probs["merged_bf16"]
    out = dict(n=len(reqs), max_abs_dp=float(np.abs(a - b).max()), mean_abs_dp=float(np.abs(a - b).mean()),
               argmax_agreement=float((a.argmax(1) == b.argmax(1)).mean()))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dev", default="")
    ap.add_argument("--n_parity", type=int, default=256)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)
    from kev.checkpoint import Checkpoint, LoadOptions, write_meta
    ck = Checkpoint(a.run)
    assert not ck.full, "already a full-weight checkpoint"
    trained_bf16 = ck.meta.weights_dtype == "bf16"
    if trained_bf16:
        # trained on a bf16 frozen backbone: kev.checkpoint would load it bf16 and unmerged. For the fold, load the base in
        # fp32 instead (in memory only) so W + delta is computed in fp32 with one rounding, like the fp32-trained runs.
        ck.meta.weights_dtype = "fp32"
    tok, model = ck.load(a.device, LoadOptions(dtype=None, merge=True))      # fp32 base + fp32 adapter, merged in fp32
    if trained_bf16:
        ck.meta.weights_dtype = "bf16"
    out = Path(a.out)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    model.lm.to(torch.bfloat16).save_pretrained(out, safe_serialization=True)
    import dataclasses
    adapter_sha = ck.weights_sha256()
    meta = dataclasses.replace(ck.meta, weights="full", weights_dtype="bf16", lora=0,
                               extra={**ck.meta.extra, "merged_from": {"run": a.run, "adapter_sha256": adapter_sha,
                                                                       "merge": "fp32 fold, one bf16 rounding"}})
    write_meta(out, meta)
    tok.save_pretrained(out)
    del model
    torch.cuda.empty_cache()
    rep = dict(run=a.run, out=str(out), weights_sha256=Checkpoint(str(out)).weights_sha256(), fingerprint=fingerprint(out))
    if a.dev:
        rep["parity_vs_adapter"] = parity(a.run, out, a.dev, a.n_parity, a.device)
    (out / "merge_report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: v for k, v in rep.items() if k != "fingerprint"}, indent=1))


if __name__ == "__main__":
    main()
