"""Run kev.train from the config's `train:` section (model env). Prints and saves the exact command.

    python -m train.train_kev --config configs/run1-kev0.8b.yaml --data runs/run1/bc/train.jsonl [--dry]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import yaml


def command(t: dict, data: str) -> list[str]:
    return [sys.executable, "-m", "kev.train", "--data", data, "--base", t["base"], "--base_revision", t["base_revision"],
            "--init_from", t["init_from"], "--epochs", str(t["epochs"]), "--lr", str(t["lr"]), "--batch", str(t["batch"]),
            "--accum", str(t["accum"]), "--lora", str(t["lora"]), "--max_state", str(t["max_state"]), "--dtype", t["dtype"],
            "--seed", str(t["seed"]), "--device", "cuda", "--out", t["out"],
            "--weights_dtype", t.get("weights_dtype", "fp32"), "--checkpointing", str(t.get("checkpointing", 0))]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args(argv)
    t = yaml.safe_load(open(a.config))["train"]
    cmd = command(t, a.data)
    print(" ".join(cmd), flush=True)
    if a.dry:
        return
    Path(t["out"]).parent.mkdir(parents=True, exist_ok=True)   # not out itself: kev.train refuses an existing run dir
    t0 = time.time()
    rc = subprocess.call(cmd)
    Path(t["out"] + ".starchaser.json").write_text(json.dumps(dict(cmd=cmd[1:], config=a.config, rc=rc,
                                                                      wall_s=time.time() - t0), indent=1))
    sys.exit(rc)


if __name__ == "__main__":
    main()
