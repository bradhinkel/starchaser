"""Which run the Phase 6-8 tools work on.

Defaults reproduce the first run (DAgger 3 rel, runs/phase5, runs/phase6). The redo on DAgger round 5
(tests/causal_tests.yaml, redo_r5) sets:

    SC_CONFIG=configs/dagger5-kev0.8b.yaml SC_P5=runs/phase5r5 SC_P6=runs/phase6r5

The checkpoints come from the config (train.merged for starpilot, scorer.run for base), so no model name is in code.
"""
from __future__ import annotations

import os
from pathlib import Path

CONFIG = os.environ.get("SC_CONFIG", "configs/dagger3rel-kev0.8b.yaml")
P5 = Path(os.environ.get("SC_P5", "runs/phase5"))
P6 = Path(os.environ.get("SC_P6", "runs/phase6"))


def models() -> dict[str, str]:
    import yaml
    cfg = yaml.safe_load(open(CONFIG))
    return {"starpilot": cfg["train"]["merged"], "base": cfg["scorer"]["run"]}


def describe() -> dict:
    return dict(config=CONFIG, phase5=str(P5), phase6=str(P6), models=models())
