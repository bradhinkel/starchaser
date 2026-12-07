#!/usr/bin/env bash
# Phase 7 redo (round 5): all pre-registered conditions, then the evaluation. Laptop GPU.
cd /home/bradhinkel/Starchaser
export PYTHONPATH=. USE_HUB_KERNELS=0 SC_CONFIG=configs/dagger5-kev0.8b.yaml SC_P5=runs/phase5r5 SC_P6=runs/phase6r5
P=envs/.venv-model/bin/python
$P -m interp.phase7 run --section redo_r5 > runs/phase7r5/run.log 2>&1
rc=$?; echo "rc=$rc" > runs/phase7r5/run.done; [ $rc -eq 0 ] || exit $rc
$P -m interp.phase7 eval --section redo_r5 > runs/phase7r5/eval.log 2>&1
echo "rc=$?" > runs/phase7r5/eval.done
