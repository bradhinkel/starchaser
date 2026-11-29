#!/usr/bin/env bash
# Phase 4 after training (run ON the pod from /workspace/starchaser, model env on PATH):
#   merge the adapter into a bf16 full-weight checkpoint (+ fingerprint, parity), then play the merged model on
#   held-out levels 10000-10099 and training levels 0-99 (generalisation gap), one episode per level, k from the config.
set -euxo pipefail
CFG=configs/run1-kev0.8b.yaml
RUN=runs/run1/bc-kev0.8b
CK=checkpoints/run1/kev0.8b-starpilot
python -m train.merge --run $RUN --out $CK --dev runs/run1/bc/dev.jsonl --n_parity 256
python -m harness.run_games --config $CFG --run $CK --levels 10000:10100 --port 5601 --out runs/run1/bc_heldout.parquet > runs/run1/bc_heldout.log 2>&1 &
P1=$!
python -m harness.run_games --config $CFG --run $CK --split train --levels 0:100 --port 5602 --out runs/run1/bc_trainlv.parquet > runs/run1/bc_trainlv.log 2>&1 &
P2=$!
wait $P1; wait $P2
echo PHASE4_EVAL_DONE
