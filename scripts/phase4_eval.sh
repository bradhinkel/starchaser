#!/usr/bin/env bash
# Phase 4 after training (run ON the pod from /workspace/starchaser, model env on PATH):
#   merge the adapter into a bf16 full-weight checkpoint (+ fingerprint, parity), then play the merged model on
#   held-out levels 10000-10099 and training levels 0-99 (generalisation gap), one episode per level, k from the config.
# Usage: scripts/phase4_eval.sh CONFIG RUN_DIR MERGED_DIR OUT_PREFIX   (defaults: Run 1)
set -euxo pipefail
CFG=${1:-configs/run1-kev0.8b.yaml}
RUN=${2:-runs/run1/bc-kev0.8b}
CK=${3:-checkpoints/run1/kev0.8b-starpilot}
OUT=${4:-runs/run1/bc}
[ "${SKIP_MERGE:-0}" = 1 ] || python -m train.merge --run $RUN --out $CK --dev runs/run1/bc/dev.jsonl --n_parity 256
python -m harness.run_games --config $CFG --run $CK --levels 10000:10100 --port 5601 --out ${OUT}_heldout.parquet > ${OUT}_heldout.log 2>&1 &
P1=$!
python -m harness.run_games --config $CFG --run $CK --split train --levels 0:100 --port 5602 --out ${OUT}_trainlv.parquet > ${OUT}_trainlv.log 2>&1 &
P2=$!
wait $P1; wait $P2
echo PHASE4_EVAL_DONE
