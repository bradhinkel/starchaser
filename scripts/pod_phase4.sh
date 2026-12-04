#!/usr/bin/env bash
# One detached Phase 4 pipeline on a pod (setup -> train -> merge + eval), a marker file per stage in runs/<run>/.
# Usage (on the pod, from /workspace/starchaser): bash scripts/pod_phase4.sh CONFIG RUNTAG
# train.trainer: kev (default; kev.train, then train.merge in phase4_eval.sh) or nimble (train.train_nimble merges itself).
set -uo pipefail
CFG=$1; TAG=$2
# USE_HUB_KERNELS=0: transformers>=5.2x auto-loads kernels-community/fla when `kernels` is installed; it needs a newer triton (crash 2026-12-04)
export HF_HOME=/workspace/hf MAMBA_ROOT_PREFIX=/workspace/micromamba PYTHONPATH=/workspace/starchaser NIMBLE_DIR=/workspace/starchaser/third_party/nimble USE_HUB_KERNELS=0
M=runs/$TAG; mkdir -p $M
bash scripts/pod_setup.sh > $M/setup.log 2>&1; echo "rc=$?" > $M/setup.done
export PATH=/workspace/starchaser/envs/.venv-model/bin:/workspace/bin:$PATH
get() { python -c "import yaml;print(yaml.safe_load(open('$CFG'))['train'].get('$1','${2:-}'))"; }
OUT=$(get out); CK=$(get merged); DATA=$(get data runs/run1/bc/train.jsonl); TRAINER=$(get trainer kev)
if [ "$TRAINER" = nimble ]; then
  python -m train.train_nimble --config $CFG > $OUT.log 2>&1; rc=$?
else
  python -m train.train_kev --config $CFG --data $DATA > $OUT.log 2>&1; rc=$?
fi
echo "rc=$rc" > $M/train.done
[ $rc -eq 0 ] || exit $rc
SKIP_MERGE=$([ "$TRAINER" = nimble ] && echo 1 || echo 0) bash scripts/phase4_eval.sh $CFG $OUT $CK $M/bc > $M/phase4_eval.log 2>&1
echo "rc=$?" > $M/eval.done
