#!/usr/bin/env bash
# One detached Phase 4 pipeline on a pod (setup -> train -> merge + eval), a marker file per stage in runs/<run>/.
# Usage (on the pod, from /workspace/starchaser): bash scripts/pod_phase4.sh CONFIG RUNTAG
set -uo pipefail
CFG=$1; TAG=$2
export HF_HOME=/workspace/hf MAMBA_ROOT_PREFIX=/workspace/micromamba PYTHONPATH=/workspace/starchaser
M=runs/$TAG; mkdir -p $M
bash scripts/pod_setup.sh > $M/setup.log 2>&1; echo "rc=$?" > $M/setup.done
export PATH=/workspace/starchaser/envs/.venv-model/bin:/workspace/bin:$PATH
OUT=$(python -c "import yaml;print(yaml.safe_load(open('$CFG'))['train']['out'])")
CK=$(python -c "import yaml;print(yaml.safe_load(open('$CFG'))['train']['merged'])")
DATA=$(python -c "import yaml;print(yaml.safe_load(open('$CFG'))['train'].get('data','runs/run1/bc/train.jsonl'))")
python -m train.train_kev --config $CFG --data $DATA > $OUT.log 2>&1; rc=$?; echo "rc=$rc" > $M/train.done
[ $rc -eq 0 ] || exit $rc
bash scripts/phase4_eval.sh $CFG $OUT $CK $M/bc > $M/phase4_eval.log 2>&1; echo "rc=$?" > $M/eval.done
