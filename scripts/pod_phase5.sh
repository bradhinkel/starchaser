#!/usr/bin/env bash
# Phase 5 activation cache on a pod (setup -> all-layer sweep + layer choice -> full caches for both models), a marker
# file per stage in runs/phase5/. Inputs (synced from the laptop): runs/phase5/{sweep_items,steps,pairs}.parquet and
# the merged checkpoint. Usage (on the pod, from /workspace/starchaser): bash scripts/pod_phase5.sh CONFIG [DIR]
# DIR defaults to runs/phase5; the round 5 redo uses runs/phase5r5. SKIP_SETUP=1 skips pod_setup.sh (pod already set up).
set -uo pipefail
CFG=$1; DIR=${2:-runs/phase5}
# USE_HUB_KERNELS=0: transformers>=5.2x auto-loads kernels-community/fla when `kernels` is installed; it needs a newer triton (crash 2026-12-04)
export HF_HOME=/workspace/hf MAMBA_ROOT_PREFIX=/workspace/micromamba PYTHONPATH=/workspace/starchaser USE_HUB_KERNELS=0
M=$DIR; C=$M/cache; mkdir -p $C
if [ "${SKIP_SETUP:-0}" = 1 ]; then echo "rc=0 skipped" > $M/setup.done; else
  bash scripts/pod_setup.sh > $M/setup.log 2>&1; echo "rc=$?" > $M/setup.done; fi
export PATH=/workspace/starchaser/envs/.venv-model/bin:/workspace/bin:$PATH
q() { python -c "import yaml;c=yaml.safe_load(open('$CFG'));print($1)"; }
CK=$(q "c['train']['merged']"); BASE=$(q "c['scorer']['run']"); CO=$(q "c['serializer']['coords']")
(python -m interp.cache run --run $CK --tag starpilot --items $M/sweep_items.parquet --name sweep --layers all --coords $CO --out $C \
  && python -m interp.layer_sweep --cache $C/starpilot --name sweep --out $M/layers.json) > $M/sweep.log 2>&1
rc=$?; echo "rc=$rc" > $M/sweep.done; [ $rc -eq 0 ] || exit $rc
KEEP=$(python -c "import json;print(','.join(map(str,json.load(open('$M/layers.json'))['keep'])))")
rc=0
for TR in "starpilot:$CK" "base:$BASE"; do
  for N in steps pairs; do
    python -m interp.cache run --run ${TR#*:} --tag ${TR%%:*} --items $M/$N.parquet --name $N --layers $KEEP --coords $CO \
      --out $C >> $M/cache.log 2>&1 || rc=$?
  done
done
echo "rc=$rc" > $M/cache.done
