#!/usr/bin/env bash
# Phase 6 command runner for Fable (laptop, model env). Logs each command and its output to the session log:
#   scripts/fable_run.sh "python -m interp.analysis_cli probe --label bolt_threat_8 --layer 10 --pos focus"
cd "$(dirname "$0")/.."
LOG=${FABLE_LOG:-reports/run1/phase-6-fable-session.log}
export PYTHONPATH=$PWD PATH="$PWD/envs/.venv-model/bin:$PATH"
{ echo; echo "### $(date -u +%FT%TZ) \$ $*"; } >> "$LOG"
bash -c "$*" 2>&1 | grep --line-buffered -vE "FutureWarning|deprecated|causal_conv1d|Loading weights|outputs = func|HF_TOKEN|warnings.warn" | tee -a "$LOG"
exit ${PIPESTATUS[0]}
