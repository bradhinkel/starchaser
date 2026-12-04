#!/usr/bin/env bash
# Run a command in the repo on the pod (model env on PATH, HF cache on the volume) and log command + output.
# Usage: POD_HOST=root@<ip> POD_PORT=<port> scripts/pod_run.sh "<shell command>"
#   game-env commands: prefix with "micromamba run -n starchaser-game"
set -uo pipefail
HOST="${POD_HOST:?}"; PORT="${POD_PORT:?}"
KEY="${POD_SSH_KEY:-$HOME/.ssh/claude_runpod}"
LOG="${SESSION_LOG:-$(dirname "$0")/../runs/pod_session.log}"
mkdir -p "$(dirname "$LOG")"
{ echo; echo "### $(date -u +%FT%TZ) \$ $*"; } >> "$LOG"
ssh -i "$KEY" -o BatchMode=yes -o ServerAliveInterval=30 -p "$PORT" "$HOST" \
  "cd /workspace/starchaser && export HF_HOME=/workspace/hf MAMBA_ROOT_PREFIX=/workspace/micromamba PATH=/workspace/starchaser/envs/.venv-model/bin:/workspace/bin:\$HOME/.local/bin:\$PATH PYTHONPATH=/workspace/starchaser USE_HUB_KERNELS=0 && $*" 2>&1 \
  | grep -v -E 'Loading weights|Fetching [0-9]+ files|it/s\]$' | tee -a "$LOG"
exit "${PIPESTATUS[0]}"
