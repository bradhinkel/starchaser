#!/usr/bin/env bash
# Push the working tree (minus .git, venvs, third_party, data, runs) to a RunPod pod over direct SSH (public IP).
# Usage: POD_HOST=root@<ip> POD_PORT=<port> scripts/pod_sync.sh [dest]
set -euo pipefail
HOST="${POD_HOST:?set POD_HOST=root@ip}"; PORT="${POD_PORT:?set POD_PORT}"; DEST="${1:-/workspace/starchaser}"
KEY="${POD_SSH_KEY:-$HOME/.ssh/claude_runpod}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
(cd "$ROOT" && tar --exclude=.git --exclude=envs/.venv-model --exclude=third_party --exclude='__pycache__' \
  --exclude=runs --exclude=checkpoints --exclude=.pytest_cache -czf - . ) \
  | ssh -i "$KEY" -o StrictHostKeyChecking=accept-new -o BatchMode=yes -p "$PORT" "$HOST" \
    "mkdir -p $DEST && tar --no-same-owner -xzf - -C $DEST && echo SYNC_OK \$(find $DEST -name '*.py' -not -path '*/third_party/*' | wc -l) py files"
# small inputs the pod needs from runs/ (sample states for the benchmark)
if [ -f "$ROOT/runs/sample_texts.json" ]; then
  ssh -i "$KEY" -o BatchMode=yes -p "$PORT" "$HOST" "mkdir -p $DEST/runs" && \
  scp -q -i "$KEY" -P "$PORT" "$ROOT/runs/sample_texts.json" "$HOST:$DEST/runs/"
fi
