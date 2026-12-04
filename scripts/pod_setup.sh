#!/usr/bin/env bash
# Fresh RunPod pod setup. Run ON the pod after scripts/pod_sync.sh, from /workspace/starchaser:
#   bash scripts/pod_setup.sh
# 1. Procgen fork (branch starchaser, pinned SHA) + game env (micromamba, envs/environment.game.yml) -> builds the C++ game.
# 2. Kev (pinned SHA) + model env (uv, Python 3.12, torch 2.8 cu128, flash-linear-attention 0.5.2).
# Everything lives under /workspace so a stopped pod keeps it.
set -euxo pipefail
FORK_SHA=$(cat scripts/pins/procgen.sha)
KEV_SHA=$(cat scripts/pins/kev.sha)
NIMBLE_SHA=$(cat scripts/pins/nimble.sha)
export HF_HOME=/workspace/hf MAMBA_ROOT_PREFIX=/workspace/micromamba PATH=/workspace/bin:$HOME/.local/bin:$PATH
cd /workspace/starchaser
mkdir -p third_party /workspace/bin
[ -d third_party/procgen/.git ] || git clone -q -b starchaser https://github.com/bradhinkel/starchaser-procgen third_party/procgen
git -C third_party/procgen checkout -q $FORK_SHA
[ -d third_party/kev/.git ] || git clone -q https://github.com/jaredpalmer/kev third_party/kev
git -C third_party/kev checkout -q $KEV_SHA
[ -d third_party/nimble/.git ] || git clone -q https://github.com/bespokelabsai/nimble third_party/nimble
git -C third_party/nimble checkout -q $NIMBLE_SHA
# game env
[ -x /workspace/bin/micromamba ] || (curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xj -C /workspace bin/micromamba)
[ -d $MAMBA_ROOT_PREFIX/envs/starchaser-game ] || micromamba create -y -q -f envs/environment.game.yml
micromamba run -n starchaser-game pip install -q -e third_party/procgen
micromamba run -n starchaser-game python -c "from procgen import ProcgenGym3Env; ProcgenGym3Env(num=1, env_name='starpilot'); print('procgen ok')"
# model env
command -v uv || (curl -LsSf https://astral.sh/uv/install.sh | sh)
[ -x envs/.venv-model/bin/python ] || uv venv -q envs/.venv-model --python 3.12
uv pip install -q --python envs/.venv-model -r envs/requirements.model.txt --index-strategy unsafe-best-match \
  --extra-index-url https://download.pytorch.org/whl/cu128
# compiled causal-conv1d kernel for Qwen3.5's DeltaNet layers (else transformers falls back to a slow PyTorch path)
uv pip install -q --python envs/.venv-model causal-conv1d==1.7.0 --no-build-isolation || echo "WARN causal-conv1d failed (slow path)"
envs/.venv-model/bin/python -c 'import torch, fla; assert torch.cuda.is_available(); print("torch ok", torch.__version__, torch.cuda.get_device_name(0))'
echo SETUP_DONE
