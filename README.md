# StarChaser

Finding, flipping, and baking a "that bolt is going to hit me" concept inside an open-weight decision model playing
Starpilot (OpenAI Procgen, MIT). Work in progress — see `STARCHASER_PLAN.md` and `reports/`.

## Setup (game process)

```bash
git clone --recurse-submodules <this repo> && cd starchaser
curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xvj -C ~/.local bin/micromamba
export MAMBA_ROOT_PREFIX=$HOME/micromamba
~/.local/bin/micromamba create -y -f envs/environment.game.yml
source scripts/env.sh
pip install -e third_party/procgen      # builds the C++ game on first import
python -m pytest -q
```

Tested on Ubuntu 24.04 (WSL2). The conda-forge toolchain (GCC 15, CMake 3.27, Qt 5.15) is used, not the system compiler.

## Play (keyboard) and record

```bash
python -m game.record_human --player p1 --episodes 10   # arrows move, D fires right, A fires left
python -m game.replay_check                              # every recorded episode must replay exactly
```

Starpilot is part of [OpenAI Procgen](https://github.com/openai/procgen) (MIT); our fork is
`third_party/procgen` (`starchaser-procgen`). Results here are **not** standard Procgen benchmarks.
