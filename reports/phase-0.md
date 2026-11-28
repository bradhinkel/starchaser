# Phase 0 report: build, play, record

Date: 2026-11-28 · Machine: laptop, WSL2 Ubuntu 24.04, CPU only · Fork `bradhinkel/starchaser-procgen` at upstream `37b521d` (no changes yet) · Cost: $0 (no GPU)

## Gate 0

| Criterion | Result | Pass |
|---|---|---|
| Git repo with `CLAUDE.md`; Starpilot builds from **our fork** and runs through `server.py` | Repo initialized; fork added as the `third_party/procgen` submodule; built from source; `tests/test_server.py` drives 4 envs over ZeroMQ | ✅ |
| Human plays 10 full episodes; mean score and length recorded as the human baseline | **Waiting on Brad.** Tools ready: `python -m game.record_human --player p1` (keyboard window via WSLg) or `python -m web.app --player p1` (browser, gamepad) | ⏳ |
| Replaying a recorded session from the same seed and level reproduces the score, 5/5 | Scripted stand-in: 5/5 (random-action episodes, `tests/test_determinism.py`), 3/3 through the recorder (`tests/test_recorder.py`), 5/5 through the web UI. Re-run on Brad's sessions with `python -m game.replay_check` | ✅ (re-check on human data) |
| `set_state` determinism, 20/20 | 20/20: identical rewards, done flags and 64×64 frames over 100 actions after restore | ✅ |
| `starpilot-notes.md` covers entities, action map, bolt kinematics, clouds | `reports/starpilot-notes.md` | ✅ |
| (Not gating) Gamepad through the browser; input→frame latency ≤ 100 ms local | Web UI built. Headless websocket test: **p50 67 ms, p95 69 ms** at 15 steps/s, local. That includes waiting for the next tick (up to 67 ms), the step, and the JPEG encode and decode; it excludes the display. **A real gamepad is not tested yet**; Brad needs to try it in Chrome on Windows | ⏳ |

**Random baseline** (hard mode, levels 10000–10099, 200 episodes): mean score 0.97, mean length 83 steps, max score 9, 0 levels completed.

## How to play (for Brad)

```bash
cd ~/Starchaser && source scripts/env.sh
python -m game.record_human --player p1 --episodes 10     # keyboard window: arrows move, D fires right, A fires left
# or, with a gamepad:
python -m web.app --player p1                              # then open http://localhost:8000 in Chrome on Windows
python -m game.replay_check                                # checks every recorded episode replays exactly
```

Sessions land in `data/humans/<timestamp>-p1/` (Parquet per episode + `summary.json` with mean score and steps). Family members use `p2`, `p3`, …

## Differences from the plan and the upstream README

1. **The OS is Ubuntu 24.04, not the 22.04 the plan pins.** I didn't touch the system toolchain (GCC 13, no CMake, no Qt). Instead, `envs/environment.game.yml` builds with **conda-forge's** GCC 15.3, CMake 3.27 and Qt 5.15, installed with **micromamba** in the user's home (no sudo). The same file should work on a RunPod pod. The plan's "pin Ubuntu 22.04" becomes "pin the conda-forge toolchain".
2. **Upstream `environment.yml` pins Python 3.7.3, Qt 5.12.5, CMake 3.21.3, gym 0.15.3 and numpy 1.17.2.** We use Python 3.10 (Procgen's maximum), numpy 1.26.4, gym3 0.3.3, and gym 0.26.2. `pip install -e .` pulled gym 0.26.2 in; it prints a deprecation banner, but we only use the gym3 API.
3. **Qt5Gui needed GL headers** that upstream assumes are on the system. Added `libgl-devel` and `libegl-devel` from conda-forge.
4. **Procgen builds its C++ library on first import** (`building procgen...done`). Nothing extra is needed after `pip install -e`.
5. **The gamepad UI moved off the critical path,** as the v2 plan allows. It is built and tested headlessly, just not yet with a real controller.

## Surprises (details in `starpilot-notes.md`)

- **The world is a fixed 16×16 box, not a scrolling camera.** World coordinates are screen coordinates. This simplifies the export.
- **Enemy bolts fly straight at a fixed 0.8 units/step, aimed at where the ship was when they were fired.** So the threat label is exact under straight-line extrapolation. Counterfactual twins must keep |v| = 0.8 and change only the heading. And whether a bolt is a hit or a near-miss depends entirely on how the ship moved after the shot. Gate 2's ≥ 25% disagreement check between `bolt_threat_8` and `bolt_near_r` is the first real test of whether the concept can be separated.
- **There are 11 distinct actions, and firing means no thrust** (the ship drifts while firing). The ship has momentum: per-axis steady speed ≈ 0.61/step, and velocity × 0.45 per step without thrust. Bolts (0.8) are about as fast as the ship.
- **Clouds are render-only** for the ship and for enemy bolts. Occlusion will be computed geometrically in the export.
- **On a terminal step, gym3 already returns the next episode's observation.** The state export will keep a copy of the terminal frame.

## Next: Phase 1 (local first)

1. C++ state export in the fork (`sc_player`, `sc_entities`, `sc_counts`, `sc_meta`) + decoder + overlay contact sheet + velocity check. Laptop, $0.
2. Serializer v1, schema, Kev scorer, and a Kev 0.8B smoke test on the RTX 5070. Laptop, $0.
3. The throughput benchmark and single-copy switching need a RunPod pod. **I'll quote the live price and wait for your OK before creating one.**
