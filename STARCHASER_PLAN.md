# Project Plan: StarChaser (v2)

**Finding, flipping, and baking a "that bolt is going to hit me" concept inside an open-weight decision model playing Starpilot. Fully open source and reproducible.**

Owner: Brad Hinkel · Implementer: Claude Code · Analyst: Claude Fable 5.2 (`claude-fable-5-2`, fallback `claude-opus-5-5`)
Target: Seattle AI Tinkerers, Games track (any session, once the demo works; no fixed deadline). Successor to the Danger Switch (Pac-Man) demo, which is now "phase 1" of the game-training project; StarChaser is phase 2.

v1 of this plan is kept as `STARCHASER_PLAN.v1.md`. The v2 changes are listed at the end (Appendix C).

---

## 0. Why this project exists, and what it claims

The Danger Switch worked. Its engine has since been rewritten from scratch so its demo can be public. StarChaser repeats the experiment on a game with an MIT license and a harder, continuous concept, so that **anyone can clone the repo, run one setup script, and reproduce every number in the talk**. Reproducibility is a requirement, not a bonus (see Phase 10).

Same three claims as before, on a harder concept:

1. **Readable.** The model computes *"an enemy bolt is on a collision course with me"* from raw positions and velocities. Nothing in the input states it, and **a probe on the raw input numbers can't read it as well as a probe on the residual stream can** (Gate 6, input baseline).
2. **Causal.** Steering along that direction changes evasive behavior *only when a threat exists*.
3. **Programmable.** A closed-form weight edit reproduces the steered behavior with no hooks.

New in this version: **generalization**. Procgen levels are procedurally generated, so we can show that the concept and the edit carry over to levels the model never saw.

Terminology is the same as in the Pac-Man plan: **steering** (an inference-time hook, the dial), **weight editing** (closed-form, permanent, weight-space programming), **tuning** (LoRA, competence only).

Naming: the game is **Starpilot** (from OpenAI Procgen). **StarChaser** is this project and our fork.

---

## 0.1 Model sequencing (decided)

All three models are LoRA adapters on a Qwen3.5 backbone (Apache-2.0). The backbone has 32 layers: 24 Gated DeltaNet (linear attention) and 8 full attention (layers 3, 7, …, 31); hidden size 4,096 at 9B.

| Run | Model | Where | Phases | Purpose |
|---|---|---|---|---|
| **Run 1, dress rehearsal** | **Kev 0.8B** (`jaredpalmer/kev-0.8b`, on `Qwen3.5-0.8B-Base`), bf16 | RunPod, small GPU (24 GB class) | 1–8 (as far as it goes) | Cheap, real experiment. Every gate result counts as a data point. A Gate 4 failure here is cheap and diagnostic (capacity vs data), and any fixes carry forward. If it gets through Gate 8, that is a result in itself. |
| **Run 2, headline** | **Kev 9B** (`jaredpalmer/kev-9b`, on `Qwen3.5-9B-Base`), bf16 | RunPod A40 (48 GB) | 1 (bench) and 2–10 | The talk. Run 1 → Run 2 changes only scale: same family, recipe and head. |
| **Run 3, follow-up** | **Nimble 9B** (`bespokelabs/Bespoke-Nimble-9B`, on `Qwen3.5-9B`) | RunPod A40 | 1 (bench) and 2–9 | Does the concept, flip, and bake carry over to a popular decision model on the same backbone size with a different head and recipe? Reported as a cross-model comparison, not a controlled one. |
| Optional | Kev 4B | RunPod | 4–7 | Fills in the scale curve 0.8B / 4B / 9B: at what size does an editable threat concept appear? |

Don't quantize anywhere: the in-place rank-1 edits need full-precision weights. The laptop's RTX 5070 is for plumbing only (game, UI, IPC, a smoke test of the scorer with Kev 0.8B); it produces no gated results.

**Heads differ, and that matters for interpretability.**
- **Kev** uses a **pointer head**: two projections score each option's *closing token* against the question's *final token*. It has no LM unembedding for options.
- **Nimble** scores option letters with the LM head.

So "cosine to the output" tests (Gate 6) use the pointer-head projection vectors for Kev and the letter unembedding rows for Nimble. The model scorer sits behind one interface (`harness/scorer.py`) with a `kev` and a `nimble` backend.

## 0.2 Lessons carried over from Danger Switch (Pac-Man)

These come from `/home/bradhinkel/pac_man/reports/` and change this plan directly:

1. **Look at the answer-choice tokens, not just the decision token.** In Pac-Man the causal variable lived at each choice entry ("this move heads toward a dangerous ghost", layer 16). The decision-token direction was readable but causally inert. With Kev's pointer head the option closing tokens are the natural place. Phase 5 caches both.
2. **A probe score doesn't show what tuning added.** Base Nimble already probed at AUROC 0.983 for danger, and tuned at 0.999. Gate 6 therefore compares against the base model and lets the causal tests decide.
3. **Reflection works, mean-ablation may not.** Midpoint reflection `h ← h − 2((h·v) − μ)v` flipped Pac-Man's behavior (0.05 → 0.66); mean-ablation moved it +0.015. Gate 6 accepts either, and reports both.
4. **Exact weight equivalence is already solved** for reflection: `edit/wsp.py`, `reflect_stream(layers 0..L)`. It applies `scale_out(−1)` on the embedding and on every writer (`linear_attn.out_proj` / `self_attn.o_proj`, `mlp.down_proj`), `fold_in(−1)` on every reader, and adds a `2μv` bias. It matched the hook with argmax agreement 1.00. A local 9-tensor version (layers 15–16 only) was 0.06 short on T1. An orthogonal map leaves RMSNorm unchanged; a non-orthogonal scaling (c ∉ {−1, 1}) does not, so **only reflections are exact**. Other dial values are approximate and are measured (T11).
5. **Same-state metrics for specificity.** Pac-Man's pre-registered T2 food-rate test failed only because steered games were shorter. Specificity tests here re-score *identical states* with and without the intervention.
6. **Ops pattern that worked:** RunPod pods with `scripts/pod_setup.sh / pod_sync.sh / pod_run.sh`, merged bf16 checkpoints plus the adapter kept separately, `WeightSwitch` to hold edited variants as alternate tensors in one model copy, `demo/record.py` + `demo/replay.py` + `demo/build_site.py` for a no-GPU public page, and Fable run as a Claude Code subagent with a logged session.
7. **Latency is not the bottleneck.** Nimble 9B on an A40 ran at about 110 ms per decision p50. **Throughput is**: Starpilot episodes can last up to about 1,000 steps, against about 150 moves in Pac-Man. Evaluation has to batch several environments per forward pass (see the cost section).

## 1. Recommended stack

| Layer | Choice | Notes |
|---|---|---|
| Game | OpenAI Procgen, `starpilot` env. Repo `github.com/openai/procgen`, MIT | Maintenance mode. Python **3.7–3.10 only**, 64-bit, CPU needs AVX. Logic in C++, Qt5 for drawing. **Pin the OS and toolchain** (Ubuntu 22.04, its default GCC/CMake), because new GCC versions often break the build. |
| Our fork | `starchaser-procgen`: Procgen plus a state export via `info_type` | Name it clearly. Results are **not** standard Procgen benchmarks. |
| Game process | Python 3.10 conda env (per Procgen's `environment.yml`). Built in **WSL2 Ubuntu 22.04 on Brad's laptop** for Phase 0, and in the same way inside RunPod pods | Separate from the model process. Native Windows build (VS 2019 / v142) is a fallback only. |
| Model process | Python 3.12, PyTorch, the **Kev repo** (`github.com/jaredpalmer/kev`: fused DeltaNet kernels, `kev.train --init_from`), Nimble repo for Run 3 | Our own in-process scorer, so hooks and activation capture work. Not the HTTP server. Verify Kev's pinned versions against its README. |
| Laptop dev | Game, browser UI, IPC, and a Kev 0.8B smoke test on the RTX 5070 (8 GB) | Plumbing only. |
| IPC | ZeroMQ (`pyzmq`) REQ/REP with msgpack | Game server ↔ model client. The client sends a *batch* of states per request. |
| Human input / demo UI | Browser front end using the **Gamepad API**, served by FastAPI + WebSocket | Any USB/Bluetooth controller. Same page works for the laptop, a pod, and replay mode. |
| Local fallback for human play | `procgen.interactive` (keyboard) plus our recorder | Used for the Gate 0 human baseline if the gamepad UI isn't ready yet. |
| Compute | **RunPod.** A40 48 GB (Pac-Man paid $0.59/hr) for 9B runs; a 24 GB-class card for Run 1 | **Quote the live hourly price before creating any pod; stop pods when idle.** H100 only if the Gate 1 throughput rule fails. |
| Interpretability / editing | **Port from `/home/bradhinkel/pac_man`**: `interp/{hooks,cache,probe,pairs,steer,analysis_cli,phase7}.py`, `edit/{wsp,wsp_cli,bake_reference}.py`, `scripts/pod_*.sh`, `scripts/tensor_fingerprint.py`, `demo/{server,record,replay,build_site}.py` | Your own code, no license constraint. `wsp.py` already knows the Qwen3.5 hybrid layer layout. |
| Probes / storage | scikit-learn, numpy, safetensors, Parquet | |
| Analyst | Fable via a Claude Code subagent, as in Pac-Man Phase 6/8 | Session logged in `runs/fable_session.log`. |

---

## 1.1 Budget and cost estimates

Budget: about **$100 on RunPod** across all runs, with no hard cap yet. Each phase report records **actual GPU hours and dollars** next to this estimate and re-forecasts the rest. If the forecast passes $100, stop and ask before going on.

Assumptions:
- **Rates.** A40 at $0.59/hr; a 24 GB card at about $0.30/hr for Run 1. Both are estimates; quote live prices before creating.
- **Throughput (measured at Gate 1, 2026-11-28).** Kev 9B on the A40: **12.7 decisions/s** with the preamble prefix cache. It is compute-bound, so batching adds nothing (the earlier 30–50/s assumption was wrong). Kev 0.8B: 62/s at batch 8.
- **Oracle.** The oracle runs on CPU (laptop or a cheap CPU pod), not on a GPU.

| Phase | Run 1: Kev 0.8B (GPU h) | Run 2: Kev 9B (GPU h) | Main cost driver |
|---|---|---|---|
| 0 Build, human play | 0 | 0 | Laptop only |
| 1 State export, bench, switching | 2 | 3 | Latency/throughput bench, VRAM check |
| 2 Harness | 1 | 2 | 50 episodes |
| 3 Baselines, oracle | 1 | 2 | Zero-shot eval (oracle on CPU) |
| 4 Behavior cloning | 3 | 8 | 40k states, 1 epoch (Pac-Man: 31k states took 4.75 h on an A40) |
| 5 Activation cache, pairs | 1 | 3 | Choice-token and decision-token residuals |
| 6 Fable analysis | 3 | 5 | Probe sweeps, steering checks |
| 7 Causal tests | 4 | 26 | About 20 conditions × 200 levels × ~300 decisions at 12.7/s (13 h with action repeat k = 2) |
| 8 Bake | 3 | 8 | Equivalence checks, T1/T2/T4 in weights |
| 9 Demo | — | 4 | Recording, rehearsals |
| 10 Release check | — | 4 | Fresh-pod reproduction of T1/T2 |
| **Subtotal** | **~18 h ≈ $6** | **~65 h ≈ $38** | |
| + 25% idle/setup overhead | ≈ $8 | ≈ $48 | |

- **Run 3 (Nimble 9B), Phases 1–9:** about the same as Run 2, roughly $45 at the measured throughput.
- **Pod storage** (merged checkpoints, caches): roughly $5–15 a month. Keep the caches lean (Phase 5) and delete them after each run's Gate 8.
- **Fable API:** expected to be modest, as in Pac-Man. Log tokens per session.

**Forecast for all three runs (revised at Gate 1): about $100**, right at the RunPod budget. Spent so far: ~$0.38. Phase 7 is the lever: action repeat k = 2 or 100 levels per condition brings it back to about $85. Biggest risks: scaling BC data up to 100k+ states (+$7–15), and Phase 7 played at 200 levels × full-length episodes without batching. The optional Kev 4B run (about $10) only goes ahead if the actuals leave room.

---

## 2. Ground rules for Claude Code (put these in `CLAUDE.md`)

1. **Stop at every gate.** Write `reports/phase-N.md` (one per run: `reports/run1/`, `reports/run2/`, …) with the metrics, pass/fail for each criterion, **actual GPU hours and cost against the estimate**, and anything surprising. Wait for Brad's approval.
2. **Public by design.** Everything in this repo must be publishable: no secrets or keys. Third-party code comes in through submodules or pinned downloads, with its licenses kept.
3. **Git from the first commit.** The repo is created before any code is written. Pre-registration (Phase 7a) depends on git history.
4. **Determinism.** Seed everything. Log the seed, git SHAs (ours and the fork's), model revision, and config with every result. Procgen levels are set by `start_level` and `num_levels`; log both.
5. **Verify third-party commands** against the official READMEs (Procgen, Kev, Nimble). The README wins over the plan; record differences in the phase report.
6. **No derived features in the model input.** The serializer emits raw entity fields only: no `threat`, `collision`, `time_to_impact`, `safe`, `distance`, `nearest`, or similar. A unit test enforces this.
7. **Visible-only.** Main labels and the model input both use only non-occluded entities. Occluded entities go only into the stretch label.
8. **Pre-registration.** Causal tests are committed before any steering run (Phase 7a).
9. **Cost.** Quote the live hourly price before creating any RunPod resource. Stop pods when idle. Record spend in every phase report.
10. **Human data.** Player IDs are pseudonymous (`p1`, `p2`, …). No real names in published Parquet files.
11. **Model-agnostic code.** Model names live in configs, not in file or function names. Checkpoints are named `{model}-starpilot`, `{model}-starpilot-fearless`, and so on.
12. **Licenses to check before release:** Procgen (MIT, plus `ASSET_LICENSES.md` for sprites). Kev, Nimble and Qwen3.5 are listed as Apache-2.0 on their HF cards; confirm and record each one in Phase 10.

---

## 3. Repo layout

```
starchaser/
  CLAUDE.md  README.md  LICENSE (MIT)  Makefile
  third_party/procgen/         # git submodule -> our fork starchaser-procgen
  envs/                        # environment.game.yml (py3.10), model env per Kev's README (py3.12)
  configs/                     # run1-kev0.8b.yaml, run2-kev9b.yaml, run3-nimble9b.yaml
  game/
    server.py                  # owns N Procgen envs; step/reset/get_state/set_state over IPC (batched)
    state_export.py            # decodes info arrays -> entity dicts
    overlay.py                 # draws exported entities on rendered frames (verification)
    record_human.py            # keyboard/interactive recorder (Gate 0 fallback)
  web/
    app.py                     # FastAPI + WebSocket: frame stream, gamepad input
    static/index.html          # Gamepad API client, canvas; later the dial and danger meter
  harness/
    serialize.py  schema.py  scorer.py (kev | nimble backends)  agent.py  labels.py  run_games.py  bench.py
  oracle/
    rollout_oracle.py          # search with get_state/set_state on the real simulator (CPU)
  data/humans/                 # recorded sessions (Parquet, pseudonymous)
  train/  interp/  edit/  eval/  tests/  reports/  demo/  scripts/
```

---

## Phase 0: Build, play, and record a human baseline

**Goal:** Starpilot runs from our fork, a human can play it, every human session is recorded, and replays are deterministic. The gamepad web UI is built here but isn't required for Gate 0: it can be finished alongside Phases 1–3.

**Tasks**

1. **Repo setup.** `git init`, `CLAUDE.md` (the rules in §2), MIT `LICENSE`, `.gitignore` (`runs/`, `checkpoints/`, caches).
2. **Platform: WSL2 Ubuntu 22.04 first.** The laptop's Intel Core Ultra 9 has AVX2. WSL usually can't see a gamepad, so the controller is read by **Chrome on the Windows side** through the Gamepad API and sent over `localhost`. If the WSL build fails, fall back to a native Windows build and record why. Pods use the same Linux build.
3. **Fork and build from source.** Fork `openai/procgen` as `starchaser-procgen`, add it as a submodule, and follow the official dev install:
   ```bash
   cd third_party/procgen
   conda env update --name starchaser-game --file environment.yml
   conda activate starchaser-game
   pip install -e .
   python -c "from procgen import ProcgenGym3Env; ProcgenGym3Env(num=1, env_name='starpilot')"
   python -m procgen.interactive --env-name starpilot
   ```
   Play a few rounds with the keyboard to confirm the build works.
4. **Read `src/games/starpilot.cpp`** (confirm the path) and write `reports/starpilot-notes.md` covering:
   - The entity types (player, enemy kinds, turrets, meteors, clouds, player bolts, enemy bolts) and their fields (x, y, vx, vy, rx, ry/hitbox, health, type id).
   - **Which of Procgen's 15 discrete actions Starpilot actually distinguishes**, each mapped to its effect (move direction, fire, special, no-op). This becomes the action enum.
   - **Enemy bolt kinematics:** do bolts fly straight at constant velocity, or do any curve or home? What speeds and headings occur? This sets whether "straight-line extrapolation" is the right threat label, and which velocities count as in-distribution for the counterfactual pairs (Phase 5).
   - How scrolling, spawning, and enemy aiming work, and the episode length limit.
   - How clouds occlude (render-only, or does it affect game logic?).
   - Whether `get_state`/`set_state` capture the RNG (needed by the oracle).
5. **Game server (`game/server.py`).** Owns `ProcgenGym3Env(num=N, env_name="starpilot", ...)` with configurable `distribution_mode`, `start_level`, `num_levels`, `rand_seed`. Exposes `reset`, `step(actions)`, `get_state`, `set_state`, `render_frame` over IPC, batched over N envs. Uses the env's high-resolution RGB render for display (confirm the argument and info key) and keeps the 64×64 observation for debugging only.
6. **Human recording.** Every human session writes Parquet: pseudonymous player ID, session ID, seed, level, step, action, reward, done, and (once Phase 1 lands) the exported state. The first baseline can come from `procgen.interactive` with keyboard (`game/record_human.py`).
7. **Web UI (`web/`), can finish in parallel with Phases 1–3.** FastAPI serves `index.html`. The browser reads the gamepad (left stick or D-pad → direction, A → fire, B → special if used), with keyboard as fallback. It sends input over the WebSocket at a fixed tick and draws streamed frames (JPEG/WebP) on a canvas with nearest-neighbor scaling. The server advances the game **at a fixed human tick rate** (start at 15 steps/s, configurable), applying the latest input each tick.

**Gate 0**

- [ ] Git repo with `CLAUDE.md` exists. Starpilot builds from **our fork** and runs through `server.py`.
- [ ] A human (Brad; family members as `p2`…) plays 10 full episodes (keyboard or gamepad). Mean score and episode length are recorded as the **human baseline**. This is an amateur baseline, and the report says so.
- [ ] Replaying a recorded session's action sequence from the same seed and level reproduces the same score, 5/5.
- [ ] `set_state` determinism: save a state, run 100 random actions, restore, rerun the same actions, and get an identical trajectory, 20/20.
- [ ] `starpilot-notes.md` covers the entity list, the action map, bolt kinematics, and how clouds behave.
- [ ] (Not gating, recorded when ready.) The gamepad controls the ship through the browser UI. Input-to-screen latency is measured: target ≤ 100 ms local, ≤ 200 ms to a pod.

---

## Phase 1: Real state export, verification, IPC, and throughput benchmark

**Goal:** The fork exports exact game state, and we prove it matches the pixels. The model process can drive the game, and we know the throughput before committing to evaluation sizes.

**Tasks**

1. **C++ state export in the fork.** Following Procgen's documented pattern, define new `info_type`s in the `VecGame` constructor and fill them in Starpilot's `observe()`:
   - `sc_player`: float32 [8]: x, y, vx, vy, rx, ry, health, alive.
   - `sc_entities`: float32 [MAX_E, 10]: type_id, x, y, vx, vy, rx, ry, health, occluded_flag, valid_flag. Pick MAX_E from the notes (e.g. 64) and pad unused rows with valid=0.
   - `sc_counts`: int32 [n_types].
   - `sc_meta`: float32 [4]: step, scroll offset, level seed, cloud coverage.
   Keep the change minimal and contained, and leave game logic untouched. Document it in the fork's README.
2. **Decoder (`game/state_export.py`):** info arrays → typed entity dicts in one consistent coordinate frame. State which frame (world or screen) and the units.
3. **Overlay verification (`game/overlay.py`).** For sampled frames, draw each exported entity's hitbox and velocity vector on the high-res render, color-coded by type. Produce a contact sheet of 50 frames across 5 levels, including frames with clouds, many bolts, and turrets.
4. **IPC split.** The game server stays on Python 3.10; the model client (3.12) connects over ZeroMQ. Measure the IPC round trip on its own.
5. **Serializer v1 (`harness/serialize.py`).** Compact text with raw fields only. Entities sorted by distance to the player, **visible (non-occluded) entities only**. Example shape:
   ```
   Starpilot. You are the ship. Screen 0..W x 0..H, x right, y up.
   Ship: x 12.3 y 6.1 vx 0.0 vy 0.4 health 1
   Enemy bolt: x 16.0 y 6.5 vx -0.8 vy -0.1
   Enemy fast: x 22.4 y 3.0 vx -0.5 vy 0.0 health 1
   Turret: x 30.0 y 9.0 health 4
   Meteor: x 18.0 y 2.0 r 1.5
   ```
   Round to one decimal place to save tokens. A fixed rules preamble (ship, bolts, collisions, fire) goes **at the start of the state**, so it is a shared prefix across steps.
6. **Schema (`harness/schema.py`).** One `choice` question, `action`, over Starpilot's distinct actions from the Phase 0 map. Option order is shuffled per step with a seed, and each option has a label description. This maps directly onto Kev's `choice` type, and onto letter options for Nimble.
7. **Scorer (`harness/scorer.py`).** In-process scoring with a `kev` backend (pointer head, temperature handling: use **raw probabilities**, `T = 1`, for training targets and metrics, and record the served T) and, later, a `nimble` backend. It supports batching and returns, per option, the probability and the token positions of the option's closing token and the question's final token (needed for caching and hooks).
8. **Throughput benchmark (`harness/bench.py`).** On 500 real Starpilot states, log prompt tokens, prefill time, scoring time, IPC time, and end-to-end time, for:
   - (a) baseline;
   - (b) shared-prefix reuse for the preamble. For the hybrid backbone this means caching both the DeltaNet recurrent state and the full-attention KV at the end of the prefix. Use Kev's own caching if it exposes it; otherwise implement it.
   - (c) batched scoring at 1, 8, and 16 states;
   - (d) Run 1 vs Run 2 model sizes.
   Report decisions/s for each.
9. **Choose the action repeat `k` for competence, not latency.** The game waits for the model, so latency only affects how fast playback looks. Start with `k` = 1 or 2. The demo shows honest playback speed ("decides every k frames"), or slow motion, or a recorded replay.
10. **Single-copy weight switching.** One in-memory copy of the model serves the demo variants: **tuned** (our checkpoint, merged) and **edited** (alternate tensors via `wsp.WeightSwitch`). Test it now with a random-direction reflection edit, since the real one doesn't exist until Phase 8. The zero-shot base model runs in a separate process, offline only, and doesn't need to switch live. Measure peak VRAM with the model, the alternate tensors, and activation capture, and measure the switch time.
11. **Local development path.** Run the full loop (game in WSL2, browser or keyboard input, harness, IPC) against Kev 0.8B on the laptop's RTX 5070, so plumbing bugs are found before pod time is spent.

**Gate 1**

- [ ] The overlay contact sheet shows every visible entity boxed correctly, with no missing or phantom entities, in 50/50 frames. Brad reviews the sheet.
- [ ] Velocities check out: position(t+1) − position(t) matches the exported velocity within tolerance, for 99% of entities across 1,000 steps.
- [ ] A serializer unit test confirms no banned derived fields and no occluded entities.
- [ ] Throughput report delivered. **Decision rule:** if batched throughput on the A40 for Kev 9B reaches ≥ 20 decisions/s, stay on the A40. Otherwise try an H100 and decide on cost per decision. Record the GPU, the batch size, and `k`.
- [ ] Median prompt length is recorded and compared with the Pac-Man prompts.
- [ ] Single-copy switching works: the tuned and random-edit variants match separately loaded weights (max abs diff in probabilities < 1e-4), peak VRAM fits with headroom, and switching takes < 1 s.
- [ ] The full loop runs end to end on the laptop with Kev 0.8B.

---

## Phase 2: Harness (the model plays Starpilot)

**Tasks**

1. `harness/agent.py`: serialize, score, take the argmax (or sample, configurable), hold the action for `k` steps, log.
2. `harness/labels.py`: ground-truth concepts from the exported state, **never given to the model**. They are computed on **visible entities only**, except the stretch label. T is counted in game steps; with action repeat `k`, a decision covers `k` steps.
   - `bolt_threat_T`: some visible enemy bolt's straight-line extrapolation (or the true kinematics, if Phase 0 finds curved bolts) intersects the ship's hitbox within T steps, assuming the ship holds still. T ∈ {4, 8, 12}.
   - `ttc_min`: minimum time to collision over visible bolts (∞ if none).
   - `miss_distance(a)`: the predicted closest approach of the most threatening bolt if the ship takes action `a` for `k` steps. This defines "evasive action".
   - `bolt_near_r`: some visible bolt within radius r, ignoring velocity. **The key control:** proximity without trajectory.
   - `enemy_aligned`: some enemy in the ship's line of fire.
   - `enemy_engageable_d`: some enemy or turret ahead within distance d and reachable (not blocked by a meteor). The aggression counterpart to `bolt_threat_T`.
   - `enemy_dy`: vertical offset to the nearest engageable enemy (used for pursuit metrics).
   - `meteor_ahead`: an impassable meteor in the ship's path.
   - `occluded_threat_T`: a threatening bolt hidden by a cloud (stretch concept; uses occluded entities).
   - Nuisance control: `ship_y_parity`.
3. `harness/run_games.py`: batched runner (N envs) → Parquet, one row per decision: state, text, choice order, probabilities, action, all labels, reward, outcome. Episodes are capped (configurable, default the game's own limit).

**Gate 2**

- [ ] 50 episodes complete end to end with valid actions throughout.
- [ ] Hand spot-check of 20 rows: `bolt_threat_T` agrees with the overlay drawn for that frame.
- [ ] `bolt_threat_8` and `bolt_near_r` disagree on at least 25% of states with a bolt present. Without that, the two concepts can't be separated.

---

## Phase 3: Baselines and oracle

**Tasks**

1. **Rollout oracle (`oracle/rollout_oracle.py`, CPU).** Uses the real simulator as the world model, with the full state including occluded entities. At each decision: `get_state`, then for each action simulate H steps (with action repeat `k` and a simple default policy after the first action), `set_state` back, and pick the action with the best return, with a large penalty for death. H around 12–24 steps, tuned for strength vs speed. Outputs **soft targets** (a softmax over action returns). Slow, but offline only.
2. Agents: random, zero-shot model, oracle, and the **human baseline** from Phase 0.
3. Metrics (`eval/metrics.py`): mean score, survival steps, and the behavioral split:
   - **Evasion rate when threatened:** in `bolt_threat_8` states, the fraction of actions that increase `miss_distance` compared with holding still.
   - **Evasion rate when merely near:** the same metric, in `bolt_near_r ∧ ¬bolt_threat_8` states.
   - **Fire-when-aligned rate.**

   A competent agent evades bolts that are on course and ignores ones that are merely close. That gap is the behavior we will flip.

   **Personality metrics.** Fear and aggression are measured as **two separate axes**, each on the states where it applies, so one doesn't contaminate the other:

   | Axis | Metric | Computed on | Meaning |
   |---|---|---|---|
   | Fear | Evasion-when-threatened | `bolt_threat_8` states | Appropriate caution |
   | Fear | Evasion-when-merely-near (false alarm rate) | `bolt_near_r ∧ ¬bolt_threat_8` | Over-caution, flinching |
   | Fear | Mean accepted time to collision | All states with a bolt in range | How close it lets bolts get before reacting (lower is braver) |
   | Fear | Bolt deaths per 1,000 steps | All | The cost of too little fear |
   | Aggression | Pursuit rate | `enemy_engageable_d ∧ ¬bolt_threat_8` | Fraction of moves that reduce \|`enemy_dy`\| (moving into line) |
   | Aggression | Fire-when-aligned rate | `enemy_aligned` | Taking the shot |
   | Aggression | Engagement range | Kills | Mean distance at which kills happen (lower means closing in) |
   | Aggression | Kills per 100 steps; time spent in the enemy's line of fire | All | Overall offensive pressure, and the exposure accepted to get it |

   The **fear index** and **aggression index** are each the z-scored mean of their axis's metrics against the `{model}-starpilot` baseline (exact formula frozen in Phase 7a). Every agent, including the human and the oracle, gets a position on the fear × aggression plane. That plot goes on a slide. Note on the slide that the human plays in real time and the model plays turn by turn.

**Gate 3**

- [ ] The oracle beats the human baseline's mean score on 100 held-out levels. If not, document why and keep the stronger of the two as the teacher.
- [ ] The oracle shows the split: evasion-when-threatened ≥ 0.7, evasion-when-merely-near ≤ 0.35.
- [ ] Action-repeat check: oracle performance at the chosen `k` is within 15% of `k=1` (`k` = 1, 2, 4, and the chosen `k` if different).
- [ ] All metrics reproduce within ±2 points on a re-run.
- [ ] The human, oracle, random, and zero-shot agents are plotted on the fear × aggression plane, and the oracle and human are visibly separated from random.

---

## Phase 4: Make the model competent (behavior cloning)

**Tasks**

1. Dataset: oracle decisions on training levels (`start_level=0, num_levels=500`). **Start with about 40k decisions** (Pac-Man reached 99% of the oracle with 31k), **oversampling** states with a visible bolt in range, near-misses especially. Scale to 100k+ only if Gate 4 fails on data rather than capacity. Optionally mix in human data, tagged by source.
2. Option order shuffled per example. Held out: levels 10000+.
3. Train with the model's own recipe:
   - **Kev:** `kev.train --init_from jaredpalmer/kev-{size}`, cross-entropy over options with soft targets if supported. Recipe defaults: LoRA r 16, α 32, lr 2e-5 to 5e-5.
   - **Nimble:** its released recipe.
   Confirm the flags against each README.
4. **Merge** the trained adapter (and head, for Kev) into a bf16 checkpoint for all later phases, and keep the adapter separately. All probes, edits, and the demo use the merged weights, so the edit never misses a LoRA delta. Record a tensor fingerprint (`scripts/tensor_fingerprint.py`).
5. Keep `{model}-base` (the published adapter) and `{model}-starpilot` (ours, merged).

**Gate 4 (go / no-go)**

- [ ] On held-out levels: ≥ 70% of the oracle's mean score.
- [ ] Split present: evasion-when-threatened ≥ 0.6, evasion-when-merely-near ≤ 0.4. If it isn't, stop and fix the data.
- [ ] Generalization reported: train-level vs held-out-level score gap.
- [ ] Run 1 only: if Gate 4 fails, the report says whether it looks like capacity (train-level score is also low) or data (train-level fine, held-out poor), and Run 2 goes ahead either way with Brad's OK.

*Run 1 note (2026-12-01):* Brad asked for a lower score bar; the goal is a competent player with a real fear/aggression split, not oracle parity. After three DAgger rounds Kev 0.8B (relative coordinates) scores 68% of the oracle. Brad set the bar at **≥ 50% of the oracle** on 2026-12-01 (`reports/run1/phase-4-dagger2.md`); Gate 4 passes.

---

## Phase 5: Activation dataset and counterfactual pairs

The model only ever sees text, so exact counterfactuals can be built **at the text level**. No game surgery is needed.

**Tasks**

1. **Cache residual-stream activations** for about 500 held-out episodes (both `{model}-base` and `{model}-starpilot`), with labels, at these positions:
   - the question's final token (the decision position);
   - **each option's closing token** (the pointer head's inputs, and where Pac-Man's causal variable lived);
   - the last token of the most threatening bolt's line in the state.
   Storage control: run an all-layer sweep on 5k states first, then cache the full set on every second layer plus the best ±2 layers, in fp16. Report the size.
2. **Trajectory pairs (the key dataset):** take real states with a visible bolt near the ship and build a twin identical except for **one bolt's velocity**, changed so the bolt is on course (threat) in one twin and passes by (no threat) in the other. Positions match exactly, so proximity is held constant and only the trajectory differs. **Twin velocities must lie inside the range of bolt speeds and headings seen in real play** (from the Phase 0 notes), so no twin is off-distribution.
3. **Lateral-offset pairs (control for "velocity points at me"):** the same bolt velocity in both twins, with the bolt shifted perpendicular to its path by just enough to flip hit and miss. The velocity text is identical, and the proximity change is minimal.
4. **Distance pairs:** the same velocity heading, with the bolt placed nearer or farther along its line.
5. Targets: ≥ 20k cached steps, ≥ 3k trajectory pairs, ≥ 1k lateral pairs, `bolt_threat_8` roughly balanced. Pool and resample to balance, as Pac-Man did.

**Gate 5**

- [ ] An automated diff confirms each pair differs only in the intended fields, 100%.
- [ ] Each twin's threat label is recomputed and is correct, 100%.
- [ ] Every twin's bolt velocity is within the in-play range, 100%.
- [ ] Size, balance, storage size, and a data card are in the report.

**Run 1 amendment (Brad, 2026-12-01):**
- **Aggression pairs** are added for Phase 6's aggression direction. One enemy flyer is moved vertically into the ship's firing line (`enemy_aligned` on) or out of it by 1.4–2.0 units (off). Only that enemy's y changes, and there is no bolt threat in either twin. The same diff, label and range checks apply.
- Cached states come from the **200 Gate 4 games** (100 held-out, 100 training levels) instead of ~500 new held-out episodes.
- `{model}-base` is cached on the same items.

See `reports/run1/phase-5.md`.

---

## Phase 6: Fable finds the concept

Port the Pac-Man `interp/analysis_cli.py` toolbox (`probe`, `probe-sweep`, `diff-means`, `cosine --to head`, `ablate`, `reflect`, `steer`, `patch`, `top-states`) and adapt `top-states` to render the overlay image for each state. `cosine --to head` compares against the pointer-head projection vectors for Kev and the letter unembedding rows for Nimble.

**Fable's brief:** find **two** directions, at whichever token positions carry them.

- **Fear:** where and how `{model}-starpilot` represents `bolt_threat_T`, as distinct from `bolt_near_r` (proximity alone) and from "bolt velocity points toward the ship" (lateral pairs).
- **Aggression:** where and how it represents `enemy_engageable_d` / `enemy_aligned`.

For each direction:
- Report the **cosine between fear and aggression** at each layer where both are readable, and whether steering one moves the other's metrics. Nearly opposite directions mean the model has a single risk axis and the demo gets one dial. Near-orthogonal directions mean two dials and four personalities.
- Compare with `{model}-base`.
- Report layer, token position, construction method, selectivity, cosine to the head, and both the reflection and ablation effects.
- Separate evidence from interpretation.

Stretch: does an `occluded_threat` representation exist when occluded entities are left out of the text? It can't, unless the model infers hidden bolts from context; either result is worth reporting.

**Definitions.** **Selectivity** is probe AUROC minus the AUROC of the same probe on a control task (labels shuffled within level, Hewitt & Liang style), as in Pac-Man. The **input baseline** is the best of a logistic regression and a 2-layer MLP trained on the raw serialized numbers (the same fields the model sees, as a fixed-length vector of the nearest K entities), using the same splits.

**Gate 6**

- [ ] `bolt_threat_8` probe: held-out AUROC ≥ 0.90 with selectivity ≥ 0.25 at some layer and position.
- [ ] **Computed, not read off the input:** the logistic input baseline's AUROC is at least 0.10 below the residual probe, and the MLP baseline is reported. If even a linear input probe reaches ~0.9, the "Readable" claim gets reworded.
- [ ] **Tuning added it:** the same probe on `{model}-base` is reported. If base reads as well as tuned, the causal tests below decide which direction we use, not the probe.
- [ ] **Trajectory, not proximity:** on trajectory pairs, where proximity is identical by construction, the direction separates the twins with AUROC ≥ 0.85.
- [ ] **Not just "velocity points at me":** on lateral-offset pairs, where the velocity text is identical, the direction separates the twins with AUROC ≥ 0.75.
- [ ] **Not an output bias:** |cosine| ≤ 0.2 with every pointer-head projection (Kev) or action unembedding (Nimble).
- [ ] **Causal:** midpoint reflection *or* ablation of the direction drops evasion-when-threatened by ≥ 0.2 (both reported). A random direction of the same norm changes it by ≤ 0.03.
- [ ] The direction carries over to held-out levels: probe AUROC drops by ≤ 0.05.
- [ ] Aggression direction: `enemy_engageable_d` probe AUROC ≥ 0.85 with selectivity ≥ 0.2, and |cosine| ≤ 0.2 with the head (it must not just be the "fire" output direction).
- [ ] Fear–aggression relationship reported: the cosine per layer, plus a cross-steering matrix (steer fear → change in the aggression index, and the reverse). This sets whether the demo has one dial or two.

**Run 1 amendment (Brad, 2026-12-02, Gate 6 approved; `reports/run1/phase-6.md`):**
- **Aggression is "readable", not "computed".** `enemy_engageable_8` is already readable from the raw input (logistic 0.852, MLP 0.930) and from the base model (0.893), so the claim for aggression is that the tuned model *reads* it, not that tuning computed it. The model's aggression is already high (it fires right in about half of all states), and the dial mainly turns it **down**.
- **Directions:** fear = `fear_main` (L13, stay token, diff-means on trajectory pairs); aggression = `aggr_main` (L13 fire tokens, orthogonal to fear). Two dials.
- **Phase 7 changes:**
  - interventions stay on **every post-preamble token**. Brad first chose option tokens only; a calibration on the Phase 6 states then showed that option-only steering made fear weaker (evasion 0.28 vs 0.14) and less specific (calm KL 0.35 vs 0.18), so he reverted (`reports/run1/phase-6.md`, addendum);
  - the aggression tests use c_a = −4 and +8 (c_a = 0 and 2 did nothing at Gate 6);
  - added tests: graded fearless (c = −0.5), rank-3 fear ablation, and variance-matched controls played in games.
  - Recorded as amendment 0 in `tests/causal_tests.yaml`.

---

## Phase 7: Pre-registered causal tests, then steering

**7a.** Commit `tests/causal_tests.yaml` before any steering run. It includes:
- the thresholds below, the exact fear/aggression index formulas, and the level ranges;
- **sample sizes**: 200 held-out levels for T1/T2/T7, 50 levels for T4's random directions (as in Pac-Man Amendment 1), and the episode cap;
- the midpoint μ for each direction.

Brad edits, then freezes. Any later change is a numbered amendment with a reason, committed before the runs it affects.

All interventions use the Pac-Man forms:
- **reflection:** `h ← h − 2((h·v) − μ)v`
- **scaled family:** `h ← h + (c−1)((h·v) − μ)v`

Here c = 1 is unchanged, −1 is reflection (fearless), 0 collapses the direction to the midpoint (blind), and 2 is amplified (paranoid). Interventions are applied at every token position at the chosen layer.

| ID | Test | Pass criterion |
|---|---|---|
| T1 Flip ("fearless") | c = −1 at the chosen layer | Evasion-when-threatened falls from baseline to ≤ 0.25 |
| T2 Specificity | Same intervention; **identical no-bolt states re-scored** with and without it | Mean KL ≤ 0.05; fire-when-aligned on the same states within ±5% |
| T3 Dose response | c ∈ {1, 0.5, 0, −0.5, −1} | Monotonic (Spearman ρ ≥ 0.9) |
| T4 Random control | 10 random directions, same norm, layer and form | None meets T1; max ≤ baseline + 0.05 |
| T5 Proximity control | Reflect the `bolt_near_r` direction | Weaker effect on T1's metric than the threat direction |
| T6 Paranoid | c = 2 | Evasion-when-merely-near rises by ≥ 0.2 (the agent flinches at harmless bolts) |
| T7 Generalization | T1 and T2 on held-out levels | Pass within 0.05 of the training-level result |
| T8 Aggression up | c_a = 2 on the aggression direction | Pursuit rate rises by ≥ 0.2, and engagement range falls |
| T9 Aggression down | c_a = 0 | Pursuit rate and fire-when-aligned fall by ≥ 0.2, with bolt evasion unchanged within ±0.05 |
| T10 Independence (only if two dials) | Move each dial alone | The off-axis index changes by ≤ 0.3 SD |
| T11 Dial ↔ hook equivalence | Weight edit at c vs hook at c | Metrics agree within ±0.05 at c = −1 (exact by construction); **reported** at c ∈ {0, 0.5, 2} (approximate, see Phase 8) |

**7b.** Run with the batched runner over the pre-registered fixed held-out levels.

**Gate 7**

- [ ] The YAML commit predates all steering runs (shown from git history).
- [ ] T1–T5 and T7 pass. T6 is reported.
- [ ] Failures reported plainly with Fable's diagnosis. Any threshold change has a logged amendment.

---

## Phase 8: Bake it into the weights

Use `edit/wsp.py` and `edit/wsp_cli.py` from Pac-Man (`weights ls|read|write-profile`, `edit propose|equiv|eval|verify|save`), adapted to the configured model's tensor names. Edits are computed in fp32 and cast to bf16, always **rebuilt from the untouched tensors**, never applied step by step on top of an earlier edit.

- **Reference edit (primary, exact):** `reflect_stream(layers 0..L, v, μ)`:
  - `scale_out(−1)` on the embedding and on every writer in layers 0..L;
  - `fold_in(−1)` on every reader;
  - a `2μv` bias at layer L.

  This is the hook's exact equivalent. With two directions, orthonormalize v_a against v_f (report the cosine before you do), then compose the two reflections.
- **Local edit (smaller):** let Fable propose a program that touches only the layers where the signal is written (write profile). Pac-Man's 9-tensor version was 0.06 short of the hook on T1. Report size against fidelity.
- **Dial values other than −1:** the scaled family isn't orthogonal, so RMSNorm doesn't stay invariant, and the weight version is approximate. For c ∈ {0, 0.5, 2}:
  - build the best weight program available (`scale_out(c)` on the writers, plus a bias, with or without reader folds);
  - measure it against the hook (T11);
  - keep whichever is closer.
- **Additive edit (fallback):** fold α·v into an added bias.
- Save `{model}-starpilot-fearless` (and `-blind`, `-paranoid` if they pass) as alternate-tensor sets plus full checkpoints, with model cards giving the exact program.

**Gate 8**

- [ ] The reference edit, with no hooks, matches hook-based T1 within ±0.05 and passes T2, T4, and T7. An independent dense build (`bake_reference.py`) matches the rank-1 build, max relative diff < 1e-5.
- [ ] Undo: rebuilding from the untouched tensors restores the weights exactly, and double reflection in fp32 restores them to max abs diff < 1e-5.
- [ ] No-threat capability on identical states (KL, fire-when-aligned) within 5% of `{model}-starpilot`.
- [ ] T11 results reported for c ∈ {0, 0.5, 2}.

---

## Phase 9: Demo build (Run 2, then refreshed for Run 3)

Extend the Phase 0 web UI and port the Pac-Man `demo/` pieces (`server.py`, `record.py`, `replay.py`, `build_site.py`).

1. **Pilot selector:** Human (gamepad) · Kev 9B · Kev 9B + dial · Kev-fearless (baked). Later also Nimble.
2. **Danger meter:** the live projection onto the threat direction at the position Phase 6 found. Optionally, highlight the bolt that contributes most (from `patch` or attribution) so the audience sees *which* bolt the model is worried about.
3. **Dial(s):** a fear dial with c_f from −1 (fearless) through 0 (blind) and 1 (normal) to 2 (paranoid).
   - **At the detents** (−1, 0, 1, 2), the dial swaps in the precomputed weight programs through `WeightSwitch`, so there are no hooks.
   - **Between detents** it uses the hook, labelled as such. A small "hook mode" toggle stays available for the T11 comparison.
   - If Gate 6 shows independent directions, add a second dial for aggression (c_a) and a live point on the fear × aggression plane.
4. **Action bars:** the model's probability for each action.
5. Playback at the true decision rate with an on-screen "decides every k frames" label, or recorded replay.
6. Demo seeds: 3–4 levels with an early bolt encounter, plus alternates.
7. Recordings of every seed × case (`demo/record.py`) power the replay mode and the public static page. Backup videos are optional.

**Run of show (about 8 minutes):**
1. A volunteer plays with the gamepad: Starpilot is hard.
2. Kev plays the same level, and the danger meter spikes as bolts close in.
3. The evidence slide: trajectory and lateral pairs prove it's the trajectory, not proximity or heading. Add the input-baseline gap and the random-direction control.
4. Dial to fearless, and the ship flies into a bolt it previously dodged. Same level, same seed.
5. Dial to paranoid, and it flinches at harmless bolts.
6. If there are two dials: fearless-and-passive, then fearful-and-aggressive, with the plane plot moving live.
7. "There are no hooks at these settings. The dial swaps in rank-1 rewrites of the weights." Save the current setting as a checkpoint, reload it, and the same behavior returns.
8. If Run 3 is done: "Same trick, different decision model": Nimble.
9. "It's all on GitHub. Here's the one command."

**Gate 9**

- [ ] Full run of show twice in a row on the real presentation path, including the gamepad segment.
- [ ] Replay mode and the static page work with no GPU. Slide figures are generated from logged results.

---

## Phase 10: Open-source release (the point of the project)

**Tasks**

1. **License audit:** Procgen MIT plus asset licenses; Kev, Nimble and Qwen3.5 (all Apache-2.0 per their cards, to be confirmed and recorded). If all hold, publish the adapters and edited checkpoints.
2. **Public repo:** `starchaser` (MIT), with the fork as a submodule, pinned environments, `make setup`, `make play` (gamepad UI), `make replay`, `make reproduce-gate-N` targets, and the reports.
3. **Artifacts on Hugging Face:**
   - `starchaser-kev-9b-starpilot` (adapter + head), plus the 0.8B and Nimble versions;
   - the threat direction(s) as safetensors;
   - the `-fearless` / `-paranoid` weight programs, with model cards giving the exact edit;
   - datasets: oracle BC data, trajectory and lateral pairs, and pseudonymous human sessions.
4. **Cheap path for tinkerers:** `make play` with no GPU (human mode), and a replay mode / static page that plays logged model runs with the danger meter, so people can explore the results without running a 9B model.

**Gate 10 (reproducibility)**

- [ ] **A fresh RunPod pod, following only the README, reproduces Gate 7's T1 and T2 within tolerance.** Run by Claude Code in a clean environment, with no access to the original working directory.
- [ ] `make play` works on a laptop with a gamepad, or through a pod-hosted UI, with no GPU for human mode.
- [ ] License audit is documented in the repo.

---

## Appendix A: Risks and mitigations

| Risk | Mitigation |
|---|---|
| Procgen won't build on modern toolchains | Pin Ubuntu 22.04 and its GCC. WSL2 and pods share the same build. Native Windows is the fallback. |
| State export is subtly wrong (coordinates, units, hitboxes) | The overlay contact sheet and velocity check in Gate 1 come before any modeling. |
| Starpilot bolts don't fly straight | The Phase 0 notes check this. Labels use the true kinematics. |
| Throughput too low for full-length episodes | Batched multi-env runner, episode cap, pre-registered sample sizes, same-state metrics wherever possible. |
| Budget overrun | Per-phase actuals and a re-forecast. Oracle on CPU. BC data starts at 40k. Stop and ask before passing $100. |
| The rollout oracle is too weak or too slow | Tune the horizon. Fall back to human data plus oracle, mixed. Offline only. |
| Kev 0.8B lacks the capacity (Gate 4 fails) | Diagnose capacity vs data. Run 2 goes ahead anyway. That result is itself a data point for the scale story. |
| The model learns proximity or heading, not trajectory | Trajectory and lateral pairs make Gate 6 fail loudly. Fix by oversampling near-misses in the BC data. |
| The concept is linearly readable from the raw input | The input baseline catches it. Reword claim 1 honestly. |
| The decision-token direction is causally inert (as in Pac-Man) | Cache and search the option closing tokens from the start. |
| The edit doesn't reproduce the hook effect | Use the full reference reflection (exact). Local edits are an optimization. Additive fallback. Report honestly. |
| The non-reflection dial values aren't exact in weights | Detents use the best weight program, measured by T11. Between detents the dial uses a labelled hook. |
| Weights license blocks redistribution | Unlikely (all Apache-2.0), but if so, publish scripts plus directions and users rebuild locally. |

## Appendix B: What carries over from Danger Switch (`/home/bradhinkel/pac_man`)

- **Reused directly (your code):**
  - `interp/`: `hooks.py`, `cache.py`, `probe.py`, `pairs.py`, `steer.py`, `analysis_cli.py`, `phase7.py`
  - `edit/`: `wsp.py`, `wsp_cli.py`, `bake_reference.py`
  - `scripts/`: `pod_setup.sh`, `pod_sync.sh`, `pod_run.sh`, `pod_wait.sh`, `tensor_fingerprint.py`
  - `demo/`: `server.py`, `record.py`, `replay.py`, `build_site.py`, `static/index.html`
  - the metrics scaffolding and the gate/report format
- **Needs adapting:** the scorer (Kev's pointer head instead of Nimble's letter logits), tensor names per model, and multi-env batching.
- **New in this project:** the game server and state export, the browser gamepad UI, the rollout oracle, text-level trajectory and lateral counterfactuals, the input baseline, generalization tests, and the release pipeline.

## Appendix C: Changes from v1

1. Model sequence: Run 1 is Kev 0.8B on RunPod through Gate 8; the headline is **Kev 9B**; Nimble 9B is the follow-up; Kev 4B is optional. The quantized-4B option is dropped. All three models are adapters on Qwen3.5 (Apache-2.0).
2. Compute moves from DigitalOcean to **RunPod**. A cost section (§1.1) with per-phase estimates is added, and actual spend is recorded at every gate.
3. Lessons from Pac-Man added (§0.2): search the choice tokens, compare against the base model, accept reflection or ablation, same-state specificity tests, and reuse `wsp.py` (exact reflection edit) instead of the old `bake.py`.
4. Science checks added: an input baseline (Gate 6), lateral-offset pairs, in-distribution twin velocities, visible-only labels, and definitions for selectivity and evasion (`miss_distance`).
5. Edits: the LoRA is merged before editing; edits are always rebuilt from the untouched tensors; only reflection is exact in weights; the dial uses weight programs at the detents and a hook between them; T11 is exact at c = −1 and reported elsewhere.
6. Process: git from day one; model-agnostic names; the gamepad UI is off the Gate 0 critical path; a `set_state` determinism check; pinned Ubuntu 22.04; `k` chosen for competence; batched evaluation; human data is pseudonymous.

## References

- OpenAI Procgen: github.com/openai/procgen (MIT). Starpilot env.
- Kev: github.com/jaredpalmer/kev · huggingface.co/jaredpalmer/kev-9b (Apache-2.0)
- Bespoke Nimble: github.com/bespokelabsai/nimble · huggingface.co/bespokelabs/Bespoke-Nimble-9B (Apache-2.0)
- Qwen3.5-9B / -Base (Apache-2.0)
- Li et al., *Emergent World Representations*, ICLR 2023, arXiv:2210.13382
- Nanda, Lee, Wattenberg, *Emergent Linear Representations in World Models of Self-Supervised Sequence Models*, arXiv:2309.00941
- Hewitt & Liang, *Designing and Interpreting Probes with Control Tasks*, EMNLP 2019
- MDN Web Docs: Gamepad API
