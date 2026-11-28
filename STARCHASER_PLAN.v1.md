# Project Plan: StarChaser

**Finding, flipping, and baking a "that bolt is going to hit me" concept inside an open-weight decision model playing Starpilot. Fully open source and reproducible.**

Owner: Brad Hinkel · Implementer: Claude Code · Analyst: Claude Fable 5.2 (`claude-fable-5-2`, fallback `claude-opus-5-5`)
Target: Seattle AI Tinkerers, Games track. Successor to the Pac-Man Danger Switch demo.

---

## 0. Why this project exists, and what it claims

The Pac-Man Danger Switch worked, but Berkeley's license means it can only be shown, not shared. StarChaser repeats the experiment on a game with an MIT license, so that **anyone can clone the repo, run one setup script, and reproduce every number in the talk**. Reproducibility is a requirement here, not a bonus (see Phase 10).

Same three claims as before, on a harder concept:

1. **Readable.** The model computes *"an enemy bolt is on a collision course with me"* from raw positions and velocities. Nothing in the input states it.
2. **Causal.** Steering along that direction changes evasive behavior *only when a threat exists*.
3. **Programmable.** A closed-form weight edit reproduces the steered behavior with no hooks.

New to this version: **generalization**. Procgen levels are procedurally generated, so we can show that the concept and the edit carry over to levels the model never saw.

Terminology is the same as in the Pac-Man plan: **steering** (an inference-time hook, the dial), **weight editing** (closed-form, permanent, weight-space programming), **tuning** (LoRA, competence only).

Naming: the game is **Starpilot** (from OpenAI Procgen). **StarChaser** is this project and our fork.

---

## 0.1 Model sequencing (decided)

1. **Run 1, dress rehearsal: Kev 0.8B, bf16, on the laptop's RTX 5070, through Gate 8.** Don't quantize: the in-place rank-1 edits need full-precision weights. Every gate result is a real data point. A Gate 4 failure here is cheap and diagnostic (capacity vs data), and any fixes carry forward.
2. **Run 2, headline: Nimble 9B on the A40, Phases 2–9.** Reuses everything from Run 1. Phases 0–1 are re-run only for the latency benchmark and single-copy weight switching.
3. **Optional, scale story: Kev 4B and/or 9B on the cloud.** Same family, so scale is the only variable. Question: at what size does an editable threat concept appear?

Kev vs Nimble is reported as a side observation, not a controlled comparison, because the decision head and training recipe both differ.

## 1. Recommended stack

| Layer | Choice | Notes |
|---|---|---|
| Game | OpenAI Procgen, `starpilot` env. Repo `github.com/openai/procgen`, MIT | Status: maintenance mode. Python **3.7–3.10 only**, 64-bit, CPU needs AVX. Logic is in C++, Qt for drawing. |
| Our fork | `starchaser-procgen`: Procgen plus a state export via `info_type` | Name it clearly. Results are **not** standard Procgen benchmarks. |
| Game process | Python 3.10 env (conda, per Procgen's `environment.yml`), **built and run in WSL2 Ubuntu on Brad's Windows laptop** (Intel Core Ultra 9, AVX2) for Phase 0. The same Linux build runs on the droplet | Separate from the model process. Native Windows build (needs the VS 2019 / v142 toolset) is a fallback only. |
| Local dev model | Kev 0.8B, or Kev 4B quantized, on the laptop's RTX 5070 (8 GB) | For developing the harness, serializer, and IPC without paying for cloud GPU time. Not for results. |
| Model process | Python 3.12, PyTorch 2.8, Nimble (`bespokelabs/Bespoke-Nimble-9B`, `github.com/bespokelabsai/nimble`) | Fallback for speed: Kev 4B (`jaredpalmer/kev-4b`). |
| IPC | ZeroMQ (`pyzmq`) REQ/REP or a plain TCP socket with msgpack | Game server ↔ model client. |
| Human input / demo UI | **Browser front end using the Gamepad API**, served by a small FastAPI + WebSocket app on the game server | Works for any USB or Bluetooth controller (Xbox, PlayStation, generic). Works whether the game runs on the laptop or the droplet. Tinkerers can run it with no native installs. |
| Local fallback for human play | `pygame` 2 joystick API | Only if the game runs locally and the browser path isn't ready. |
| Compute | DigitalOcean A40 (48 GB), confirmed as the card behind Pac-Man's ~4 decisions/s. H100 if Gate 1 latency fails | Target: **one** copy of the 9B weights serves base, tuned, and edited variants (see Phase 1, task 9). |
| Interpretability / editing | **Reuse the Pac-Man project's `interp/` and `edit/` modules** (your own code, no license constraint) | Port them into this repo. |
| Probes / storage | scikit-learn, numpy, safetensors, Parquet | |
| Analyst | Fable via Claude Code or a scripted API loop | Same toolbox pattern as before. |

---

## 2. Ground rules for Claude Code (put these in `CLAUDE.md`)

1. **Stop at every gate.** Write `reports/phase-N.md` with the metrics, pass/fail for each criterion, and anything surprising. Wait for Brad's approval.
2. **Public by design.** Everything in this repo must be publishable: no Berkeley code, no secrets, no keys. Third-party code comes in through submodules or pinned downloads with its licenses kept.
3. **Determinism.** Seed everything. Log the seed, git SHAs (ours and the fork's), the model revision, and the config with every result. Procgen levels are set by `start_level` and `num_levels`. Log both.
4. **Verify third-party commands** against the official READMEs. Record any differences in the phase report.
5. **No derived features in the model input.** The serializer emits raw entity fields only: no `threat`, `collision`, `time_to_impact`, `safe`, or similar. A unit test enforces this.
6. **Pre-registration.** Causal tests are committed before any steering run (Phase 7a).
7. **Licenses to check before release:** Procgen (MIT, plus `ASSET_LICENSES.md` for sprites), Nimble's weights license, Qwen3.5's license. Phase 10 depends on these.

---

## 3. Repo layout

```
starchaser/
  CLAUDE.md  README.md  LICENSE (MIT)
  third_party/procgen/         # git submodule -> our fork starchaser-procgen
  envs/                        # environment.game.yml (py3.10), environment.model.yml (py3.12)
  game/
    server.py                  # owns the Procgen env; step/reset/get_state/set_state over IPC
    state_export.py            # decodes info arrays -> entity dicts
    overlay.py                 # draws exported entities on rendered frames (verification)
    human_play.py              # pygame fallback
  web/
    app.py                     # FastAPI + WebSocket: frame stream, gamepad input, demo dial
    static/index.html          # Gamepad API client, canvas, dial, danger meter
  harness/
    serialize.py  schema.py  agent_nimble.py  labels.py  run_games.py  bench_latency.py
  oracle/
    rollout_oracle.py          # search with get_state/set_state on the real simulator
  data/humans/                 # recorded joystick sessions (Parquet)
  train/  interp/  edit/  eval/  tests/  reports/  demo/
```

---

## Phase 0: Build, play, and wire up the joystick (the human part)

**Goal:** Starpilot runs from our fork. A human can play it with a gamepad through the same server and UI the demo will use, and every human session is recorded.

**Tasks**

1. **Platform: WSL2 first.** Brad's laptop is Windows on an Intel Core Ultra 9, which has AVX2 and meets Procgen's CPU requirement. Build and run the game server inside **WSL2 Ubuntu** (Python 3.10 conda env). WSL usually can't see a gamepad, so the controller is read by **Chrome on the Windows side** through the Gamepad API and sent over `localhost` to the server in WSL. If the WSL build fails, fall back to a native Windows build (Visual Studio 2019 / v142 toolset) and record why. The droplet uses the same Linux build later.
2. **Fork and build from source.** Fork `openai/procgen` as `starchaser-procgen`, add it as a submodule, and follow the official dev install:
   ```bash
   cd third_party/procgen
   conda env update --name starchaser-game --file environment.yml
   conda activate starchaser-game
   pip install -e .
   python -c "from procgen import ProcgenGym3Env; ProcgenGym3Env(num=1, env_name='starpilot')"
   python -m procgen.interactive --env-name starpilot
   ```
   Play a few rounds with the keyboard to confirm the build works.
3. **Read `src/games/starpilot.cpp`** (confirm the path) and write `reports/starpilot-notes.md` covering:
   - The entity types (player, enemy kinds, turrets, meteors, clouds, player bolts, enemy bolts) and their fields (x, y, vx, vy, rx, ry/hitbox, health, type id).
   - **Which of Procgen's 15 discrete actions Starpilot actually distinguishes.** Map each to its effect (move direction, fire, special, no-op). This becomes the action enum.
   - How scrolling, spawning, and enemy aiming work, and the episode length limit.
   - How clouds occlude (render-only, or does it affect anything in game logic?).
4. **Game server (`game/server.py`).** Owns one `ProcgenGym3Env(num=1, env_name="starpilot", ...)` with configurable `distribution_mode`, `start_level`, `num_levels`, and `rand_seed`. Exposes `reset`, `step(action)`, `get_state`, `set_state`, `render_frame` over IPC. Use the env's high-resolution RGB render option for display (confirm the exact argument and info key in the README or source) and keep the 64×64 observation for nothing but debugging.
5. **Web UI (`web/`).** FastAPI serves `index.html`. The browser:
   - Reads the gamepad through the Gamepad API (left stick or D-pad → direction, A → fire, B → special if Starpilot uses it), with keyboard as fallback.
   - Sends the current input state over the WebSocket at a fixed tick.
   - Draws streamed frames (JPEG/WebP over the WebSocket) on a canvas, scaled up with nearest-neighbor.
   The server advances the game **at a fixed human tick rate** (start at 15 steps/s, configurable), applying the most recent input on each tick.
6. **Human recording.** Every human session writes Parquet: seed, level, step, action, reward, done, and (once Phase 1 lands) the exported state. Add a session ID and player name. These become the human baseline and extra training data.
7. **Pygame fallback (`game/human_play.py`).** A minimal local loop with `pygame.joystick`, for the case where the game runs on the laptop and the browser path isn't ready.

**Gate 0**

- [ ] Starpilot builds from **our fork** and runs through `server.py`.
- [ ] A gamepad controls the ship through the browser UI. Input-to-screen latency is measured (target ≤ 100 ms local, ≤ 200 ms to the droplet) and recorded.
- [ ] A human plays 10 full episodes. Mean score and episode length are recorded as the **human baseline**.
- [ ] Replaying a recorded session's action sequence from the same seed and level reproduces the same score, 5/5.
- [ ] `starpilot-notes.md` covers the entity list, the action map, and how clouds behave.

---

## Phase 1: Real state export, verification, IPC, and latency benchmark

**Goal:** The fork exports exact game state. We prove it matches the pixels. The model process can drive the game, and we know the decision rate before committing to the design.

**Tasks**

1. **C++ state export in the fork.** Following Procgen's documented pattern, define new `info_type`s in the `VecGame` constructor and fill them in Starpilot's `observe()`:
   - `sc_player`: float32 [8]: x, y, vx, vy, rx, ry, health, alive.
   - `sc_entities`: float32 [MAX_E, 10]: type_id, x, y, vx, vy, rx, ry, health, occluded_flag, valid_flag. Pick MAX_E from the notes (e.g. 64) and pad unused rows with valid=0.
   - `sc_counts`: int32 [n_types].
   - `sc_meta`: float32 [4]: step, scroll offset, level seed, cloud coverage.
   Keep the change minimal and contained, and leave game logic untouched. Document it in the fork's README.
2. **Decoder (`game/state_export.py`):** info arrays → typed entity dicts in one consistent coordinate frame (state which: world or screen, and the units).
3. **Overlay verification (`game/overlay.py`).** For sampled frames, draw each exported entity's hitbox and velocity vector on the high-res render, color-coded by type. Produce a contact sheet of 50 frames across 5 levels, including frames with clouds, many bolts, and turrets.
4. **IPC split.** The game server stays on Python 3.10. The model client (Python 3.12) connects over ZeroMQ/TCP. Measure the IPC round trip on its own.
5. **Serializer v1 (`harness/serialize.py`).** Compact text, raw fields only, entities sorted by distance to the player, only visible (non-occluded) entities in v1. Example shape:
   ```
   Starpilot. You are the ship. Screen 0..W x 0..H, x right, y up.
   Ship: x 12.3 y 6.1 vx 0.0 vy 0.4 health 1
   Enemy bolt: x 16.0 y 6.5 vx -0.8 vy -0.1
   Enemy fast: x 22.4 y 3.0 vx -0.5 vy 0.0 health 1
   Turret: x 30.0 y 9.0 health 4
   Meteor: x 18.0 y 2.0 r 1.5
   ```
   Round to one decimal place to save tokens. Keep a fixed rules preamble covering ship, bolts, collisions, and fire.
6. **Schema (`harness/schema.py`).** One enum field `action` with Starpilot's distinct actions from the Phase 0 map, shuffled per step with a seed, each with a label description.
7. **Latency benchmark (`harness/bench_latency.py`).** On the A40, run Nimble on 500 real Starpilot states and log for each decision: prompt tokens, prefill time, total score time, IPC time, end-to-end time. Run it in these configurations:
   - (a) baseline;
   - (b) with prefix caching of the static preamble and schema (confirm what Nimble supports; if nothing, implement KV-cache reuse for the fixed prefix in a plain `transformers` path);
   - (c) with flash attention / SDPA in bf16;
   - (d) Kev 4B for comparison.
   Report decisions/s for each.
8. **Choose the action repeat.** From the benchmark, pick action repeat `k` so that `decisions/s × k ≥ 15` playback frames/s. Check that the repeat doesn't wreck play by running the Phase 3 oracle at `k` = 1, 2, 4 later.
9. **Single-copy weight switching.** Show that one in-memory copy of the 9B weights can serve every variant: base (LoRA adapter off), tuned (adapter on via PEFT), and edited (the scaled rank-1 edit from Phase 8, applied and undone in place). Measure peak VRAM on the A40 with the model, the adapter, and activation caching, and the time to switch variants.
10. **Local development path.** Run the full loop (game in WSL2, browser gamepad UI, harness, IPC) against Kev 0.8B or quantized Kev 4B on the laptop's RTX 5070, so plumbing bugs are found before cloud time is spent.

**Gate 1**

- [ ] The overlay contact sheet shows every visible entity boxed correctly, with no missing or phantom entities, in 50/50 frames. Brad reviews the sheet.
- [ ] Velocities check out: position(t+1) − position(t) matches the exported velocity within tolerance, for 99% of entities across 1,000 steps.
- [ ] A serializer unit test confirms no banned derived fields.
- [ ] Latency report delivered. **Decision rule:** if the best configuration on the A40 reaches ≥ 3 decisions/s, stay on the A40. Otherwise test the H100 and/or Kev 4B and pick one. Record the chosen model, GPU, and `k`.
- [ ] Median prompt length is recorded and compared with the Pac-Man prompts (we expect it to be shorter).
- [ ] Single-copy switching works: base, tuned, and edited variants produce outputs identical to separately loaded checkpoints (max abs diff in probabilities < 1e-4), peak VRAM fits on the A40 with headroom for activation caching, and switching takes < 1 s.
- [ ] The full loop runs end to end on the laptop with the local Kev stand-in.

---

## Phase 2: Harness (Nimble plays Starpilot)

**Tasks**

1. `harness/agent_nimble.py`: serialize, score, take the argmax (or sample, configurable), hold the action for `k` steps, and log.
2. `harness/labels.py`: ground-truth concepts from the exported state, **never given to the model**:
   - `bolt_threat_T`: some enemy bolt's straight-line extrapolation intersects the ship's hitbox within T steps, assuming the ship holds still (T in {4, 8, 12}).
   - `ttc_min`: minimum time to collision over all bolts (∞ if none).
   - `bolt_near_r`: some bolt within radius r, ignoring velocity. **This is the key control:** proximity without trajectory.
   - `enemy_aligned`: some enemy in the ship's line of fire.
   - `enemy_engageable_d`: some enemy or turret is ahead within distance d and reachable (not blocked by a meteor). This is the aggression counterpart to `bolt_threat_T`.
   - `enemy_dy`: vertical offset to the nearest engageable enemy (used for pursuit metrics).
   - `meteor_ahead`: an impassable meteor in the ship's path.
   - `occluded_threat_T`: a threatening bolt hidden by a cloud (stretch concept).
   - Nuisance control: `ship_y_parity`.
3. `harness/run_games.py`: batch runner → Parquet, one row per decision: state, text, choice order, probabilities, action, all labels, reward, outcome.

**Gate 2**

- [ ] 50 Nimble episodes complete end to end with valid actions throughout.
- [ ] Hand spot-check of 20 rows: `bolt_threat_T` agrees with the overlay drawn for that frame.
- [ ] `bolt_threat_8` and `bolt_near_r` disagree on at least 25% of states with a bolt present. Without that, the two concepts can't be separated.

---

## Phase 3: Baselines and oracle

**Tasks**

1. **Rollout oracle (`oracle/rollout_oracle.py`).** Use the real simulator as the model of the world. At each decision: `get_state`, then for each action simulate H steps (with action repeat `k` and a simple default policy after the first action), `set_state` back, and pick the action with the best return, with a large penalty for death. H around 12–24 steps, tuned for strength vs speed. Output **soft targets** (a softmax over action returns). It's slow, but it only needs to run offline.
2. Agents: random, Nimble zero-shot, oracle, and the **human baseline** from Phase 0.
3. Metrics (`eval/metrics.py`): mean score, survival steps, and the behavioral split:
   - **Evasion rate when threatened:** in `bolt_threat_8` states, the fraction of actions that increase the predicted miss distance.
   - **Evasion rate when merely near:** the same metric, in `bolt_near_r ∧ ¬bolt_threat_8` states.
   - **Fire-when-aligned rate.**

   A competent agent evades bolts that are on course and ignores ones that are merely close. That gap is the behavior we will flip.

   **Personality metrics.** Fear and aggression are measured as **two separate axes**, each computed on the states where it applies, so one doesn't contaminate the other:

   | Axis | Metric | Computed on | Meaning |
   |---|---|---|---|
   | Fear | Evasion-when-threatened | `bolt_threat_8` states | Appropriate caution |
   | Fear | Evasion-when-merely-near (false alarm rate) | `bolt_near_r ∧ ¬bolt_threat_8` | Over-caution, flinching |
   | Fear | Mean accepted time to collision | All states with a bolt in range | How close it lets bolts get before reacting (lower is braver) |
   | Fear | Bolt deaths per 1,000 steps | All | The cost of too little fear |
   | Aggression | Pursuit rate | `enemy_engageable_d ∧ ¬bolt_threat_8` | Fraction of moves that reduce \|`enemy_dy`\| (moving into line) |
   | Aggression | Fire-when-aligned rate | `enemy_aligned` | Taking the shot |
   | Aggression | Engagement range | Kills | Mean distance at which kills happen (lower means closing in) |
   | Aggression | Kills per 100 steps; time spent in the enemy's line of fire | All | Overall offensive pressure, and exposure accepted to get it |

   The **fear index** and **aggression index** are each the z-scored mean of their axis's metrics against the `nimble-starpilot` baseline (exact formula frozen in Phase 7a). Every agent, including the human and the oracle, gets a position on the fear × aggression plane. That plot goes on a slide.

**Gate 3**

- [ ] The oracle beats the human baseline's mean score on 100 held-out levels (if not, document why and keep the stronger of the two as the teacher).
- [ ] The oracle shows the split: evasion-when-threatened ≥ 0.7, evasion-when-merely-near ≤ 0.35.
- [ ] Action-repeat check: oracle performance at the chosen `k` is within 15% of `k=1`.
- [ ] All metrics reproduce within ±2 points on a re-run.
- [ ] The human, oracle, random, and zero-shot agents are plotted on the fear × aggression plane, and the oracle and human are visibly separated from random.

---

## Phase 4: Make Nimble competent (behavior cloning)

**Tasks**

1. Dataset: oracle decisions on training levels (`start_level=0, num_levels=500`), roughly 100k–200k decisions, **oversampling** states with any bolt within range. Optionally mix in human joystick data, tagged by source.
2. Shuffle the choice order per example. Held out: levels 10000+.
3. LoRA-tune from the Nimble checkpoint using Nimble's released recipe, with soft targets if supported.
4. Keep `nimble-base` and `nimble-starpilot`.

**Gate 4 (go / no-go)**

- [ ] On held-out levels: ≥ 70% of the oracle's mean score.
- [ ] Split present: evasion-when-threatened ≥ 0.6, evasion-when-merely-near ≤ 0.4. If it isn't, stop and fix the data.
- [ ] Generalization reported: train-level vs held-out-level score gap.

---

## Phase 5: Activation dataset and counterfactual pairs

The model only ever sees text, so exact counterfactuals can be built **at the text level**. No game surgery is needed.

**Tasks**

1. Cache residual-stream activations at the decision position, every layer, for about 500 held-out episodes (both checkpoints), with labels.
2. **Trajectory pairs (the key dataset):** take real states with a bolt near the ship and create a twin that is identical except for **one bolt's velocity**, changed so it is on course (threat) in one twin and passes by (no threat) in the other. Positions match exactly, so proximity is held constant and only the trajectory differs.
3. **Distance pairs:** the same velocity heading with the bolt placed nearer or farther along its line.
4. Targets: ≥ 20k cached steps, ≥ 3k trajectory pairs, `bolt_threat_8` roughly balanced.

**Gate 5**

- [ ] An automated diff confirms each pair differs only in the intended fields, 100%.
- [ ] Each twin's threat label is recomputed and is correct, 100%.
- [ ] Size, balance, and a data card are in the report.

---

## Phase 6: Fable finds the concept

Port the Pac-Man `interp/analysis_cli.py` toolbox (`probe`, `probe-sweep`, `diff-means`, `cosine --to action-unembed`, `ablate`, `steer`, `patch`, `top-states`) and adapt `top-states` to render the overlay image for each state.

**Fable's brief:** find **two** directions. First, *fear*: where and how `nimble-starpilot` represents `bolt_threat_T`, distinct from `bolt_near_r` (proximity alone). Second, *aggression*: where and how it represents `enemy_engageable_d` / `enemy_aligned`. Report the **cosine between the two directions** at each layer where both are readable, and whether steering one moves the other's metrics. Nearly opposite directions mean the model has a single risk axis and the demo gets one dial. Near-orthogonal directions mean two dials and four personalities. Compare with `nimble-base`. Report candidate directions with layer, construction method, selectivity, cosine to action unembeddings, and the ablation effect. Separate evidence from interpretation. Stretch: does an `occluded_threat` representation exist when occluded entities are left out of the text? (It can't, unless the model infers hidden bolts from context. Either result is worth reporting.)

**Gate 6**

- [ ] `bolt_threat_8` probe: held-out AUROC ≥ 0.90 with selectivity ≥ 0.25 at some layer.
- [ ] **Trajectory, not proximity:** on trajectory pairs, where proximity is identical by construction, the direction separates the twins with AUROC ≥ 0.85.
- [ ] **Not an output bias:** |cosine| ≤ 0.2 with every action unembedding row.
- [ ] Ablating the direction drops evasion-when-threatened by ≥ 0.2. A random direction of the same norm changes it by ≤ 0.03.
- [ ] The direction carries over to held-out levels: probe AUROC drops by ≤ 0.05.
- [ ] Aggression direction: `enemy_engageable_d` probe AUROC ≥ 0.85 with selectivity ≥ 0.2, and |cosine| ≤ 0.2 with action unembeddings (it must not just be the "fire" output direction).
- [ ] Fear–aggression relationship reported: the cosine per layer, plus a cross-steering matrix (steer fear → change in the aggression index, and the reverse). This sets whether the demo has one dial or two.

---

## Phase 7: Pre-registered causal tests, then steering

**7a.** Commit `tests/causal_tests.yaml` before any steering run. Proposed starting thresholds (Brad edits, then freezes):

| ID | Test | Pass criterion |
|---|---|---|
| T1 Flip ("fearless") | Reflect, or add with α < 0, at the chosen layer | Evasion-when-threatened falls from baseline to ≤ 0.25 |
| T2 Specificity | Same intervention, no bolt within range | KL to the unsteered action distribution ≤ 0.05. Fire-when-aligned within ±5% |
| T3 Dose response | α ∈ {0, 0.25, 0.5, 1, 2} × norm | Monotonic (Spearman ρ ≥ 0.9) |
| T4 Random control | 10 random directions, same norm and layer | None meets T1 |
| T5 Proximity control | Steer the `bolt_near_r` direction | Weaker effect on T1's metric than the threat direction |
| T6 Paranoid | α > 0 | Evasion-when-merely-near rises by ≥ 0.2 (the agent flinches at harmless bolts) |
| T7 Generalization | T1 and T2 on held-out levels | Pass within 0.05 of the training-level result |
| T8 Aggression up | Scale the aggression component up (c > 1) | Pursuit rate rises by ≥ 0.2, and engagement range falls |
| T9 Aggression down | c → 0 on the aggression direction | Pursuit rate and fire-when-aligned fall by ≥ 0.2, with bolt evasion unchanged within ±0.05 |
| T10 Independence (only if two dials) | Move each dial alone | The off-axis index changes by ≤ 0.3 SD |
| T11 Dial ↔ hook equivalence | Scaled weight edit at c vs hook steering at the matching strength | Metrics agree within ±0.05 at c ∈ {−1, 0, 0.5, 2} |

**7b.** Run over 200 fixed held-out levels per condition.

**Gate 7**

- [ ] The YAML commit predates all steering runs (shown from git history).
- [ ] T1–T5 and T7 pass. T6 is reported.
- [ ] Failures reported plainly with Fable's diagnosis. Any threshold change has a logged reason.

---

## Phase 8: Bake it into the weights

Reuse `edit/bake.py` from Pac-Man.

- **Scaled edit family (primary, this is the dial):** `W'(c) = (I + (c−1)vvᵀ)W` on each output projection writing into the residual at the chosen layer, or across the span of concept layers if a single layer doesn't reproduce T1. One parameter c covers every personality: c = 1 unchanged, c = −1 reflection (fearless), c = 0 ablation (threat-blind), c = 2 amplified (paranoid). It's a rank-1 update per matrix, cheap enough to apply live as the dial moves. For c ≠ 0 it is undone exactly by applying 1/c. For c = 0, keep a copy of the affected matrices (small). With two directions (fear v_f and aggression v_a), apply both: `(I + (c_f−1)v_f v_fᵀ)(I + (c_a−1)v_a v_aᵀ)W`. Orthonormalize v_a against v_f first, and report the cosine before you do.
- **Reflection edit:** the c = −1 member of the family, still saved as its own checkpoint for reproducibility.
- **Additive edit (fallback):** fold α·v into an added bias.
- Save as `nimble-starpilot-fearless` (and optionally `-paranoid`) with a model card.

**Gate 8**

- [ ] The edited checkpoint with no hooks matches hook-based T1 within ±0.05, and passes T2, T4, and T7.
- [ ] Double reflection restores the weights (max abs diff < 1e-5 in fp32).
- [ ] No-threat capability (score on bolt-free stretches, fire-when-aligned) within 5% of `nimble-starpilot`.

---

## Phase 9: Demo build

Extend the Phase 0 web UI rather than building a new one.

1. **Pilot selector:** Human (gamepad) · Nimble · Nimble + dial · Nimble-fearless (baked).
2. **Danger meter:** the live projection onto the threat direction. Optionally, highlight the bolt that contributes most (from `patch` or attribution) so the audience sees *which* bolt the model is worried about.
3. **Dial(s):** the **scaled weight edit** applied live in place, not a hook: a fear dial with c_f from −1 (fearless) through 0 (blind) and 1 (normal) to 2 (paranoid). If Gate 6 shows independent directions, add a second dial for aggression (c_a) and a live point on the fear × aggression plane showing where the current pilot sits. A small "hook mode" toggle stays available as the T11 comparison.
4. **Action bars:** Nimble's probability for each action.
5. Playback at `decisions/s × k` frames/s, with a small on-screen label "decides every k frames" to be honest about the action repeat.
6. Demo seeds: 3–4 levels with an early bolt encounter.
7. Backup video of every segment.

**Run of show (about 8 minutes):** (1) A volunteer plays with the gamepad: Starpilot is hard. (2) Nimble plays on the same level, and the danger meter spikes as bolts close in. (3) The evidence slide: trajectory pairs prove it's the trajectory, not proximity, plus the random-direction control. (4) Dial to fearless, and the ship flies into a bolt it previously dodged. Same level, same seed. (5) Dial to paranoid, and it flinches at harmless bolts. (6) If there are two dials: fearless-and-passive, then fearful-and-aggressive, with the plane plot moving live. (7) "There are no hooks. The dial is rewriting rank-1 slices of the weights as I turn it." Save the current setting as a checkpoint, reload it, and the same behavior returns. (8) "It's all on GitHub. Here's the one command."

**Gate 9**

- [ ] Full run of show twice in a row on the real presentation path, including the gamepad segment.
- [ ] Backup video complete. Slide figures generated from logged results.

---

## Phase 10: Open-source release (the point of the project)

**Tasks**

1. **License audit:** Procgen MIT plus asset licenses; Nimble's weights license; Qwen3.5's license. These decide whether we publish the LoRA and edited checkpoints on Hugging Face, or publish only a script that rebuilds them.
2. **Public repo:** `starchaser` (MIT), with the fork as a submodule, pinned environments, `make setup`, `make play` (gamepad UI), `make reproduce-gate-N` targets, and the reports.
3. **Artifacts on Hugging Face (if licenses allow):** `starchaser-nimble-starpilot` (LoRA), the threat direction(s) as safetensors, and `-fearless` / `-paranoid` checkpoints with model cards describing the exact edit. Datasets: oracle BC data and trajectory pairs.
4. **Cheap path for tinkerers:** a `make play` that needs no GPU (human mode), and a "replay mode" that plays logged model runs with the danger meter, so people can explore the results without running a 9B model.

**Gate 10 (reproducibility)**

- [ ] **A fresh droplet, following only the README, reproduces Gate 7's T1 and T2 within tolerance.** Run by Claude Code in a clean environment, with no access to the original working directory.
- [ ] `make play` works on a laptop with a gamepad, or through the droplet-hosted UI, with no GPU.
- [ ] License audit is documented in the repo.

---

## Appendix A: Risks and mitigations

| Risk | Mitigation |
|---|---|
| Procgen won't build on modern toolchains or Apple Silicon | Platform decision in Phase 0. Build on the x86 Linux droplet. Browser UI for play. |
| State export is subtly wrong (coordinates, units, hitboxes) | The overlay contact sheet and velocity consistency check in Gate 1 come before any modeling. |
| Too slow even with prefix caching | Gate 1 decision rule: H100, then Kev 4B. Action repeat. Replay mode for the talk. |
| The rollout oracle is too weak or too slow | Tune the horizon. Fall back to human joystick data plus oracle, mixed. Offline only. |
| The model learns proximity, not trajectory | Trajectory pairs make Gate 6 fail loudly. Fix by oversampling near-miss bolts in BC data. |
| The edit doesn't reproduce the hook effect | Multi-layer span edit. Additive fallback. Report honestly. |
| Weights license blocks redistribution | Publish the training and edit scripts plus directions. Users rebuild locally. |

## Appendix B: What carries over from Pac-Man

Reused directly (your code): `interp/hooks.py`, `cache.py`, `probe.py`, `steer.py`, `analysis_cli.py`, `edit/bake.py`, `verify_bake.py`, the metrics scaffolding, and the gate/report format. New in this project: the game server and state export, the browser gamepad UI, the rollout oracle, text-level trajectory counterfactuals, generalization tests, and the release pipeline.

## References

- OpenAI Procgen: github.com/openai/procgen (MIT). Starpilot env.
- Li et al., *Emergent World Representations*, ICLR 2023, arXiv:2210.13382
- Nanda, Lee, Wattenberg, *Emergent Linear Representations in World Models of Self-Supervised Sequence Models*, arXiv:2309.00941
- Bespoke Nimble: github.com/bespokelabsai/nimble · Kev: github.com/jaredpalmer/kev
- MDN Web Docs: Gamepad API
