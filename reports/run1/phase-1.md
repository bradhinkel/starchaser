# Phase 1 report: state export, verification, IPC, scorer, throughput

Date: 2026-11-28 · Laptop (WSL2, RTX 5070 Laptop 8 GB) + one RunPod A40 · **GPU cost: 0.64 h × $0.59 = ~$0.38** (pod `9ovynveprbx6ir`, uptime 2,295 s; billing record not yet posted) vs estimate ~2 h Run 1 + ~3 h Run 2
Commits: `b782473` (export) … `50793d4` (bench + pod scripts). Fork branch `starchaser` at `fc8be6a`, Kev pinned at `556167b`.

## Gate 1 status

| Criterion | Result | Status |
|---|---|---|
| Overlay contact sheet: every visible entity boxed correctly, 50/50 frames | `reports/run1/overlay_sheet.png` (50 frames, levels 10000–10004; full-res copies in `runs/overlay/`). I checked a sample at full resolution: boxes, velocity arrows, clouds and occlusion all line up. **Needs your review.** | ⏳ Brad |
| Velocities: pos(t+1) − pos(t) matches the export, 99%, 1,000 steps | Entities: **99.98%** (17,921/17,924; the 3 misses are killed enemies being erased). Ship, away from the edges: **100%** displacement and **100%** momentum rule (2,632/2,632 frames). At the edges the engine scales the velocity by the unblocked sub-step fraction (1,321 frames); documented, not an export bug. `reports/run1/export_check.json` | ✅ |
| Serializer unit test: no banned derived fields | `tests/test_serialize.py`: every line after the preamble must match the raw field grammar, with no threat/collision/distance/safe/… words, and no occluded entities | ✅ |
| Latency/throughput report and decision rule | A40: **Kev 9B 12.7 decisions/s** (prefix cache, eager, bf16), Kev 0.8B 62. Passes the proposed rule (≥ 8 on the A40); the v2 rule (≥ 20 batched) is not reachable. See "Throughput". | ✅ (rule change needs Brad) |
| Median prompt length vs Pac-Man | **438 tokens** on random-play states, of which the fixed preamble is 297. 526 in the model's own play (more enemies alive). | ✅ (Pac-Man comparison in the final report) |
| Single-copy switching: variants match, VRAM fits, switch < 1 s | Kev 9B on the A40 (bf16): **argmax agreement 0.984**, max \|dp\| 0.047, restore exact, switch **< 2 ms**, peak VRAM **28 GB** of 46. Kev 0.8B: fp32 agreement 1.00 (\|dp\| 0.010), bf16 0.86. Needed a fix for dead norm channels (below). | ✅ |
| Full loop end to end on the laptop | Game server (py3.10) → ZeroMQ → Kev 0.8B (py3.12): 16 episodes, **21 decisions/s end to end**. Zero-shot score 0.38, 62 steps (worse than random: 0.97 / 83) | ✅ |

## Human baseline (Gate 0, played 2026-11-28)

p1, web gamepad UI, hard mode, 2 sessions, **23 episodes: mean score 1.26 ± 0.36 (SE), 81 steps**. All 23 replay exactly from their level seeds. For reference: random 0.97 / 83 steps; zero-shot Kev 0.8B 0.38 / 62 steps. (The second session has no `summary.json` because the server was stopped mid-session; its 5 episode files are complete.)

## A40 results (pod `9ovynveprbx6ir`, CA-MTL-1, CUDA 13.2 host, image `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404`)

Decisions/s, bf16, 256 real states (`reports/run1/bench_a40_kev0.8b.json`, `reports/run2/bench_a40_kev9b.json`):

| Model | Full eager, b1 | Full eager, b8 | **Prefix cache, eager, b1 / b8** | Fused full, b1 / b32 | Load | Peak VRAM |
|---|---|---|---|---|---|---|
| Kev 0.8B | 21.8 | 39.1 | 23.2 / **61.6** | 18.0 / 66.3 | 36 s | 3.5 GB |
| Kev 9B | 7.7 | 7.5 | **12.7** / 12.6 | 9.7 / 9.4 | 79 s | 20 GB |

- The 9B is compute-bound as predicted: batching adds nothing. The prefix cache gives 1.65×.
- On the A40 the 0.8B is not saturated by one prompt, so batching does help it (62 at batch 8).
- Prefix vs full pass: 9B max \|dp\| 0.046, argmax agreement 1.00; 0.8B 0.017 / 0.98.
- Median prompt 552 tokens on these states (299 preamble).

### Surprise: dead norm channels in Qwen3.5-9B

The first 9B switch check returned NaN. `post_attention_layernorm` in layers 0–3 has a channel with gain `1+g = 0` exactly (one channel, the massive-activation dimension), and `fold_in` divides by the gain.

- **The fold can only be exact if `v` is zero on that channel:** the norm discards `x_j`, and the reflected stream needs it to undo the mix.
- **Fix** (`edit/wsp.py`): `dead_channels` / `live_direction` project `v` off dead channels; `reflect_stream` refuses a `v` that has weight on them; `fold_in` uses a safe inverse; a new unit test covers it.
- **82% of the mean residual direction sat on that one channel.** Phase 8 directions are computed on centred activations and will be projected the same way, with the removed fraction reported.
- **Memory fix:** variants are now stored in the model dtype as they are built (`out_dtype="model"`). That took peak VRAM from 44 GB to 28 GB.
- **No fp32 check on 9B:** 36 GB of fp32 weights plus a variant don't fit on the A40. The algebra is model-independent and exact in fp32 on 0.8B; Gate 8 will validate fp32 9B edits a layer range at a time, or on an 80 GB card.

## What was built

- **Fork export** (`starchaser_export.h`, `vecgame.cpp`, `starpilot.cpp`; read-only, documented in the fork README):
  - `sc_player` [8], `sc_entities` [64×10], `sc_counts` [10], `sc_meta` [4]
  - plus **`sc_event` [4]**, not in the plan: death type, level complete, episode length, and done for the step that just ended. It's needed because gym3 resets before observing.
- `game/state_export.py` (decoder), `game/overlay.py` (contact sheet), `game/verify_export.py` (velocity check).
- `game/server.py` now returns decoded states (`states=True`).
- `harness/serialize.py` + `schema.py`:
  - 11-option `choice` question, order shuffled per (level seed, step);
  - positions at 1 decimal, **velocities at 2 decimals** (the plan said 1; see below).
- `harness/scorer.py` (Kev backend, raw probabilities at T = 1, preamble prefix cache) and `harness/agent.py` (batched play loop → Parquet with the decoded state per decision).
- `edit/wsp.py` (Pac-Man port: layout read from the live model), `interp/hooks.py`, `edit/switch_check.py`, `harness/bench.py`.
- `scripts/pod_setup.sh`, `pod_sync.sh`, `pod_run.sh`, with pinned SHAs in `scripts/pins/`.

## Throughput: what the laptop showed

Kev 0.8B, bf16, 128 real states (`runs/run1/bench_laptop_kev0.8b.json`, local):

| Config | Batch 1 | Batch 8 | Batch 32 |
|---|---|---|---|
| Full pass, eager DeltaNet kernels | 11.7 | 7.3 | 12.2 |
| Full pass, Kev's fused Triton kernels | 18.3 | 18.2 | 18.0 |
| **Preamble prefix cache, eager kernels** | 19.8 | **21.7** | 20.7 |

Findings:

1. **Batching doesn't help.** One 450-token prompt already saturates the GPU (≈ 14 TFLOPS achieved on 0.8B), so cost scales with tokens × parameters.
   - By the same arithmetic, Kev 9B on an A40 should land at roughly 8–15 decisions/s. Pac-Man's Nimble 9B measured 110 ms per decision.
   - So **the v2 rule "≥ 20 decisions/s batched for Kev 9B on the A40" was based on a wrong assumption** (that batching multiplies throughput). I propose: **stay on the A40 if Kev 9B reaches ≥ 8 decisions/s with the prefix cache; otherwise compare cost per decision against an H100** ($2.69–4.39/hr).
2. **The prefix cache is the real lever.** The fixed 297-token preamble runs once and only the ~140 state tokens run per decision, for about 2× on 0.8B. It matches the full pass to bf16 noise (max \|dp\| 0.02, argmax agreement 0.99–1.00).
3. **Kev's fused kernels are wrong when continuing from a cache.** Even Kev's own whole-state prefix path is off by up to 0.37 with them. So we use eager kernels with the prefix cache. All runs use one consistent path (prefix cache, eager, bf16).
4. **Cost forecast impact.** Measured: 12.7 decisions/s for 9B. Earlier estimate at about 10 decisions/s: Phase 7's ~20 conditions × 200 levels × ~300 decisions would take ~30 h (~$18), not the 12 h (~$7) in §1.1. Run 2 would go from ~$38 to ~$50. Ways to keep it down:
   - fewer levels per condition (pre-registered);
   - action repeat k = 2, which halves decisions;
   - same-state metrics, which are batch-scored and cheap.
   At the measured 12.7/s, Phase 7 is ~26 h (~$15) and Run 2 ≈ $47 before those savings. §1.1 updated.

## Differences from the plan

- **Velocities at 2 decimals.** At 1 decimal, a bolt's extrapolated position could drift by up to 0.5 units over 10 steps, comparable to the 0.8 hitbox. Positions stay at 1 decimal.
- **Fixed sizes move into the preamble.** `w`/`h` is printed only for turrets and the finish line; every other type has a fixed size. Your own shots are listed last, at most 4. Both cut tokens.
- **`sc_meta` replaces the level seed with the export candidate count.** A float32 can't hold a 31-bit seed exactly, and the seed is already in the standard `level_seed` info.
- **Occlusion threshold is 80% box coverage.** At 50%, half-visible ships at a cloud's edge were flagged.
- **Kev's training needs `--max_state 1024`.** Its default state limit is 384 tokens; ours are p90 568, max 824.
- **The single-copy check uses the mean residual direction.** A random direction barely changed the outputs (0.024), so it couldn't test the equivalence; the mean direction changes them by 0.98.
- **The edit vs hook gap in bf16 grows with \|h·v\|.** Gate 8 will validate edits in fp32 and report bf16 separately.

## Needs Brad

1. **Review `reports/run1/overlay_sheet.png`** (Gate 1 criterion 1: every visible entity boxed correctly).
2. **Approve the throughput rule change:** stay on the A40 if Kev 9B reaches ≥ 8 decisions/s with the prefix cache. Measured: 12.7, so Run 2 stays on the A40.
3. **Approve Gate 1** and the start of Phase 2: labels and the bulk game runs for Run 1, on this pod.
   - Pod `9ovynveprbx6ir` is **stopped**. Its 80 GB `/workspace` keeps the built envs and both Kev checkpoints. The disk bills while stopped; I'll terminate the pod if you'd rather not keep it.
