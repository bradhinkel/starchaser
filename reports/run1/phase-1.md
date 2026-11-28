# Phase 1 report (in progress): state export, verification, IPC, scorer, throughput

Date: 2026-11-28 · Laptop only (WSL2, RTX 5070 Laptop 8 GB) · **GPU cost so far: $0** (estimate for Phase 1: ~2 h Run 1 + ~3 h Run 2)
Commits: `b782473` (export) … `50793d4` (bench + pod scripts). Fork branch `starchaser` at `fc8be6a`, Kev pinned at `556167b`.

## Gate 1 status

| Criterion | Result | Status |
|---|---|---|
| Overlay contact sheet: every visible entity boxed correctly, 50/50 frames | `reports/run1/overlay_sheet.png` (50 frames, levels 10000–10004; full-res copies in `runs/overlay/`). I checked a sample at full resolution: boxes, velocity arrows, clouds and occlusion all line up. **Needs your review.** | ⏳ Brad |
| Velocities: pos(t+1) − pos(t) matches the export, 99%, 1,000 steps | Entities: **99.98%** (17,921/17,924; the 3 misses are killed enemies being erased). Ship, away from the edges: **100%** displacement and **100%** momentum rule (2,632/2,632 frames). At the edges the engine scales the velocity by the unblocked sub-step fraction (1,321 frames); documented, not an export bug. `reports/run1/export_check.json` | ✅ |
| Serializer unit test: no banned derived fields | `tests/test_serialize.py`: every line after the preamble must match the raw field grammar, with no threat/collision/distance/safe/… words, and no occluded entities | ✅ |
| Latency/throughput report and decision rule | Laptop numbers below. **The A40/Kev 9B benchmark needs a pod. I also propose changing the rule** (see "Throughput"). | ⏳ pod |
| Median prompt length vs Pac-Man | **438 tokens** on random-play states, of which the fixed preamble is 297. 526 in the model's own play (more enemies alive). | ✅ (Pac-Man comparison in the final report) |
| Single-copy switching: variants match, VRAM fits, switch < 1 s | Kev 0.8B on the laptop: **restore exact (max \|dp\| 0.0)**, switch time **< 1 ms**, peak VRAM 4.7 GB. Edit vs hook: fp32 **argmax agreement 1.00** (max \|dp\| 0.013, with the edit moving outputs by 0.99); bf16 0.91 on this deliberately extreme direction. **9B VRAM on the A40 needs a pod.** | ◐ |
| Full loop end to end on the laptop | Game server (py3.10) → ZeroMQ → Kev 0.8B (py3.12): 16 episodes, **21 decisions/s end to end**. Zero-shot score 0.38, 62 steps (worse than random: 0.97 / 83) | ✅ |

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
4. **Cost forecast impact.** At about 10 decisions/s for 9B, Phase 7's ~20 conditions × 200 levels × ~300 decisions would take ~30 h (~$18), not the 12 h (~$7) in §1.1. Run 2 would go from ~$38 to ~$50. Ways to keep it down:
   - fewer levels per condition (pre-registered);
   - action repeat k = 2, which halves decisions;
   - same-state metrics, which are batch-scored and cheap.
   I'll fold this into §1.1 once the A40 numbers are real.

## Differences from the plan

- **Velocities at 2 decimals.** At 1 decimal, a bolt's extrapolated position could drift by up to 0.5 units over 10 steps, comparable to the 0.8 hitbox. Positions stay at 1 decimal.
- **Fixed sizes move into the preamble.** `w`/`h` is printed only for turrets and the finish line; every other type has a fixed size. Your own shots are listed last, at most 4. Both cut tokens.
- **`sc_meta` replaces the level seed with the export candidate count.** A float32 can't hold a 31-bit seed exactly, and the seed is already in the standard `level_seed` info.
- **Occlusion threshold is 80% box coverage.** At 50%, half-visible ships at a cloud's edge were flagged.
- **Kev's training needs `--max_state 1024`.** Its default state limit is 384 tokens; ours are p90 568, max 824.
- **The single-copy check uses the mean residual direction.** A random direction barely changed the outputs (0.024), so it couldn't test the equivalence; the mean direction changes them by 0.98.
- **The edit vs hook gap in bf16 grows with \|h·v\|.** Gate 8 will validate edits in fp32 and report bf16 separately.

## Needs Brad

1. **Review `reports/run1/overlay_sheet.png`** (Gate 1 criterion 1).
2. **Play the human baseline** (Gate 0): `python -m game.record_human --player p1 --episodes 10`, or `python -m web.app --player p1` with the gamepad.
3. **Approve a pod for the Gate 1 benchmark:**
   - RunPod **A40 48 GB, secure cloud, $0.59/hr** (live catalog read: MEDIUM stock in CA-MTL-1 and EU-SE-1). Account balance: $148.32.
   - Plan: setup (~20 min), Kev 0.8B + Kev 9B benchmarks, and the 9B switching/VRAM check. About 1.5 h ≈ **$0.90**, then stop the pod.
   - Run 1 training later can use the same pod type.
4. **Approve the throughput rule change** in finding 1 (≥ 8 decisions/s for Kev 9B with the prefix cache).
