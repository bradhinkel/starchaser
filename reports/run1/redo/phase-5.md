# Run 1 redo · Phase 5: activation dataset and counterfactual pairs (Kev 0.8B DAgger round 5)

Date: 2026-12-06. The model is `checkpoints/dagger5/kev0.8b-starpilot-dagger5` (weights sha256 `a31795d0…`), accepted at round 5's Gate 4. The comparison model is base Kev 0.8B (`jaredpalmer/kev-0.8b`, HF revision `bf75a6a8…`).
- Pre-registration: `tests/causal_tests.yaml` Amendment 3 (`ccff158`), committed before any of this work.
- Code: commit `4ac4c41`.

**Gate 5 passes on every criterion:**

| Criterion | Result | Status |
|---|---|---|
| Pairs built to target | 11,500 pairs (23,000 twins) | ✅ |
| Diff check (each twin differs from its source only in the intended fields, in the state and in the text) | 100%, 0 failures | ✅ |
| Label check (the recomputed concept is on in twin 0 and off in twin 1) | 100%, 0 failures | ✅ |
| In-play range check (every moved bolt or ship keeps a speed and heading seen in real play) | 100%, 0 failures | ✅ |
| Residuals cached for both models | 20,000 real states + 23,000 twins, 20 of 24 layers, 13 token positions, fp16, 47 GB | ✅ |
| Cache faithful to the plain scorer (64 items per file) | Argmax agreement 1.0 on all five files; max \|Δp\| ≤ 0.005 | ✅ |

## What changed from the first Phase 5

1. **The fear concept is now any collision course** (`collision_threat_8`), per Amendment 3. Every fear pair is labelled with it.
   - The "off" twin must be clear of **every** visible lethal object (bolts, enemy ships and meteors) for the first 8 steps, not just of other bolts.
2. **Two new pair kinds** (`interp/pairs.py --scope collision`):
   - **Ram:** one enemy ship's heading is changed, keeping its speed: on a collision course within 8 steps vs passing by for 40 steps.
   - **Meteor:** one meteor's height is changed (meteors fly straight left at a fixed speed): on course vs clear.
3. **Source states are round 5's own games:** its Gate 4 runs on held-out levels 10000–10099 and training levels 0–99, 48,268 states. About half of every pair kind is from held-out levels.
4. **Real states keep every concept-on state:** every bolt threat, enemy lined up or collision course. When the only threat is a ship or meteor, the "focus" position is that object's line (374 states).
5. **The cache ran on the laptop (RTX 5070), not the A40.** The pod's host had no free GPU ("not enough free GPUs on the host machine"). Phases 6–8 run on the laptop too, so analysis and steering now use the same hardware.

## Pairs (`runs/phase5r5/pairs.parquet`, card `reports/run1/redo/phase5_pairs.json`)

| Kind | Pairs | From held-out levels | What changes |
|---|---|---|---|
| Trajectory (bolt) | 4,000 | 2,002 | one bolt's heading; mean change 17.5° |
| Lateral (bolt) | 1,500 | 758 | one bolt moved sideways off its path |
| Distance (bolt) | 1,500 | 770 | one bolt along its own line: hits within 7 steps (mean distance 4.0) vs after step 11 (10.8) |
| **Ram (new)** | 1,500 | 699 | one enemy ship's heading; mean change 21.6° |
| **Meteor (new)** | 1,000 | 500 | one meteor's height; mean shift between twins 2.8 units |
| Aggression | 2,000 | 1,028 | one enemy ship's height: lined up with the ship or 1.4–2.0 units off; no collision course in either twin |

**Balance over all twins:** collision course 0.413, bolt threat 0.304, enemy lined up 0.233.

## Real states (`runs/phase5r5/steps.parquet`)

- 20,000 states, 9,904 of them from held-out levels.
- Shares: collision course 11.9%, bolt threat 10.1%, enemy lined up 33.8%, bolt within 3 units 6.9%.
- Focus position: the ship line in 10,653 states, a bolt in 8,973, and a ship or meteor in 374.

## Layer sweep (5,000 items, all 24 layers; `reports/run1/redo/phase5_layers.json`)

| Probe | Best layer | Held-out AUROC |
|---|---|---|
| Bolt threat, focus line | 10 | 0.997 |
| Bolt threat, decide token | 19 | 0.990 |
| **Collision course, focus line** | 10 | **0.994** |
| **Collision course, decide token** | 16 | **0.981** |
| Enemy lined up, decide token | 14 | 0.957 |
| Enemy lined up, fire-right option | 12 | 0.968 |

- **Kept layers:** 0, 2, 4, 6, and 8–23 (20 of 24). That is two more than the first run, because the collision probe peaks deeper (layer 16).
- The first run's fear edit was at layer 13, which is kept.
- These are selection aids, not Phase 6 results.

## Provenance and time

| Item | Value |
|---|---|
| Pair builder | `python -m interp.pairs --src runs/dagger5/bc_heldout.parquet --src runs/dagger5/bc_trainlv.parquet --coords rel --scope collision --out runs/phase5r5/pairs --ram 1500 --meteor 1000` (seed 0; other targets at their defaults) |
| Step selection | `python -m interp.cache select … --n 20000 --out runs/phase5r5` (seed 0) |
| Cache | `runs/phase5r5/run_cache.sh` (the laptop copy of `scripts/pod_phase5.sh`) |
| Wall time | Sweep about 10 min, full caches about 62 min (laptop) |
| Location | `runs/phase5r5/` on the laptop. The 47 GB cache is not committed; the cards are in `reports/run1/redo/` |

## Cost

| | Estimate | Actual |
|---|---|---|
| Phase 5 | ≈ $1–1.50 on the kept A40 | **$0**. The pod could not start (host capacity), so everything ran on the laptop in about 1.3 h |

- **Project spend:** about $106 of the $130 ceiling, unchanged.
- Pod `os1vtslye4z1bd` is still stopped and kept; its disk storage is still billing.

## Surprises

1. **The A40 host had no free GPU again,** as with the earlier pod. The laptop ran the cache about as fast as the A40 run's GPU time last round.
2. **Collision course is as readable as bolt threat** (0.994 vs 0.997 at layer 10). Rams and meteors fold into the same early representation.
3. **Real states hold more threats than in the first run** (bolt threat 10.1% against 3.7%). Round 5 holds a home position in the middle of the screen, which puts it in more bolt lines (its bolt deaths rose from 13 to 16).

## Next: Phase 6 (after Brad's approval)

- Fable finds the fear (collision-course) and aggression directions on this cache.
- Pending your decision on the proposed additions:
  - an "aim" (this shot will hit) direction;
  - a death diagnostic: missed threat or bad escape;
  - possibly a "safe move" direction;
  - the overlap between all the directions;
  - a later staged dial search for "longest play" and "highest score" presets.
- Before Phase 6: the Phase 6 analysis tools hard-code `runs/phase5/`, so they need a cache-path option.

## Decision (Brad, 2026-12-06)

- **Gate 5 accepted.** Phase 6 runs on the round 5 cache, with Fable as analyst (brief: `reports/run1/redo/phase-6-brief.md`).
- **Phase 6 additions approved** (reported, not gating): an aim direction; a death diagnostic on round 5's 40 lost games; a safe-move direction if the diagnostic points to bad escapes; the overlap and cross-steering matrices; and a dose-response for every frozen direction.
- **Preset search approved for after Gate 7:** a staged search over the steering dials for the longest-surviving and highest-scoring settings. Its selection rule is pre-registered in Amendment 4 before any search game, and final presets are confirmed on fresh held-out levels 10300–10499.
- Before the brief, the collision-scope metrics were implemented (`evasion_collision` 0.833 and `evasion_collision_near` 0.552 for round 5 on held-out levels; the bolt-only numbers reproduce Gate 4 exactly), and the Phase 6 tools now take the run from `SC_CONFIG` / `SC_P5` / `SC_P6` (commit `c9134ad`).
