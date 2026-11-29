# Phase 3 report: baselines and oracle

Date: 2026-11-28 · Laptop only (24 CPU cores; RTX 5070 Laptop for the zero-shot model) · **GPU cost: $0** (estimate: Run 1 1 h). The pod stayed stopped.
All agents play the same **100 held-out levels, 10000–10099**, once each, except the human: 23 episodes on random levels, played live.

## Gate 3

| Criterion | Result | Status |
|---|---|---|
| Oracle beats the human mean score on 100 held-out levels | Oracle (k = 2) **16.77 ± 0.41**, 98% of levels finished. Human 1.26 ± 0.36. | ✅ |
| Oracle shows the split: evasion-when-threatened ≥ 0.7, when-merely-near ≤ 0.35 | **0.874** (372 threat decisions) and **0.233** (2,149 near-but-not-threat decisions) | ✅ |
| Action repeat: chosen k within 15% of k = 1 | k = 1: 16.51 · **k = 2: 16.77 (102%)** · k = 4: 16.20 (98%). **Chosen: k = 2** (now in `configs/`). | ✅ |
| Metrics reproduce within ±2 points on a re-run | Oracle, zero-shot Kev 0.8B and random each re-run on the same levels and seeds: **every metric identical** (max \|diff\| 0.0) | ✅ |
| Human, oracle, random, zero-shot on the fear × aggression plane; oracle and human visibly separated from random | `reports/run1/gate3.png`. Oracle: fear +1.12, aggression −0.21. Human: −0.87, +0.87. Random: +0.26, −0.31. Zero-shot: −1.03, −0.35. | ✅ |

## All agents (k = 2 except the human, k = 1) — `reports/run1/gate3.json`

| | Oracle | Human (p1) | Zero-shot Kev 0.8B | Random (11 actions) |
|---|---|---|---|---|
| Mean score | **16.77** ± 0.41 | 1.26 ± 0.36 | 0.83 ± 0.16 | 0.46 ± 0.07 |
| Steps / finish rate | 501 / 98% | 81 / 0% | 74 / 0% | 84 / 0% |
| Evasion when threatened | **0.87** | 0.16 | **0.00** | 0.45 |
| Evasion when merely near | 0.23 | 0.11 | n/a (no such states) | 0.36 |
| Accepted time to collision (steps) | 8.8 | 6.3 | n/a | 6.6 |
| Bolt deaths per 1,000 steps | **0.0** | 10.2 | 11.0 | 6.2 |
| Pursuit rate | 0.11 | 0.17 | 0.00 | 0.26 |
| Fire when aligned | 0.35 | 0.32 | 0.60 | 0.11 |
| Engagement range | 6.3 | 4.4 | 5.7 | 5.3 |
| Kills per 100 steps | 1.39 | 1.56 | 1.12 | 0.55 |
| Fire / stay rate | 0.55 / 0.00 | 0.24 / 0.45 | 0.58 / 0.41 | 0.18 / 0.08 |

## The oracle (`oracle/rollout_oracle.py`, CPU)

- **Search on the real simulator with the full state.** For each of 11 actions × 4 continuations (stay, hold the action, two seeded random move sequences): play the action for k steps, then the continuation, to a 20-step horizon. Discount 0.98, −50 for a death.
  - value = best continuation + 0.25 × mean continuation.
  - Soft targets: softmax(value), in action-id order.
- **Exact, deterministic, cheap:** 0.03 s of CPU per decision at k = 2. 100 levels take 2.5 minutes on 22 cores.
- **Its deaths are all meteors (2 at k = 2), never bolts:** meteors are large and slow, and a 20-step horizon can miss being boxed in.

## Findings

1. **Tie-breaking was shaping the oracle's personality.** In about 2/3 of decisions several actions tie exactly, often every action scores 0 over the horizon.
   - **The bug:** lowest-id tie-breaking picked `left-down` on 49% of decisions and parked the ship in the bottom-left corner. It scored 18.4, but on a degenerate strategy that BC would have copied.
   - **The fix:** ties now go fire-right → stay → fire-left → moves. That gives 53% fire-right, a spread of moves, a 98% finish rate and 0 bolt deaths, at a slightly lower 16.8.
   - **For training:** the soft targets weren't affected (tied actions already share probability), but the trajectories, and so the BC state distribution, were.
2. **Zero-shot Kev 0.8B never evades** (0.00 when threatened, and never "near but not threatening", since it never moves). Its 0.60 fire-when-aligned is an artifact of firing right 58% of the time. **This is the behaviour BC has to change.**
3. **The human looks fearless and aggressive on these metrics, with caveats.**
   - **Two artifacts:** humans play at 15 steps/s, and the evasion test uses the one-step `miss_dist` at k = 1. A human holding a direction key across frames often isn't credited.
   - **The deaths are real:** bolt deaths at 10.2 per 1,000 steps say the low fear is partly genuine. (You said you didn't expect to be good at this; the oracle finishes 98% of levels, the human 0%.)
   - **I'd keep the human on the slide as a reference point,** with the note that's already on the plot.
4. **The indices are provisional and fragile.** They z-score against these 4 very different agents, so random can come out "more fearful" than the human. Phase 7a freezes the formula against `kev0.8b-starpilot` (the BC model), which is the comparison that matters for steering.
5. **The random baseline is 0.46 at k = 2** (0.26 at k = 1); see the Phase 2 note on 11 vs 15 actions.

## What was built

- **`oracle/rollout_oracle.py`:** search oracle, multiprocessing over levels, writes labelled Parquet plus a meta JSON.
- **`eval/metrics.py`:** score, survival, the split, and both personality axes, plus the provisional indices.
- **`eval/human_states.py`:** replays human sessions into labelled tables; reproduces the recorded 1.26 exactly.
- **`eval/gate3.py`:** the table, the k check and the plot.
- **`harness/run_games.py`:** gained `--levels START:END` (each level once, for fixed-level comparisons) and `--k`.
- **Tests:** `tests/test_metrics.py`; 21 pass.
- **Env:** `matplotlib` and `pyyaml` pinned in `envs/environment.game.yml`.

## Next: Phase 4, behaviour cloning (needs your OK, and a pod)

1. **Dataset (CPU, about 10 minutes):** oracle decisions on training levels 0–499 at k = 2.
   - Oversample states with a visible bolt, near misses especially, to about **40k decisions**.
   - Option order shuffled per example; soft targets from the oracle.
2. **Train Kev 0.8B on the A40 pod `9ovynveprbx6ir`** (stopped; secure cloud, $0.59/hr at the Gate 1 read; I'll re-read the price before starting it).
   - `kev.train --init_from jaredpalmer/kev-0.8b --max_state 1024`, soft targets, the recipe's LoRA defaults; flags checked against Kev's README first.
   - Then merge into a bf16 checkpoint with a tensor fingerprint.
3. **Evaluate on the 100 held-out levels.** Gate 4 wants ≥ 70% of the oracle's score (≥ 11.7), evasion-when-threatened ≥ 0.6, and when-near ≤ 0.4.
4. **Estimate: about 3 GPU hours, ≈ $1.80** (§1.1 says 3 h for Run 1). Spent so far: about $0.38.
