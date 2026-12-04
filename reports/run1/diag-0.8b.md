# Kev 0.8B (DAgger 3 rel): where the points go — diagnosis, 2026-12-04

Not a gate. This is a read-only analysis of existing eval data, run on the laptop at $0.

- Code: `eval/diagnose_survival.py`.
- Numbers: `reports/run1/diag-0.8b.json`.

## Inputs

| Data | File |
|---|---|
| Model on held-out levels 10000–10099 (11.39, 68% of the oracle) | `runs/dagger3rel/bc_heldout.parquet` |
| Model on training levels 0–99 | `runs/dagger3rel/bc_trainlv.parquet` |
| Oracle on the same held-out levels (k = 2) | `runs/run1/oracle_k2.parquet` |
| Oracle search values at every state the model visited on levels 0–99 | `runs/dagger3rel/label_eval_trainlv.parquet` |

## Findings

### 1. The gap is almost entirely deaths, not kills

The model trails the oracle by 5.38 points per level. Of that, **5.21 comes from the 40 levels where the model dies and the oracle finishes**. On the 58 levels both finish, the model scores within 0.28 points: kills 6.41 vs 6.90.

| Held-out, 100 levels | Model | Oracle |
|---|---|---|
| Mean score | 11.39 | 16.77 |
| Kills per level | 5.49 | 6.97 |
| Finish bonus (10 × finish rate) | 5.9 | 9.8 |
| Finished | 59 | 98 |

### 2. How the model dies

Held-out, 41 deaths, no timeouts:

| Cause | Deaths |
|---|---|
| Enemy bolts (16 flyer bolts, 7 turret bolts) | **23** |
| Ramming an enemy ship (12 flyer, 2 fast flyer) | **14** |
| Meteors | 4 |

- Training levels look the same: 21 bolt deaths, 15 rams, 2 meteors.
- Deaths cluster mid-level: median step 302, 25 of 41 between steps 250 and 500. Only 2 of 41 come after step 500.

### 3. Bolt deaths are avoidable

- In every bolt death, a bolt-safe hold existed at some decision in the last 4 (8 game steps). The model took one in **none** of them.
- The threat label (bolt hits within 8 steps) fired in those last 4 decisions in 75% of flyer-bolt deaths and 29% of turret-bolt deaths.
  - Many fatal turret bolts are fired at short range, inside the last decision or two. Earlier positioning is the only defence against those.
- Bolts hidden behind clouds explain only 2 of the 23.

### 4. Rams are invisible to our fear labels and the training weights

- The `bolt_threat` and `safe_hold` labels cover bolts only. A flyer on a collision course is never labelled as a threat.
- DAgger 3's "threat ×3" oversampling therefore never upweighted these states, though they cause a third of all deaths.

### 5. Oracle values at the model's own states (levels 0–99, 21,195 states)

- **834 "fatal" choices** (8.3 per level): the oracle's search values the model's action more than 25 below the best action. The search's death penalty is 50.
- **77% of the fatal choices and 78% of the regret are in states with no bolt threat, meteor ahead or enemy aligned.** These are ordinary-looking states where something is on a collision course further out, or the model drifts into a bad position.
- On fatal choices the oracle mostly wanted to **fire** where the model moved: 452 of 834.
  - The most likely reading is shooting down a flyer that is about to ram, consistent with finding 4. Not verified state by state.
- Firing when an enemy is lined up with no bolt threat: model 42.8%, oracle 42.4%. Aggression is calibrated; the problem is defence.
- Plain agreement with the oracle's argmax is 49%. That is not a useful measure here: many states have near-tied values.

## What this suggests for the next 0.8B round (interpretation)

1. **Weight training states by how much the choice matters** (oracle value spread, or the regret of the model's own action), not by the bolt-threat label.
   - That covers rams and slow-developing dangers, which the current ×3 weighting misses.
   - The data needed is already produced by every DAgger relabelling, at no extra cost.
2. **Run DAgger round 4 with that weighting.** Our model's states at 68% are different from its states at 41%, so relabelling them is still informative.
3. **Previous-frame input is not needed.** Every object's velocity is already in the prompt.
4. **Kills are near the oracle's.** Gains will come from survival, worth up to about 5 points a level if all avoidable deaths went.

## Batched play (built the same day)

`harness/run_games.py --levels A:B --parallel N` plays N levels at once, one 1-env game server per slot, scoring all live states in one batch.

**Measured on 16 held-out levels, Kev 0.8B, laptop:**

| | Sequential | `--parallel 8` |
|---|---|---|
| Decisions per second | 24.1 | 23.6 |

- **No speedup.** Scoring is already GPU-bound at batch 1: 37 ms per state at batch 1, 41 ms at batch 8 (eager DeltaNet path).
- 13 of 16 levels came out identical to sequential play. The other 3 diverged after 29–69 decisions, through batch-padding noise flipping a near-tie.
- For Kev 9B on the A40, the arithmetic is the same: about 430 new tokens per state after the cached preamble, about 7.7 TFLOP per state, close to compute-bound. Expect at most a modest gain there. **My earlier "several times faster" estimate was wrong.**
- **Nimble play will be about 2.5× slower per decision than Kev 9B.** NimbleScorer has no prefix cache and runs the full ~1,070 tokens per state, against Kev's ~430.
  - That roughly doubles the post-training eval, from about 1.5 h to about 3 h, ≈ +$1.
  - Caching the shared system prompt and preamble in NimbleScorer is the real speed lever for Nimble.
