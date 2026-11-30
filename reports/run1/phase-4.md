# Phase 4 report: behaviour cloning, Kev 0.8B (Run 1)

Date: 2026-11-30. A40 (secure, $0.59/hr) for training and evaluation. Oracle data and diagnostics ran on the laptop.
**Gate 4: FAIL.** The model learned part of the oracle's policy, but in play it barely beats zero-shot.

## Gate 4

| Criterion | Result | Status |
|---|---|---|
| ≥ 70% of the oracle's mean score on held-out levels (≥ 11.7) | **1.12 ± 0.19** (6.7% of the oracle's 16.77). Zero-shot 0.83, random 0.46. | ❌ |
| Split: evasion-when-threatened ≥ 0.6, when-near ≤ 0.4 | **0.089** threatened (zero-shot 0.00) · 0.128 near (only 47 near states) | ❌ |
| Generalisation reported (train-level vs held-out score gap) | Training levels 0–99: **0.71 ± 0.14**; held-out: 1.12. No gap: both are poor. | ✅ reported |
| Run 1 only: capacity or data? | **Capacity / optimisation, not data.** Training-level play is as bad as held-out (the plan's own test), and the model underfits its own training distribution (below). | ✅ reported |

## Play (100 levels each, one episode per level, k = 2, greedy)

| | Oracle | **BC Kev 0.8B, held-out** | **BC, training levels** | Zero-shot (held-out) |
|---|---|---|---|---|
| Mean score | 16.77 | **1.12** | 0.71 | 0.83 |
| Steps / finish | 501 / 98% | 90 / 0% | 85 / 0% | 74 / 0% |
| Evasion when threatened | 0.87 | 0.09 | 0.11 | 0.00 |
| Bolt deaths per 1,000 steps | 0.0 | 8.5 | 8.8 | 11.0 |
| Fire-right share of actions | 53% | **93%** | | 58% |

The model mostly fires right. It now sometimes moves (the base model never did) and survives slightly longer, but it dies to the first bolt it doesn't dodge.

## Diagnosis: the model underfits

On 600 dev states (whole levels 475–499, never trained on), with the oracle's argmax as the label:

| | Base Kev 0.8B | BC Kev 0.8B |
|---|---|---|
| Argmax = oracle's choice | 0.47 | **0.62** |
| In threat states | **0.00** | 0.55 |
| Cross-entropy vs soft target | 2.65 | **1.91** |
| Floor (target entropy) | 1.26 | 1.26 |

- **It learned something.** Threat-state accuracy went from 0 to 0.55.
- **It is far from the oracle.** The cross-entropy is 0.65 nats above the floor.
- **The training loss flattened:** 2.09 over steps 0–1k, 1.95 at 5k, 1.89 at 10k (one-cycle LR schedule, so the late plateau is partly the decay).
- **In play, small per-step error compounds.** 62% agreement on oracle states doesn't keep the ship alive, and its own states drift from the oracle's (93% fire-right).

**Interpretation (not proven).** The task needs real arithmetic on raw numbers: extrapolating each bolt's position from (x, y, vx, vy) against the ship's box. A 0.8B model with a rank-16 adapter at lr 5e-5 for 2 epochs didn't get there.
- Pac-Man reached 99% of its oracle with 31k states, but its "threat" was visible maze adjacency, not velocity geometry.
- This fits capacity (Run 2's 9B is the test), optimisation (a higher lr, more epochs, a larger rank), or both. The data looks fine: categories are balanced and every label was checked against the simulator at Gate 2.

## What was done

1. **Oracle data on training levels 0–499, k = 2 (CPU, 23 min):**
   - **Pure pass:** 125,471 decisions, score 16.93, 97.6% finished.
   - **Exploration pass (`--eps 0.1`):** 113,139 decisions, 11,370 random executed moves, every state labelled by the oracle.
   - **New option:** `oracle/rollout_oracle.py --eps` (an eps = 0 run is unchanged; separate RNG stream).
2. **Dataset (`train/build_bc.py`, card `runs/run1/bc/card.json`):** 40,000 training records from 475 levels; dev 2,000 from levels 475–499.
   - **Quotas:** threat 8,000 (3,590 unique, 2.2× duplication), near 10,000, other bolt 8,000, calm 14,000. Exploration rows are 4.9%.
   - **Text** is exactly the play-time request (`serialize` plus `schema.request`).
   - **Target** = 0.5 × oracle softmax + 0.5 × one-hot(oracle choice). The softmax alone splits mass evenly over exactly tied actions, so its argmax would drop the oracle's tie-break.
3. **Training (`train/train_kev.py`, flags from the config):**
   - **Command:** `kev.train --data … --base Qwen/Qwen3.5-0.8B-Base --base_revision dc7cdfe2… --init_from jaredpalmer/kev-0.8b --epochs 2 --lr 5e-5 --batch 8 --accum 1 --lora 16 --max_state 1024 --dtype bf16 --seed 0`.
   - **Result:** 10,000 steps, 80,000 records, 2.93 h, 0.132 s/record, rc 0.
   - **Warm start:** 372 LoRA tensors plus the pointer head.
4. **Merge (`train/merge.py`):** fp32 fold, one rounding to bf16, Kev's own full-weight layout (`weights="full"`). Loads through `kev.checkpoint` with nothing to merge.
   - **Location:** `checkpoints/run1/kev0.8b-starpilot`.
   - **weights_sha256:** `merge_report.json`, plus the tensor fingerprint (`scripts/tensor_fingerprint.py`, ported from Pac-Man).
   - **Parity vs the unmerged fp32 adapter (256 dev states):** max |Δp| 0.011, argmax agreement 1.00.
   - **Adapter kept** at `runs/run1/bc-kev0.8b`.
5. **Evaluation:** `run_games --run <merged> --levels …`, held-out and training levels in parallel, 17.9 decisions/s each.

## Differences from the plan and the READMEs

- **Plan says 1 epoch; I ran 2,** following Kev's own recipe (two epochs).
- **lr 5e-5:** the top of the plan's 2e-5–5e-5 range, because the domain is new.
- **`--max_state 1024`:** Kev's default is 384; our states plus question run 447–897 tokens. Kev's README validates 8,192.
- **Soft targets** use Kev's native `target` field. Its README documents only `label`; `kev/data.py` supports `target` and only permutes options for those questions (no "none" or distractor insertion).
- **Human data** was not mixed in (optional in the plan).

## Cost (RunPod billing read, 2026-11-30)

| | GPU h | $ |
|---|---|---|
| §1.1 estimate, Run 1 Phase 4 | 3 | ≈ 1.80 |
| **Actual:** pod `ze9yp04ny1h61s` (setup, training, idle, merge, eval) | ≈ 5.1 | **3.07** (GPU 2.99 + disk 0.08) |
| **Actual:** pod `9ovynveprbx6ir` (faulty host, ~10 min crash loop; disk) | ≈ 0.2 | ≈ 0.21 of its 0.59 today |
| **Phase 4 total** | ≈ 5.3 | **≈ 3.30** |

- **Why over:** training ran 2.9 h (long states, 2 epochs); setup was redone on a new pod after the first host's GPU failed ("GPU requires reset"); and **1.6 h idle (≈ $0.95)** because my completion check (`pgrep -f` over SSH) matched its own command line and never fired. Completion is now detected by a marker file.
- **Project to date:** ≈ $3.65 (Gate 1 ≈ $0.38 + Phase 4). Balance $136.40.
- **Re-forecast:** §1.1's Run 2 Phase 4 (8 h ≈ $4.70, one epoch of 9B) still looks right: per record roughly 6× the 0.8B cost, so about 9 h ≈ $5.30. The total stays ≈ $100 with the Phase 7 levers.

## Pods

- `ze9yp04ny1h61s` (starchaser-run1-bc): **stopped**. It has the envs, Kev 0.8B, the adapter and the merged checkpoint (also copied to the laptop).
- `9ovynveprbx6ir` (starchaser-gate1): **stopped**, on a faulty host. Its disk duplicates the new pod's. **Recommend terminating it** (needs your OK).

## Options for Brad (Gate 4 failed; Run 1's rule says Run 2 can go ahead with your OK)

1. **Go to Run 2 (Kev 9B BC) now:** the plan's path and the real capacity test, ≈ 9 h ≈ $5.30.
   - **Risk:** if 9B also underfits, ≈ $5 is spent learning that, but it is the decisive experiment either way.
2. **One cheap 0.8B retune first:** lr 1e-4 (Kev's from-scratch 0.8B rate), 4 epochs, rank 32, ≈ 6 h ≈ $3.50.
   - **Upside:** separates optimisation from capacity before paying for 9B.
   - **Downside:** it delays the headline, and Run 1 exists only to shake out the pipeline, which it has done.
3. **Both in parallel on two pods:** ≈ $9 total, same wall-clock as option 1.

**My recommendation: option 1.** The pipeline (data → train → merge → eval) is proven end to end, and the plan's Run 1 rule says to continue. The 9B run answers the capacity question directly, and its cost is the same as §1.1 assumed. If 9B also fails on training levels, the next lever is the data and representation (for example, DAgger rounds on the model's own states), not more 0.8B tuning.
