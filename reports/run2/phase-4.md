# Phase 4 report: behaviour cloning, Kev 9B (Run 2)

Date: 2026-11-30. A40 (secure, EU-SE-1, $0.59/hr) for training, merge, evaluation and the dev diagnostic. Same dataset as Run 1 (`runs/run1/bc`, 40,000 records).
**Gate 4: FAIL.** Kev 9B behaves the same as Kev 0.8B, in play and on dev. **Model size is not the bottleneck**, which corrects Run 1's "capacity / optimisation" reading.

## Gate 4

| Criterion | Result | Status |
|---|---|---|
| ≥ 70% of the oracle's mean score on held-out levels (≥ 11.7) | **1.02 ± 0.18** (6.1% of the oracle's 16.77). Run 1 (0.8B) 1.12, zero-shot 0.83, random 0.46. | ❌ |
| Split: evasion-when-threatened ≥ 0.6, when-near ≤ 0.4 | **0.055** threatened · 0.36 near (only 22 near states) | ❌ |
| Generalisation reported (training-level vs held-out score gap) | Training levels 0–99: **0.67 ± 0.12**; held-out: 1.02. No gap: both are poor. | ✅ reported |

## Kev 9B vs Kev 0.8B (same data, same recipe apart from size)

| | Oracle | 0.8B (Run 1) | **9B (Run 2)** |
|---|---|---|---|
| Held-out mean score | 16.77 | 1.12 | **1.02** |
| Training-level mean score | | 0.71 | **0.67** |
| Steps / finish | 501 / 98% | 90 / 0% | **82 / 0%** |
| Evasion when threatened (held-out) | 0.87 | 0.089 | **0.055** |
| Bolt deaths per 1,000 steps | 0.0 | 8.5 | **10.2** |
| Fire-right share of actions in play | 53% | 93% | **96%** |
| Dev argmax = oracle (600 states) | | 0.62 | **0.625** |
| Dev threat-state accuracy | | 0.55 | **0.545** |
| Dev cross-entropy (floor 1.26) | | 1.91 | **1.909** |
| Training loss, first / middle / last 10% of steps | | 2.09 / 1.95 / 1.89 | **2.13 / 1.94 / 1.88** |
| Base model dev accuracy (before training) | | 0.47 | 0.10 |

- **Same result at 11× the size.** The two models land on the same dev accuracy, cross-entropy and loss curve to within 0.01, and they play the same way.
- **Training clearly did something.** Base Kev 9B gets 10% of dev states right; after training it gets 62.5%.
- **The ceiling is in the data or the setup, not the model.** A 0.8B and a 9B model converge on the same cross-entropy, 0.65 nats above the target entropy. The most likely reason is that much of the target can't be predicted from the text the model sees.

## Where play goes wrong (training levels 0–99, model vs oracle on identical states)

On training levels the model starts in exactly the oracle's state. I compared the two step by step until their states differed:

- **Before the split:** the model agreed on all 1,776 decisions. All of them were fire-right; the oracle's opening is a run of fire-right.
- **At the split:** on all 100 levels, the first disagreement is the oracle moving (`left`, `up`, `left-up`, …) while the model fires right. The median split is at step 30.
- **No bolt is visible at any of those 100 split points.** The oracle's first move comes in a calm state, before any visible threat. The 0.8B model gives the identical picture.
- **Afterwards:** the model keeps firing right, meets bolts late (median time-to-contact 4 steps when threatened), and dies around step 82.

**Interpretation (two hypotheses, not yet separated):**
1. **The oracle's move timing isn't visible in the input.** The oracle searches the real simulator, so it can react to what is about to appear (spawns, scrolling terrain, bolts not yet fired). From the visible state, "move now" and "fire-right" look the same, so the model learns the average: fire-right. This would explain the shared cross-entropy ceiling, and calm-state accuracy is 0.68 at both sizes.
2. **Distribution shift (compounding error).** Because the model never moves early, it reaches states the oracle's data rarely contains: a bolt 4 steps away with the ship in the wrong place. Its 0.55 threat accuracy on the oracle's states doesn't carry over to its own (0.055 evasion in play).

Both point to the data, not the model. Gate 4's own rule says that if the split is missing, stop and fix the data.

## What was done

1. **Training:** `kev.train --data runs/run1/bc/train.jsonl --base Qwen/Qwen3.5-9B-Base --base_revision 68c46c4b… --init_from jaredpalmer/kev-9b --epochs 1 --lr 5e-5 --batch 4 --accum 2 --lora 16 --max_state 1024 --dtype bf16 --weights_dtype bf16 --checkpointing 1 --seed 0`.
   - **Result:** 5,000 optimizer steps, 40,000 records, 0 truncated, 8.2 h (0.736 s/record), rc 0.
   - Peak memory about 21–29 GB.
2. **Merge (`train/merge.py`):** fp32 fold, then bf16 full-weight checkpoint `checkpoints/run2/kev9b-starpilot` (15 GB, on the pod volume).
   - **weights_sha256:** `ed978fdadf55…` (`merge_report_kev9b-starpilot.json`).
   - **Parity vs the unmerged adapter (256 dev states):** max |Δp| 0.0063, argmax agreement 1.00.
   - **Adapter** copied to the laptop at `runs/run2/bc-kev9b` (195 MB).
3. **Evaluation:** held-out 10000–10099 and training levels 0–99 in parallel, k = 2, greedy, 5.4 decisions/s each. Parquets in `runs/run2/`; metadata in this folder.
4. **Dev diagnostic:** `devacc9b.txt` in this folder (same script as Run 1, 9B checkpoints).

## Differences from the plan and the READMEs

- **Frozen backbone in bf16** (`--weights_dtype bf16`), so a 9B LoRA run fits on an A40. The adapter and head train in fp32. The merge folds in fp32 and rounds once.
- **One epoch** (the plan's figure; Run 1 used two). Run 1's loss had already flattened by the end of its first epoch.
- **Gradient checkpointing on, batch 4 × accum 2:** same effective batch of 8 as Run 1.
- **Otherwise as Run 1:** lr 5e-5, `--max_state 1024`, soft targets through Kev's `target` field.

## Cost (RunPod billing read, 2026-11-30)

| | GPU h | $ |
|---|---|---|
| §1.1 estimate, Run 2 Phase 4 | 8 | ≈ 4.70 |
| **Actual:** pod `7gdk0di5otit53` (setup and 9B download 1.1 h, training 8.2 h, merge, evaluation, dev diagnostic) | 9.9 (pod uptime) | **5.43 billed so far** (GPU 5.26 + disk 0.16). 9.9 h × $0.59 ≈ $5.85 GPU expected when billing catches up |
| **Phase 4, Run 2 total** | ≈ 9.9 | **≈ 6.00** |

- **Why over:** setup on a fresh pod, plus 1.4 h of runtime beyond the 8 h of training. No idle time this run; marker-file completion worked.
- **Project to date:** ≈ $10.40. The balance went from $136.40 to $129.67 since the Run 1 report. The stopped pod's 100 GB volume bills ≈ $0.16/day.
- **Re-forecast:** the §1.1 ≈ $100 total assumed BC would work. Phases 5–9 need a model that plays. Until Gate 4 passes, the remaining spend is whatever the data fix costs.

## Pods

- `7gdk0di5otit53` (starchaser-run2-bc): **stopped**. Its volume holds the envs, Qwen3.5-9B-Base, the adapter and the 15 GB merged checkpoint (not copied to the laptop).
- `9ovynveprbx6ir`, `ze9yp04ny1h61s`: **terminated** (your OK, 2026-11-30).

## Options for Brad

1. **Check the labels first (CPU, laptop, ≈ $0).** For each training state, measure how much better the oracle's chosen action is than fire-right, and how often the oracle's choice depends on things off-screen. To do this, re-run the oracle search with off-screen entities removed and compare its choice. If calm-state moves turn out to be near-ties or hidden-information calls:
   - Rebuild the targets: share probability across near-tied actions, with no one-hot tie-break.
   - Or relabel with a **visible-only oracle**, a search that can't see what isn't on screen.
   - That makes the label a function of the input, as the "visible-only" rule intends for model input.
2. **DAgger round on 0.8B (≈ $3–4).** Play the current model, label its own states with the oracle, add them to the data and retrain. This tests hypothesis 2 directly. Cheap at 0.8B, and Run 1 vs Run 2 shows 0.8B is as good a test bed as 9B here.
3. **Both, in that order:** fix the labels, then one DAgger round, all at 0.8B. Return to 9B only once 0.8B passes the training-level check.

**My recommendation: option 3, starting with option 1 today on the laptop.** The 9B result shows that all further data work can run at 0.8B, about 6× cheaper per record. The 100 split points show the first failure: the oracle moves pre-emptively in states where nothing visible tells it to.
