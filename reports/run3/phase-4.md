# Run 3 · Phase 4 — Nimble 9B · Gate 4

Date: 2026-12-05. A40 secure, EU-SE-1, $0.59/hr.
- **Training** ran on pod `x0bifsiyrt6x2y`. That host later had no free GPU, so Brad migrated the volume in the console and the old pod was deleted.
- **Evaluation** ran on the migrated pod `os1vtslye4z1bd`.
- The same pod is now training Kev 0.8B DAgger round 4 (`reports/run1/dagger4-plan.md`), so it was not stopped.

**Verdict: Gate 4 passes.** Nimble 9B scores **9.78 ± 0.75** on held-out levels. That is **58% of the oracle**, against a bar of 50% (8.4).
- It finishes 56% of levels and dodges 93% of threatening bolts. Its near-miss false-alarm rate is 0.25, close to the oracle's 0.23.
- **Nimble beats Kev 9B, trained on the same data with the same recipe:** +1.79 points, 1.8 standard errors of the difference.
- **Nimble still trails Kev 0.8B DAgger 3 rel:** −1.61 points, 1.6 standard errors of the difference. The 0.8B had three DAgger rounds and twice the data. It remains the best model.

## Gate 4

| Criterion | Result | Status |
|---|---|---|
| Held-out score ≥ 50% of the oracle (≥ 8.4; oracle 16.77) | **9.78 ± 0.75 (58.3%)** | ✅ |
| Evasion when threatened ≥ 0.6 | **0.928** (363 states) | ✅ |
| Evasion when merely near ≤ 0.4 | **0.246** (1,091 states) | ✅ |
| Generalisation reported | Training levels 0–99: 10.24 ± 0.68; held-out: 9.78. Gap 0.46, inside noise | ✅ reported |

## Nimble 9B vs Kev 9B vs Kev 0.8B (same evaluation: 100 held-out levels, greedy, k = 2, rel coords)

| Held-out | Oracle | Kev 0.8B DAgger 3 rel | Kev 9B (Run 2d) | **Nimble 9B (Run 3)** | Code player (tier 2) |
|---|---|---|---|---|---|
| Training data | | 126,746 records, 3 DAgger rounds | 64k records, 1 epoch | **64k records, 1 epoch (identical file)** | none |
| Mean score | 16.77 | 11.39 ± 0.71 | 7.99 ± 0.69 | **9.78 ± 0.75** | 17.17 |
| % of oracle | 100% | 68% | 48% | **58%** | 102% |
| Levels finished | 98% | 59% | 39% | **56%** | |
| Mean steps | 501 | 425 | 372 | **411** | |
| Evasion when threatened | 0.874 | 0.918 | 0.892 | **0.928** | |
| Evasion when merely near | 0.233 | 0.218 | 0.382 | **0.246** | |
| Bolt deaths per 1,000 steps | 0.0 | 0.54 | 0.99 | **0.58** | |
| Pursuit rate | 0.11 | 0.158 | 0.155 | **0.157** | |
| Fire when aligned | 0.35 | 0.403 | 0.311 | **0.307** | |
| Kills per 100 steps | | 1.29 | 1.10 | **1.02** | |
| Overall fire rate | 0.55 | 0.531 | 0.458 | **0.469** | |
| Training levels 0–99: score | | 11.54 ± 0.70 | 8.25 ± 0.67 | **10.24 ± 0.68** | |

**Deaths on held-out levels (44 of 100 games):**
- Bolts: 24 (types 2 and 3).
- Rams into enemy ships: 16 (types 4 and 8).
- Meteors: 4.

Rams are about a third of deaths, as for the 0.8B. Round 4's collision-course label targets exactly these.

Playing style:
- **Nimble survives like the 0.8B but shoots like Kev 9B.**
  - Its bolt deaths (0.58 per 1,000 steps) and near-miss false alarms (0.25) match the 0.8B.
  - Its fire rate (0.47) and fire-when-aligned (0.31) match Kev 9B.
  - The score gap to the 0.8B is mostly kills: 1.02 vs 1.29 per 100 steps.
- **Same data, better player.** Nimble and Kev 9B saw the identical 64k-record file with the same LR, LoRA rank and effective batch. Nimble starts from a model already tuned for tool and agent work (Bespoke Nimble 9B), and that start looks like it helps.
  - Nimble is calmer: 0.25 vs 0.38 false alarms.
  - Nimble dies to bolts less: 0.58 vs 0.99 per 1,000 steps.
  - This is one seed each, so treat it as suggestive, not proven.

## Provenance

| Item | Value |
|---|---|
| Config | `configs/run3-nimble9b.yaml` |
| Code | Commit `1edae65` on GitHub (old SHA `5cb0449`, see `reports/sha-map.md`), written to `/workspace/starchaser/GIT_SHA`. The pod has no `.git`, so the meta JSON says `git: unknown` |
| Base | `bespokelabs/Bespoke-Nimble-9B` adapter, revision `bd792f44…`, merged onto `Qwen/Qwen3.5-9B` @ `c2022362` |
| Data | `runs/run2d/bc/train64k.jsonl`, sha256 `f6a1fe6c1edd40ef…`, the same file as Kev 9B |
| Training | 1 epoch, lr 5e-5, batch 4 × accum 2, LoRA 16, seed 0, rc 0, 21.9 h wall clock (79,013 s) |
| Validation (256 held-back DAgger 3 rel records) | Agreement with the oracle 0.059 → 0.371; soft cross-entropy 3.48 → 1.89 |
| Merge | `checkpoints/run3/nimble9b-starpilot` (pod volume only), weights sha256 `67439ac6…`. Parity vs adapter on 256 states: argmax agreement 0.977, mean \|Δp\| 0.0036, max 0.016 |
| Eval | Held-out 10000–10099 and training levels 0–99, greedy, k = 2, Procgen fork `fc8be6a6…`. 2.2 decisions per second per runner: 9,268 s held-out, 9,481 s training levels |
| Files | Metrics: `reports/run3/gate4_metrics.json`. Meta: `reports/run3/bc_*_meta.json`. Parquets, logs and the final adapter: `runs/run3/` on the laptop |

## Cost

| | Forecast | Actual |
|---|---|---|
| Training + merge (old pod) | ≈ $10–13, about the same as Kev 9B | **≈ $17.3 billed on `x0bifsiyrt6x2y`**: 21.9 h of training plus about 5 h of idle GPU after the first eval failed (see Surprises) |
| Eval (migrated pod) | ≈ $2 | **≈ $2.90**: 4.9 h of uptime, including about 2.1 h that ran before the eval started (migration hand-off) |
| **Run 3 total** | | **≈ $20** |

- **Account billing (RunPod billing read, 2026-11-26 → today):** $93.55. This covers GPU, disk and storage, and today's bucket is still filling.
- **Round 4 training** is on top of this: about 6.8 h, about $4.
- **Projection:** about $101 by the end of round 4, under the $115 ceiling. This is a little below the earlier ≈ $106 projection, because the billing read is lower than my running estimate.

## Surprises

1. **Nimble beats Kev 9B on identical data** by 1.8 points. Its play is calmer and steadier, much like the 0.8B's.
2. **Nimble plays at half Kev 9B's speed** (2.2 vs 4.3 decisions per second). NimbleScorer has no prefix cache, so it runs the full ~1,070-token prompt per state. A prefix cache would roughly double its speed. That matters for a Nimble Phase 7 or a live demo.
3. **Two failed eval launches cost about $3 and 5 hours.**
   - The first launch script was missing `MAMBA_ROOT_PREFIX`, so the game server could not start. The watcher only checked that processes were alive, so the GPU sat idle.
   - The second was a `pkill` pattern that matched its own ssh session.
   - Fixes: launch scripts now copy the full `pod_run.sh` exports, the game server is smoke-tested first, and watchers check the `*.done` file contents.
4. **Host capacity.** The original host had no free GPU to restart the pod. The console migration worked, but the new pod ran about 2 hours before we used it.

## Decisions needed

1. **Accept Gate 4 for Nimble 9B.** It passes every criterion.
2. **No Nimble DAgger round for now**, per the approved plan (a 9B round only if Nimble surprises us).
   - Nimble is better than Kev 9B, but not better than the 0.8B. Closing that gap would need a Nimble DAgger round: about 25 A40 hours, ≈ $15. That would pass the $115 ceiling once round 4 and a Phase 5–8 redo are counted.
   - **Recommendation:** keep the 0.8B as the main model, and use Nimble in the talk as "same data, better base" next to Kev 9B.
3. **Talk deck:** slide 3's Nimble bar is filled in with 9.8.
4. **Nimble checkpoint:** the final adapter (166 MB) and the training log are now on the laptop in `runs/run3/bc-nimble9b/`. The merged model can be rebuilt from the adapter. The 36 GB merged copy lives only on this pod's volume and goes when the pod is deleted after round 4.

## Decision (Brad, 2026-12-05)

- **Gate 4 accepted** for Nimble 9B.
- **No Nimble DAgger round for now.** Kev 0.8B stays the core model: it plays about as well as the 9B models and is far cheaper to keep training.
- Wait for the 0.8B DAgger round 4 result before considering any 9B spend.
- Costed option, if a 9B is wanted later: one Nimble round on the full round 4 data plus Nimble's own states, about $25–35. Three rounds at about $55–65 were judged poor value, because Nimble's first pass already used the 0.8B's DAgger data.
