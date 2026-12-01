# Phase 4, DAgger rounds 2 and 3 (Kev 0.8B)

Date: 2026-12-01. Follows `reports/run1/phase-4-dagger1.md`. On 2026-11-30 Brad asked for:
- two more DAgger rounds with threat weighting;
- a retrain at k = 1;
- a test of relative coordinates (each object's position relative to the ship);
- a lower Gate 4 score bar.

**Gate 4: the 0.8B model now plays.** On held-out levels the round 3 model scores **11.39 ± 0.71**, which is **68% of the oracle**. It finishes 59% of levels and dodges 92% of threatening bolts. That is just under the original 70% bar (11.74, half a standard error away). It passes every lower bar under discussion and both evasion criteria.

## What was run

| Arm | Starting point | Data | Coordinates | k |
|---|---|---|---|---|
| **DAgger 2 abs** | DAgger 1 adapter | 95,205 records: oracle data plus DAgger 1 and 2 states, relabelled by the oracle | absolute | 2 |
| **DAgger 2 rel** | DAgger 1 adapter | same 95,205 records, re-serialized | relative (dx, dy added) | 2 |
| **k = 1** | DAgger 1 adapter | 99,853 records: oracle k = 1 data plus DAgger 1 played at k = 1 | absolute | 1 |
| **DAgger 3 rel** | DAgger 2 rel adapter | 126,746 records (below) | relative | 2 |

Setup shared by all arms:
- **Training:** 1 epoch, lr 5e-5, batch 8, A40.
- **Merge:** a bf16 checkpoint for each arm.
- **Evaluation:** the Gate 4 protocol. 100 held-out levels (10000–10099) and 100 training levels (0–99), greedy, seed 0.

**Round 2 data (`build_bc --dagger … --critical_dup 2 --threat_dup 3 --calm_frac 0.15 --tie_spread`):**
- 52,964 calm states dropped, 835 hopeless states dropped, 8,741 critical states.
- Added: bolt 18,499, calm 13,578, threat 3,836, near 2,879.

**Round 3 play and labelling (laptop, $0):**
- DAgger 2 rel played training levels 100–474 greedy (59,650 decisions) and 0–474 sampled (47,487 decisions). Its Gate 4 games on levels 0–99 were added too.
- The oracle relabelled all 123,031 states with 0 replay mismatches.

**Round 3 data (`--critical_dup 3 --threat_dup 3 --calm_frac 0.05 --bolt_frac 0.1 --tie_spread --coords rel`):**
- DAgger sources: rounds 2 and 3 only (DAgger 1 states dropped as stale).
- 16,032 critical states (fatal pick with an escape), 1,483 hopeless states dropped.
- Added: calm 13,458, near 11,454, bolt 10,927, threat 6,281.
- `--bolt_frac` is new (commit `0f3ff01`): it keeps only 10% of non-critical bolt states, using its own random stream.
- train.jsonl sha256 `0724375c…`.
- Round 3 changed several things at once: newer states, more critical copies, fewer calm and bolt states. It is a DAgger round, not a controlled ablation.

**Round 3 training:**
- Pod `rmmxdc06qo2p5h`: 15,844 steps at 0.156 s per record, rc 0. Loss went from 1.95 to 1.73.
- Merge: `checkpoints/dagger3rel/kev0.8b-starpilot-dagger3rel`, weights_sha256 `a30a7528…`, file sha256 `b0187bc2…`.
  - The laptop copy's sha256 matches the pod's.
  - Parity vs the adapter (256 states): argmax agreement 0.980, max |Δp| 0.019.
- Our code was commit `0f3ff01`; the fork is `fc8be6a6`. The pod's eval JSON logs `git: unknown`, because the pod copy has no `.git`.

## Results (held-out levels unless stated)

| | Oracle | DAgger 1 | DAgger 2 abs | DAgger 2 rel | k = 1 | **DAgger 3 rel** |
|---|---|---|---|---|---|---|
| Mean score | 16.77 | 1.79 | 6.18 ± 0.63 | 6.91 ± 0.69 | 4.99 | **11.39 ± 0.71** |
| % of oracle | 100% | 11% | 37% | 41% | 30% | **68%** |
| Training-level score | | 1.32 | 6.89 | 6.50 | 4.79 | **11.54** |
| Steps survived | 501 | 168 | 317 | 308 | 278 | **425** |
| Levels finished | 0.98 | 0.01 | 0.22 | 0.27 | 0.14 | **0.59** |
| Evasion when threatened (gate ≥ 0.6) | 0.874 | 0.357 | 0.764 | 0.823 | 0.520 | **0.918** ✅ |
| Evasion when merely near (gate ≤ 0.4) | 0.233 | 0.197 | 0.167 | 0.170 | 0.168 | **0.218** ✅ |
| Bolt deaths per 1,000 steps | 0.0 | 4.2 | 1.5 | 1.2 | 2.2 | **0.54** |
| Fatal choices per 100 decisions, with an escape available (own training-level games, oracle-checked) | 0 | 8.85 | 6.91 | 6.86 | 7.64 (one decision per frame; the k = 2 models make 3.4–4.4 per 100 frames) | **3.93** |
| …in threat states | | 52% | 19% | 18% | 28% | **7%** |
| …in other states | | 7.5% | 6.7% | 6.7% | 7.1% | **3.9%** |

**Reading the arms:**
- **Relative coordinates help a little.** At equal data, rel beat abs on held-out score (6.91 vs 6.18) and threat evasion (0.82 vs 0.76). The fatal-choice rate is the same (6.86 vs 6.91), and the score gap is about one standard error. Rel went forward to round 3 because it was at least as good and easier to read; this is weak evidence, not a proven win.
- **k = 1 is worse.** Its score is lower and per frame it makes about twice as many fatal choices. Deciding every frame doubles the chances to make a fatal choice, and the model doesn't get proportionally better per decision. k = 1 is dropped.
- **Round 3 is the big step.** Fatal choices fell 1.75× (6.86 → 3.93 per 100 decisions). The threat-state fatal rate fell from 18% to 7%, and steps survived rose from 308 to 425.
- **No generalization gap.** Training-level and held-out scores are 11.54 and 11.39. Whatever still limits the model affects held-out and training levels alike, so it doesn't look like a data shortfall on held-out levels.

## Playing style vs the oracle (the axes for Phases 5–6)

| Held-out | Oracle | DAgger 2 rel | **DAgger 3 rel** | Random |
|---|---|---|---|---|
| Evasion when threatened | 0.874 | 0.823 | **0.918** | 0.368 |
| Evasion when merely near | 0.233 | 0.170 | **0.218** | 0.321 |
| Accepted time-to-collision | 8.80 | 8.38 | **8.62** | 6.01 |
| Fire rate | 0.552 | 0.707 | **0.531** | 0.178 |
| Fire when aligned with a target | 0.349 | 0.474 | **0.403** | 0.083 |
| Pursuit rate | 0.108 | 0.068 | **0.158** | 0.262 |
| Engagement range | 6.26 | 6.55 | **6.54** | 5.07 |
| Kills per 100 steps | 1.39 | 1.37 | **1.29** | 0.33 |

- **The model has its own style.** It is a bit **more fearful** than the oracle when a bolt is really coming (0.92 vs 0.87 evasion) without flinching more at near misses (0.22 vs 0.23).
- **It is also more aggressive** than the oracle: it chases more (pursuit 0.16 vs 0.11) and fires more when lined up with a target (0.40 vs 0.35).
- **Fire-right is no longer a habit.** Its overall fire rate (0.53) now matches the oracle's (0.55); in round 2 it was 0.71.
- **Both a fear axis (evade vs hold) and an aggression axis (pursue/fire vs ignore) show up in behaviour.** Phase 5 can label both.

## Gate 4 vs the criteria

| Criterion | Result | Status |
|---|---|---|
| Held-out score ≥ 70% of the oracle (≥ 11.74) | 11.39 ± 0.71 (68%) | ❌ by 0.35, within one standard error |
| Proposed "competent player" bar (see below) | 68% | ✅ |
| Evasion when threatened ≥ 0.6 | 0.918 | ✅ |
| Evasion when merely near ≤ 0.4 | 0.218 | ✅ |
| Training vs held-out gap reported | 11.54 vs 11.39, no gap | ✅ |
| Run 1 diagnosis (capacity or data) | Neither looks like the main limit. Each DAgger round mainly cut the model's own fatal mistakes, and the remaining ones are mostly collisions with objects other than bolts. One more round would probably clear 70%. | reported |

**Proposed new score bar.** The interpretability phases need a model that survives long enough to show fear and aggression, not one that matches a simulator-searching oracle. Two choices:
- **≥ 50% of the oracle (≥ 8.4) plus the unchanged evasion split.** This defines a competent player; the 0.8B model passes with a wide margin. Before this round I had suggested about 35%, but the model now clears 50%, so the bar can sit higher and still pass.
- **Keep 70% and accept 68% as within noise.**

Either way, Kev 0.8B (DAgger 3 rel) is the model I'd take into Phase 5. Brad sets the number.

## Cost

| Item | GPU h | $ |
|---|---|---|
| Round 2: three A40 pods (DAgger 2 abs, DAgger 2 rel, k = 1), $0.59/h | 4.33 + 4.95 + 4.94 = 14.2 | ≈ 8.40 (forecast 7.60) |
| Round 3: pod `rmmxdc06qo2p5h`, 22,534 s uptime × $0.59/h | 6.26 | **≈ 3.69** (forecast 3.70) |
| Play, labelling, metrics (laptop) | 0 | 0 |
| **These rounds in total** | ≈ 20.5 | ≈ 12.10 (forecast 11.30) |

- **Overrun:** round 2 cost about $0.80 more than forecast. Two pods sat idle for about 30 minutes because my completion watcher missed their finish; Brad caught it.
- **Project to date:** about $25.70 in compute, plus disk on stopped pods. Live balance is **$111.12** (`get-balance`, 2026-12-01).

**Stopped pods** (disk still billed). Each needs Brad's OK to terminate:

| Pod | Holds | Also on the laptop? |
|---|---|---|
| `rmmxdc06qo2p5h` (dagger3rel, 60 GB) | round 3 data, run and checkpoint | yes, hash-verified |
| `cwmauurj1c37re`, `9cna93x1jud351`, `it7bgt3lkg7x6v` (round 2) | round 2 arms | yes |
| `zuqwx5ytz2pum7` (dagger1) | DAgger 1 | yes |
| `7gdk0di5otit53` (run2-bc, 100 GB) | the Kev 9B merged checkpoint | no; keep if Run 2 continues |

## Options for Brad

1. **Accept Gate 4 with a lowered bar** and start Phase 5 on Kev 0.8B (DAgger 3 rel):
   - an activation cache;
   - trajectory, lateral and distance pairs for the fear axis;
   - matching aggression pairs (target aligned vs offset);
   - Fable's analysis then follows in Phase 6.

   Phase 5 costs a few dollars of A40 time.
2. **One more DAgger round first** (≈ $4.50, about 7 h, mostly unattended). It would probably clear the original 70% bar and make the demo smoother.
3. **Terminate the stopped pods** that only duplicate laptop data (all but `7gdk0di5otit53`) to stop the disk charges.

**My recommendation:** options 1 and 3. Round 4 can run on its own pod later if the demo needs a stronger player.

## Decision (Brad, 2026-12-01)

**Gate 4 PASSES at a bar of ≥ 50% of the oracle** (≥ 8.4 on held-out), with the unchanged evasion split. Kev 0.8B DAgger 3 rel (68%, `checkpoints/dagger3rel/kev0.8b-starpilot-dagger3rel`) is the model for Phase 5.

The stopped pods `rmmxdc06qo2p5h`, `it7bgt3lkg7x6v`, `9cna93x1jud351`, `cwmauurj1c37re` and `zuqwx5ytz2pum7` were terminated on Brad's OK. Their data is on the laptop, with every checkpoint present. A `list-pods` read afterwards showed only `7gdk0di5otit53` (stopped, Kev 9B checkpoint).
