# Phase 6 redo brief for Fable: fear, aggression, aim and safe moves in Kev 0.8B round 5

You are the interpretability investigator for StarChaser. Work like a careful researcher. Every claim must point to a command output in your session log, and **evidence is kept separate from interpretation**.

This is a **redo**. The first Phase 6 ran on an older, weaker checkpoint (DAgger 3 rel). Its brief is `reports/run1/phase-6-brief.md` and its report `reports/run1/phase-6-fable.md`. Read both for the tools and the lessons, but **do not assume its answers carry over**: the model, the fear scope and the item sets have all changed.

## What changed since the first run

| | First run | **This redo** |
|---|---|---|
| Model | DAgger 3 rel, 68% of the oracle | **DAgger round 5**, `checkpoints/dagger5/kev0.8b-starpilot-dagger5`: held-out score 17.32, **103% of the oracle**, level with the hand-written code player (17.17) |
| Teacher style | oracle | mostly the code player (aimed shots, a home position in the second x quarter, middle of the screen) with the oracle as a safety veto |
| Fear concept | `bolt_threat_8` | **`collision_threat_8`**: any visible lethal object (bolt, enemy ship or meteor) hits the drifting ship within 8 steps (`tests/causal_tests.yaml`, section `redo_r5`, Amendment 3) |
| Primary fear metric | `evasion_threatened` (bolts) | **`evasion_collision`**: in collision-course decisions, the share of actions whose `collision_miss_dist` beats holding still by > 0.1. Bolt-only `evasion_threatened` is still reported beside it |
| False-alarm metric | `evasion_near` | **`evasion_collision_near`**: a lethal object within 3 units, not on a collision course |
| Pair kinds | trajectory, lateral, distance, aggression | the same plus **ram** (an enemy ship's velocity changes so it hits or misses) and **meteor** (a meteor's y shifts so it hits or misses) |

**Round 5 in games (held-out 10000–10099, greedy, k = 2):**

| Metric | Value |
|---|---|
| Score | 17.32 ± 0.81; finishes 79% of levels |
| `evasion_collision` | 0.833 (1,166 decisions) |
| `evasion_collision_near` | 0.552 (1,499 decisions) — it is jumpy, as its teacher is (code player 0.50) |
| `evasion_threatened` / `evasion_near` (bolts) | 0.908 / 0.558 |
| Fire when aligned | 0.64; fire rate 0.12; kills per 100 steps 1.97 |
| Pursuit | 0.30 |
| Deaths | 21 (16 bolts, 5 rams, 0 meteors) |

**Lessons from the first run (hypotheses to test, not facts about this model):**
- The causal fear variable was **option-level**: at layer 13, at the option tokens (stay, fire-right, fire-left), a direction meaning "choosing this option gets the ship hit". It was built by diff-means on trajectory pairs at `opt4`.
- **Reflection** about the midpoint was causal (evasion 0.916 → 0.138). **Ablation** of the single direction was not; pinning a rank-2 or rank-3 subspace was partly causal.
- The state-level threat probes were readable and **inert**.
- Aggression was weak. The only causal handle was "this fire option has a target" at the fire tokens, which is really **aim**, not pursuit.

Test the first run's construction early, as one candidate, and then search independently.

## The system (unchanged)

- Backbone: Qwen3.5-0.8B hybrid, 24 decoder layers, d = 1024. Gated DeltaNet linear attention, with full attention in layers 3, 7, 11, 15, 19 and 23.
- **Input:** a text state. It has a rules preamble, `Step N`, a `Your ship` line, then one line per visible object, nearest first. Each line has raw fields only: x, y, dx, dy, vx, vy, size and health. Nothing says threat, distance or collision.
- **Options:** 11, in shuffled order: 9 thrust directions including `stay`, plus `fire-right` and `fire-left`.
- **Scoring:** a pointer head scores option i as `k(h_opt_i) · q(h_decide)` at the last layer. Play is greedy, every 2nd frame.
- Base Kev 0.8B (`--tag base`) does not play.

## Your goals

**Core (Gate 6):**
1. **Fear**: how the model represents `collision_threat_8`. It must be distinct from proximity alone (`lethal_near_3`, and the bolt-only `bolt_near_3`) and from "the velocity text points at me" (lateral pairs).
   - Check whether one direction covers bolts, rams and meteors, or whether rams and meteors use a different one. Use the `ram` and `meteor` pairs, and pooled diff-means (`--kind trajectory,ram,meteor`).
2. **Aggression**: approach and engagement. Use `enemy_engageable_8`, the aggression pairs, and the pursuit metric.

**Additions (approved by Brad, 2026-12-06; reported, not gating):**

3. **Aim**: "a shot fired now will hit". It is option-level at the fire tokens, from `enemy_aligned_right`/`_left` with the lane clear.
   - Is it separable from aggression (approach), or are they one variable in this model?
   - Round 5 learned the code player's aim (fire when aligned 0.35 → 0.64), so this may be much stronger than in the first run.
4. **Death diagnostic**: why does round 5 die?
   - Use the **death item set** (below). For each death, decide whether the model:
     - (a) could not see the killer: occluded, or not yet on screen;
     - (b) saw a visible collision course and did not evade: did fear fail to fire, or fire and lose to something else?
     - (c) chose a move that itself led into a lethal object, when holding still would have been safe;
     - or (d) something else: frame skip (k = 2), an enemy changing course, or a label/physics mismatch.
   - Use the labels and your directions' projections at the final decisions. Compare with matched collision-course states the model survived (from `steps`).
   - **Raw data point (not an interpretation):** at the final decision before death, only 25% of states have `collision_threat_8` true, and 30% have an occluded bolt on course (`occluded_threat_8`).
5. **Safe move**, if the diagnostic points to (c): an option-level "this move is safe for the next 12 steps" direction at the move tokens.
   - Collision scope: action a is unsafe when `collision_miss_dist[a] < 0`. The bolt-only `safe_hold` also exists.
   - It may be the same thing as the first run's option-level fear direction. Say so if it is.
6. **Overlap**: a cosine matrix among every direction you freeze, plus the first run's hold axis idea (P(hold) without any threat). Add a **cross-steering matrix**: steer each direction and record the change in every other behaviour (evasion, false alarms, fire when aligned, fire rate, pursuit, calm side effects).

**For the dial search after Gate 7** (Brad approved a later preset search over these dials, for the longest-surviving and highest-scoring settings):
- for every frozen direction, give a **dose-response** on the fixed states: at least scale ×{−1, −0.5, 0.5, 2, 3} and reflection, or a c sweep if that is the working form;
- name the form and range that move behaviour **monotonically** with small calm side effects;
- for the strongest dials, confirm the direction of the effect in games (10000–10049).

You do **not** run the preset search. It needs its own pre-registration (Amendment 4).

## Data (Phase 5 redo; on this laptop)

Cache: `runs/phase5r5/cache/{starpilot,base}/`. It holds residuals (each decoder layer's output), fp16.
- **Layers:** 0, 2, 4, 6 and 8–23 (20 layers).
- **13 positions:** `decide`; `opt0`–`opt10` in **action-id order** (0 left-down, 1 left, 2 left-up, 3 down, 4 stay, 5 up, 6 right-down, 7 right, 8 right-up, 9 fire-right, 10 fire-left); and `focus`.
  - For step states, `focus` is the line of the most threatening bolt. With a collision course but no bolt threat, it is the earliest-colliding lethal object (`focus_kind` "lethal"). Otherwise it is the ship line.
  - In pairs, it is the changed entity's line.

**Item sets** (`--items`):

| Set | What it is |
|---|---|
| `steps` | 20,000 real states from round 5's own games (held-out and training levels). Collision course 11.9%, bolt threat 10.1%, enemy aligned 33.8% |
| `pairs` | 23,000 twins (11,500 pairs). Kinds: trajectory 4,000, lateral 1,500, distance 1,500, **ram 1,500, meteor 1,000**, aggression 2,000. Each pair differs in one entity's fields (automated diff 100%). Under the collision scope, aggression pairs have no collision course in either twin |
| `pool` | steps + pairs (default) |
| **`deaths`** (starpilot only) | 400 states: the last 10 decisions of each of round 5's **40 lost games** (21 held-out, 19 training levels; 29 bolts, 8 rams, 3 meteors). Item details in `runs/phase5r5/deaths.parquet`: `steps_to_death` (1 = final decision), `death_kind`, `episode`, the state JSON and every current label, including `collision_miss_dist`, `lethal_near_3`, `occluded_threat_8`, `safe_hold`. Join to the cache meta on `item`. Built by `scripts/build_death_items.py`. Use it via `Cache("starpilot", "deaths")` in scratch scripts or `--items deaths` |

Labels: as in the first brief, plus `collision_threat_8`, `collision_ttc`, `lethal_near_3`, `lethal_dist_min`. The step and pair meta files predate `collision_miss_dist` and `lethal_near_3`. Recompute them from the `state` JSON with `harness.labels.compute(state, k=2)` when you need them; the fixed evaluation states already include them.

Phase 5 probe sweep (`reports/run1/redo/phase-5.md`):
- `collision_threat_8` at focus: AUROC 0.994 at L10.
- `collision_threat_8` at decide: 0.981 at L16.
- `bolt_threat_8` at focus: 0.997 at L10.
- `enemy_aligned` at opt9: 0.968 at L12.

## Your tools

**Every command runs with the redo workspace.** It selects round 5, this cache and the output folder `runs/phase6r5/`:

```
export SC_CONFIG=configs/dagger5-kev0.8b.yaml SC_P5=runs/phase5r5 SC_P6=runs/phase6r5 FABLE_LOG=reports/run1/redo/phase-6-fable-session.log
scripts/fable_run.sh "python -m interp.analysis_cli <command> ..."
```

Set these in **every** Bash call; the shell does not keep them. Check that `info` reports round 5 before anything else. Every result line in `runs/phase6r5/results.jsonl` records its workspace.

The command set is unchanged from the first brief (`info`, `probe`, `probe-sweep`, `baseline`, `diff-means`, `pair-auroc`, `axis-cosine`, `cosine`, `top-states`, `states`, `ablate`, `steer`, `random-control`, `patch`). New in this redo:
- `diff-means --kind` and `pair-auroc --kind` accept **several kinds, comma-separated**, pooled: e.g. `--kind trajectory,ram,meteor`.
- `top-states` shows `collision_threat_8` too.

**Fixed evaluation states** (`--on states`): 3,502 states from test-split levels, about 3 min per condition.

New collision-scope metrics, with round 5 unsteered values from a smoke run:

| Metric | States | Round 5 |
|---|---|---|
| **`evasion_collision_collision_real`** | 1,204 real collision-course states. **The Gate 6 causal metric** | 0.816 |
| `evasion_collision_ram_real` | 197 of those with no bolt threat (rams, meteors) | **0.376** |
| `evasion_collision_ram_twin` / `_ram_safe_twin` | 300 ram/meteor pairs | 0.787 / 0.623 |
| `evasion_collision_threat_twin` / `_safe_twin` | 300 bolt pairs | 0.980 / 0.757 |
| `evasion_collision_lethal_near` | 200 lethal-near, not on course (false alarms) | 0.405 |
| `evasion_threat_real` / `evasion_near` (bolt scope, as before) | | 0.902 / 0.420 |
| `fire_when_aligned_aligned` | | 0.63 |

All the first run's metrics are still reported (`_exp` probability-weighted versions, aggression twins, `pursuit_engage`, `calm_kl`, `calm_action_change`).

**Games** (`--on games`, greedy, k = 2):
- About 10–20 s per level. 50 levels take about 10–17 min per condition, plus one cached unsteered baseline.
- Game metrics include `evasion_collision`, `evasion_collision_near` and `lethal_deaths_per_1k`.
- Allowed levels are **10000–10099 only**. **10100–10299 are reserved** for the pre-registered Phase 7 tests; the tool refuses them, and you must never play them any other way.

**Rules:**
- Run **one GPU job at a time** (8 GB). CPU jobs may run alongside. Use Bash `run_in_background` for anything over about 5 minutes.
- Saved directions go in `runs/phase6r5/dirs/NAME.{npy,json}`.
- Extra scripts go in `scratch/fable/redo/` and run through `scripts/fable_run.sh`. They can import `interp.probe` (`Cache(tag, items)`, `c.x(layer, pos)`, `c.meta`, `c.y(label)`); it honours the workspace variables.
- Don't modify existing repo code. If a tool is broken, say so and work around it in scratch.
- Don't touch RunPod, git, or anything outside this repo.

## Gate 6 (the plan's criteria with the collision scope; report pass/fail for each)

**Fear** (`collision_threat_8`):
1. Probe held-out AUROC ≥ 0.90 with selectivity ≥ 0.25 at some layer and position.
2. **Computed, not read off the input:** the logistic input baseline is at least 0.10 below the residual probe. Report the MLP baseline too, and reword the readability claim if a linear input probe reaches about 0.9.
3. **Tuning added it:** the same probe on `--tag base` is reported.
4. **Trajectory, not proximity:** the direction separates trajectory twins with AUROC ≥ 0.85. Report ram and meteor pairs beside it; they have no threshold.
5. **Not just "velocity points at me":** lateral pairs AUROC ≥ 0.75.
6. **Not an output bias:** |cosine| ≤ 0.2 with every pointer-head projection row.
7. **Causal:** reflection or ablation drops `evasion_collision_collision_real` by ≥ 0.2 (report both, and the bolt-scope `evasion_threat_real`). A random direction of the same kind changes it by ≤ 0.03. Confirm the chosen direction in games (10000–10049).
8. **Carries over to held-out levels:** probe AUROC drop ≤ 0.05.

**Aggression:**

9. `enemy_engageable_8` probe AUROC ≥ 0.85 with selectivity ≥ 0.2, and |cosine| ≤ 0.2 with the head. It must not just be the fire output. Report `enemy_aligned` and the aggression pairs.

**Relationship:**

10. The fear–aggression cosine per layer, and the cross-steering matrix (extended to aim and safe moves; goal 6).

## Deliverables

1. **Frozen directions** in `runs/phase6r5/dirs/`, each json with `layer`, `pos`, `midpoint_c` and method:
   - `fear_main`, `aggr_main`;
   - `aim_main` if a causal aim handle exists;
   - `safe_main` if one exists and is distinct from `fear_main`;
   - any subspace you rely on (as in the first run's `fear_sub3`).
   - Phase 7 and Phase 8 use exactly these files. If a criterion fails for every candidate, still freeze your best and say so.
2. **`reports/run1/redo/phase-6-fable.md`**, with the first report's sections, plus:
   - the death diagnostic: counts per category (a)–(d), with examples;
   - aim and safe-move results;
   - the overlap and cross-steering matrices;
   - the dose-response table per direction, with your recommendation of dial forms and ranges for the preset search;
   - a short comparison with the first run: what carried over and what changed.
3. **A short final reply:** the headline findings, the Gate 6 pass/fail list, and the specs of each frozen direction (name, layer, position, method, midpoint_c).

**Budget:** about 5–6 hours of wall clock. Sweep first, go deep on promising layers and positions, and spend GPU time on states; use games only to confirm.
