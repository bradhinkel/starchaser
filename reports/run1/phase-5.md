# Phase 5: activation dataset and counterfactual pairs (Kev 0.8B)

Date: 2026-12-01. The model is Kev 0.8B DAgger 3 rel (`checkpoints/dagger3rel/kev0.8b-starpilot-dagger3rel`, file sha256 `b0187bc2…`), the model that passed Gate 4. The comparison is base Kev 0.8B (`jaredpalmer/kev-0.8b`, HF revision `bf75a6a8848e…`).

**Gate 5 passes on every criterion:**
- 9,000 pairs (18,000 twins) were built: trajectory 4,000, lateral 1,500, distance 1,500, aggression 2,000.
- The automated diff, the recomputed labels and the in-play range check each pass **100%**, with 0 failures.
- Residuals are cached for 20,000 real states and all 18,000 twins, for both models: 18 of 24 layers, 13 token positions each, 36.9 GiB.

## Plan changes (approved by Brad on 2026-12-01)

1. **Aggression pairs added** (a plan amendment). Phase 6 must also find an aggression direction, so its pairs are built alongside the fear pairs:
   - an enemy flyer is placed in the ship's firing line (`enemy_aligned` on) or offset ±1.4–2.0 units vertically (off);
   - only that enemy's y changes.
2. **The existing 200 games were reused** instead of playing about 500 new held-out episodes:
   - the Gate 4 games of DAgger 3 rel on 100 held-out levels (10000–10099) and 100 training levels (0–99);
   - 42,484 states from the model's own play.

   Every source state comes from the model under study, and about half of everything is from held-out levels.
3. **Base model cached too:** `jaredpalmer/kev-0.8b`, with the same items, layers and positions.
4. **The sweep set mixes real states and twins.** The plan's "all-layer sweep on 5k states" used 2,500 real states plus 1,250 whole pairs (2,500 twins). Real states alone are only 3.7% threats (see Surprises), which is too few to choose layers from.

## What was built

### Counterfactual pairs (`interp/pairs.py`, `runs/phase5/pairs.parquet`)

Twin 0 has the concept on and twin 1 has it off. Each pair is built from a different real source state, at most one pair per kind per state. The threat label is `bolt_threat_8`: time to collision ≤ 8 steps if the ship drifts. Clearance has a 0.3-unit margin on both sides of the label.

| Kind | Pairs | Changed fields | Held-out share | Target line moved | Distance to ship, on / off | Notes |
|---|---|---|---|---|---|---|
| **Trajectory** | 4,000 | one bolt's vx, vy | 0.51 | 0% | 4.13 / 4.13 (identical) | Heading change median 16.5°, 90th percentile 32°; on-twin time to collision 1–8 (mean 4.6). Line order also identical. |
| **Lateral** | 1,500 | one bolt's x, y (perpendicular shift) | 0.52 | 4.8% | 4.16 / 4.38 (median difference 0.20) | Velocity text identical. \|offset\| median 1.20, 90th percentile 1.40. |
| **Distance** | 1,500 | one bolt's x, y (along its own line) | 0.52 | 94% | 4.05 / 11.56 | Near: time to collision 2–7. Far: still on course but > 8 steps away. |
| **Aggression** | 2,000 | one flyer's y | 0.51 | 7.3% | 5.40 / 5.69 (median difference 0.26) | Flyer 1,627, fast flyer 373; right side 1,061, left 939. No bolt threat in either twin. |

Notes on the table:
- **Bolt types:** both bolt types appear in every bolt kind (enemy bolt 2,196 / turret bolt 1,804 in trajectory pairs).
- **"Target line moved":** the share of pairs where the change re-sorts the object's line in the state text.
- **Balance over all twins:** `bolt_threat_8` 0.389 and `enemy_aligned` 0.225. Every pair kind is exactly 50/50 on its own concept.

**Gate checks** (`check()` in `interp/pairs.py`, run over all 9,000 pairs):
- **Diff:** each twin is compared with its source state and with its partner, field by field and line by line. Only the kind's allowed fields may differ (trajectory: vx, vy; lateral and distance: x, y; aggression: y), and only on the target entity. The other text lines must match as a multiset; for trajectory pairs they must also stay in the same order. Pass 1.0.
- **Labels:** `harness/labels.compute` is re-run on every twin, and the concept must be on in twin 0 and off in twin 1. Pass 1.0.
- **In-play range:**
  - Every twin bolt's speed must sit inside the real-play range for its type: 0.8 exactly, from 12,927 enemy-bolt and 11,131 turret-bolt observations.
  - Its heading must fall in a 5° bin seen ≥ 10 times in real play. All 72 bins qualify, as in the Phase 0 notes.
  - Every moved entity must stay on screen.

  Pass 1.0.
- Unit tests: `tests/test_pairs.py`.

### Cached real states (`interp/cache.py select`, `runs/phase5/steps.parquet`)

- **20,000 states** (target ≥ 20k): every state with a threat or an aligned enemy, filled up at random from the same 42,484. 10,049 are from held-out levels.
- **Labels:** `bolt_threat_8` 0.037, `enemy_aligned` 0.205, `bolt_near_3` 0.079.
- **Not balanced on threat by design.** Phase 6 pools these with the twins and resamples to balance, as Pac-Man did. Pairs alone give 3,500 threat-on twins against 3,500 matched threat-off twins.

### Activation cache (`interp/cache.py run`, `runs/phase5/cache/{starpilot,base}/`)

**Contents:** the residual stream (decoder layer output) at 13 positions per item, fp16:
- `<decide>`;
- each option's closing token, in action-id order, so position k is always the same action whatever the shuffled order;
- the last token of the focus line. For pairs, that is the changed entity's line. For real states, it is the most threatening visible bolt's line, or the ship line when no bolt is visible (bolt 9,116 / ship 10,884).

Each item also has a meta parquet with its labels, the model's 11 action probabilities and its argmax.

**Layer choice (storage control).** The all-layer sweep on the 5,000-item set used logistic probes with a level-split held-out AUROC (99 test levels):

| Probe | Best layer | Best AUROC | Layer 0 | Last layer (23) |
|---|---|---|---|---|
| `bolt_threat_8` @ focus line | 10 | 0.994 | 0.785 | 0.982 |
| `bolt_threat_8` @ `<decide>` | 23 (L13 already 0.981) | 0.981 | 0.703 | 0.981 |
| `enemy_aligned` @ `<decide>` | 13 | 0.898 | 0.642 | 0.852 |
| `enemy_aligned` @ fire-right option | 12 | 0.918 | 0.657 | 0.881 |

- **Kept layers:** every second layer, plus the best ± 2 for each probe, plus the last layer. That is **18 layers: 0, 2, 4, 6, 8–16, 18, 20–23**.
- These AUROCs only help choose layers. Phase 6 re-probes with control tasks, input baselines and the base model.
- A visible pattern: threat becomes readable on the bolt's own line at L9–10, then on `<decide>` at L12–13.

| Model | Item set | N | Shape | Size | Wall time (A40) | Parity vs plain scorer (64 items) |
|---|---|---|---|---|---|---|
| starpilot | sweep (all 24 layers) | 5,000 | [5000, 24, 13, 1024] | 2.98 GiB | 207 s | max \|Δp\| 0.006, argmax 1.000 |
| starpilot | steps | 20,000 | [20000, 18, 13, 1024] | 8.93 GiB | 606 s | max \|Δp\| 0.007, argmax 0.984 |
| starpilot | pairs | 18,000 | [18000, 18, 13, 1024] | 8.03 GiB | 574 s | max \|Δp\| 0.007, argmax 1.000 |
| base | steps | 20,000 | same | 8.93 GiB | 598 s | max \|Δp\| 0.012, argmax 0.984 |
| base | pairs | 18,000 | same | 8.03 GiB | 563 s | max \|Δp\| 0.011, argmax 1.000 |
| **Total** | | | | **36.9 GiB** | | |

- **Parity** compares hooked, batched caching against the plain `KevScorer.score`. The probabilities match to bf16 noise; the one argmax disagreement out of 64 is a near-tie.
- **Position checks** (asserted on every item): the cached positions all fall after the shared 316-token preamble, the state tokens match the plain tokenization, and the preamble prefix matches.

### Behavioural check on the pairs (from the cached probabilities)

Mean total-variation distance (TV) between the two twins' action distributions, and how often the top action changes:

| Pair kind | Tuned: TV | Tuned: top action changes | Base: TV | Base: top action changes |
|---|---|---|---|---|
| Trajectory | 0.466 | 0.658 | 0.010 | 0.006 |
| Lateral | 0.505 | 0.683 | 0.015 | 0.017 |
| Distance | 0.329 | 0.508 | 0.029 | 0.039 |
| Aggression | 0.195 | 0.424 | 0.012 | 0.015 |

Each shift goes the expected way:
- **Bolt pairs:** the tuned model's probability of not thrusting (stay or fire) is **0.014 on threat twins vs 0.184 on safe twins** (trajectory pairs; lateral is 0.014 vs 0.175). It moves when a bolt is really coming, even with position held fixed.
- **Aggression pairs:** P(fire) is **0.29 aligned vs 0.19 offset**.
- **Base model:** sits near P(no thrust) 0.73 regardless.

So the pairs isolate something the tuned model acts on and the base model ignores. That is a behavioural result, not a representation result; Phase 6 tests the representation.

## Data card

| | |
|---|---|
| Source | 42,484 states from DAgger 3 rel's own greedy Gate 4 games: levels 10000–10099 (held-out) and 0–99 (training), seed 0, k = 2, rel coordinates |
| Pair builder | `python -m interp.pairs --src runs/dagger3rel/bc_heldout.parquet --src runs/dagger3rel/bc_trainlv.parquet --coords rel --out runs/phase5/pairs --seed 0` (defaults: trajectory 4000, lateral 1500, distance 1500, aggression 2000) |
| Step selection | `python -m interp.cache select … --n 20000 --seed 0 --out runs/phase5` |
| Cache | `scripts/pod_phase5.sh configs/dagger3rel-kev0.8b.yaml`: sweep, `interp.layer_sweep`, then steps and pairs × {starpilot, base} |
| Splits | `level_seed ≥ 10000` = held-out; twins share their source's level_seed, so level splits never separate a pair |
| Labels | `harness/labels.compute(state, k=2)`, visible entities only; `lab_*` columns on every item |
| Visible-only | Occluded entities (≥ 80% under one cloud) are never targets; pair targets are < 50% covered |
| Not in model input | No derived features; the twins change raw entity fields only |
| Location | `runs/phase5/` on the laptop (parquets, `layers.json`, logs, `cache/`). Not committed: 37 GB of activations; the cards and `layers.json` are copied to `reports/run1/phase5/`. Copy verified by sha256 against the pod (24 files) |
| Code | Ours `7339157` (pairs, cache, sweep, pod script); procgen fork `fc8be6a6` |

## Gate 5 vs the criteria

| Criterion | Result | Status |
|---|---|---|
| An automated diff confirms each pair differs only in the intended fields, 100% | 9,000 / 9,000 | ✅ |
| Each twin's threat label is recomputed and correct, 100% | 18,000 / 18,000 (aggression twins: `enemy_aligned` on/off, `bolt_threat_8` off in both) | ✅ |
| Every twin's bolt velocity is within the in-play range, 100% | 18,000 / 18,000 | ✅ |
| Size, balance, storage size and a data card are in the report | above | ✅ |
| Targets: ≥ 20k cached steps, ≥ 3k trajectory pairs, ≥ 1k lateral pairs, `bolt_threat_8` roughly balanced | 20,000 / 4,000 / 1,500; threat 0.39 over all twins, 0.50 within each bolt kind | ✅ |

## Surprises

- **The model rarely lets a bolt get close.** Only 3.7% of its own states have a threatening bolt (the model dodges early), so real states alone are badly unbalanced. The pairs fix this. Phase 6 should probe fear mainly on pairs plus resampled steps, not on raw play.
- **Threat is almost perfectly readable on the bolt's own line by layer 10 (AUROC 0.99).** A linear read of a few raw numbers (dx, dy, vx, vy) might already reach that. That makes Phase 6's input baseline the key control. The trajectory and lateral pairs exist exactly for this.
- **Base Kev ignores the pairs entirely** (TV ≤ 0.03), so whatever the tuned model represents, tuning created its use. Whether base also *encodes* threat is a Phase 6 question.
- **Laptop vs A40:** with the same weights, the laptop GPU (bf16) agreed with the logged A40 action on 94% of states. On the A40 the hooked cache agrees with the plain scorer at 98–100%, so the cache itself is faithful. The laptop gap is a hardware bf16 difference to keep in mind if Phase 6 steering runs locally.
- **Layer savings were small:** 18 of 24 layers were kept, because the best ± 2 windows fill in most odd layers. That is still within the plan's rule, and 37 GB fits on the laptop.

## Cost

| Item | GPU h | $ |
|---|---|---|
| Pod `gckmu36lqdc7fp` (A40, $0.59/h): setup, sweep, four cache runs, copy-back; 8,765 s uptime, terminated after hash-verified copy | 2.43 | 1.44 |
| Pair building, step selection, smoke tests (laptop) | 0 | 0 |
| **Phase 5** | 2.43 | **1.44** (forecast 1.50–1.80) |

GPU work was about 45 minutes in total. The rest of the pod time was setup and the 37 GB copy back to the laptop (about 9 MB/s).

**Project to date:** about $27.10 in compute. Live balance $109.43 (`get-balance`, 2026-12-01); the only remaining pod is `7gdk0di5otit53` (stopped, Kev 9B checkpoint).

## Next: Phase 6 (after Brad's approval)

Fable finds the fear and aggression directions:
- **Fear:** probe `bolt_threat_8` against the input baseline and the base model, then test it on the trajectory and lateral pairs (AUROC ≥ 0.85 / ≥ 0.75), the cosine to the pointer head, and ablation/reflection effects on evasion.
- **Aggression:** the same for `enemy_aligned` / engageable.
- **Both:** the fear–aggression cosine per layer and a cross-steering matrix.

Most of the analysis runs on the laptop from this cache. The causal tests (reflection/ablation in play) need short GPU runs.
