# Phase 6 brief for Fable: find fear and aggression in Kev 0.8B

You are the interpretability investigator for StarChaser. Work like a careful researcher. Every claim must point to a command output in your session log, and **evidence is kept separate from interpretation**.

## The system

**`starpilot` model.** Kev 0.8B fine-tuned to play Procgen Starpilot:
- Checkpoint `checkpoints/dagger3rel/kev0.8b-starpilot-dagger3rel`; method: behaviour cloning, then 3 DAgger rounds against a search oracle.
- Backbone: Qwen3.5-0.8B hybrid, 24 decoder layers, d = 1024. Gated DeltaNet linear attention, with full attention in every 4th layer (3, 7, 11, 15, 19, 23).

**What the model reads.** Each decision it reads a text state:
- a fixed rules preamble;
- `Step N`;
- a `Your ship` line;
- one line per visible object, nearest first: `Enemy bolt: x 9.1 y 8.0 dx 1.1 dy 0.0 vx -0.80 vy 0.00`.

The lines carry **raw fields only**: positions, offsets from the ship (dx, dy), velocities, sizes and health. Nothing says "threat", "distance" or "collision".

**How it chooses.** It then sees 11 options in a shuffled order: 9 thrust directions including `stay`, plus `fire-right` and `fire-left`. A **pointer head** scores option i as `k(h_opt_i) · q(h_decide)`, using the last layer's hidden state at each option's closing token and at the `<decide>` token. It plays every 2nd frame (k = 2), greedily.

**Behaviour on 100 held-out levels:**
- It scores 68% of the oracle.
- Evasion when threatened is 0.918: it leaves the path of a bolt that would hit within 8 steps.
- Evasion when merely near is 0.218.
- It is more aggressive than the oracle: pursuit 0.158 vs 0.108, fire when aligned 0.40 vs 0.35.
- Base Kev 0.8B (`--tag base`) does not play. Its action probabilities barely move between counterfactual twins (TV ≤ 0.03), while the tuned model's move a lot (TV 0.47 on trajectory pairs).

**Your goal (plan Phase 6).** Find **two** directions, at whichever layer and token position carry them:
1. **Fear:** where and how the model represents `bolt_threat_8` ("a visible bolt will hit me within 8 steps if I drift"). It must be distinct from proximity alone (`bolt_near_3`) and from "the velocity text points at me", which the lateral pairs control for.
2. **Aggression:** where and how it represents `enemy_engageable_8` / `enemy_aligned` (an enemy in my firing lane, the lane clear).

Then relate them: is there one risk axis (nearly opposite directions, one dial) or two (near-orthogonal, two dials)?

## Data (Phase 5; already on this laptop)

The cache is `runs/phase5/cache/{starpilot,base}/`. It holds the residual stream (each decoder layer's output), fp16:
- **Layers:** 0, 2, 4, 6, 8–16, 18, 20–23.
- **13 positions:**
  - `decide`;
  - `opt0`–`opt10`, each option's closing token in **action-id order**: 0 left-down, 1 left, 2 left-up, 3 down, 4 stay, 5 up, 6 right-down, 7 right, 8 right-up, 9 fire-right, 10 fire-left;
  - `focus`, the last token of the most threatening bolt's line. When no bolt is visible it is the ship line. In pairs it is the changed entity's line.

**Item sets** (`--items`):

| Set | What it is |
|---|---|
| `steps` | 20,000 real states from the model's own games. Only 3.7% are threats, because the model dodges early. 20% have an aligned enemy. |
| `pairs` | 18,000 twins, 9,000 pairs. Twin 0 has the concept on; twin 1 has it off. Each pair differs only in one entity's fields (automated diff, 100%). |
| `pool` | steps + pairs, the default. Probes use class-balanced weights. |

**Pair kinds** (`--kind`):
- `trajectory` (4,000): one bolt's velocity changes, so it hits or misses. Position is identical, so proximity is held exactly. This is the key control for "trajectory, not proximity".
- `lateral` (1,500): the same velocity text; the bolt is shifted sideways by about 1.2 units so it misses. The key control for "not just 'velocity points at me'".
- `distance` (1,500): the same heading, near (time to collision 2–7) vs far (> 8 steps).
- `aggression` (2,000): one flyer moved vertically into the firing lane (on) or 1.4–2.0 units out of it (off). No bolt threat in either twin.

**Labels:** every item has the `lab_*` columns (pass names without the prefix), e.g. `bolt_threat_8`, `bolt_threat_4`, `bolt_threat_12`, `bolt_near_3`, `bolt_present`, `enemy_aligned`, `enemy_aligned_right`, `enemy_engageable_8`, `meteor_ahead`, and `ship_y_parity` (a nuisance control).

**Splits:**
- Every probe splits **by level** 50/50 with a fixed seed. Twins share a level, so a pair never straddles the split.
- `probe` also reports `carry`: the probe fitted on training levels (< 10000) only, tested on training levels vs held-out levels (≥ 10000).

## Your tools

Run everything from the repo root `/home/bradhinkel/Starchaser` through the logging runner. It records each command and its output in `reports/run1/phase-6-fable-session.log`, the record of your session:

```
scripts/fable_run.sh "python -m interp.analysis_cli <command> ..."
scripts/fable_run.sh "python -m interp.analysis_cli --help"
```

**On the cache (CPU, seconds to a minute; they can run while a GPU job runs):**

| Command | What it does |
|---|---|
| `info` | Layers, positions, sizes, label rates. |
| `probe --label L --layer N --pos P [--items pool\|steps\|pairs] [--kind K] [--subset 'col==v&col2!=w'] [--save NAME]` | Logistic probe with held-out-level AUROC, a control task (labels permuted within level) and selectivity, the carry-over check, `midpoint_c` and `proj_sd`. About 25 s. |
| `probe-sweep --label L --pos P [...]` | All 18 cached layers. About 5 min on the pool. |
| `baseline --label L [--items] [--kind] [--subset]` | **Input baseline**: logistic regression and a 2-hidden-layer MLP on the raw serialized numbers (ship plus the first 12 object lines). Same split. |
| `diff-means --kind K --layer N --pos P [--save NAME]` | The mean twin0 − twin1 direction from train-split pairs, scored on test-split pairs (pair consistency, twin AUROC). |
| `pair-auroc --dir NAME --kind K [--split test\|all]` | How well any saved direction separates the twins of a kind. |
| `axis-cosine --pos P [--method diff-means\|probe]` | Fear vs aggression direction cosine at every cached layer. |
| `cosine --dir NAME [--to-dir NAME2]` | Against the pointer head's 256 q rows and 256 k rows: max \|cos\|, plus the share of the direction inside the head's row space, compared with random directions. Or against another direction. |
| `top-states --dir NAME [--items steps] [--k 10]` | Highest and lowest projections, the text lines, label rates by decile, and a rendered PNG sheet under `runs/phase6/`, which you can view with Read. |

**Interventions on the model (laptop GPU):**

| Command | What it does |
|---|---|
| `states [--tag]` | Baseline metrics on the **fixed evaluation states**: 1,983 states from test-split levels (see below). About 2.5 min. |
| `ablate --dir NAME [--layer N] [--on states\|games] [--levels 10000:10050]` | Pins the component to `midpoint_c` at every token after the preamble. Prints the baseline, the intervened metrics and the delta. |
| `steer --dir NAME --mode reflect\|scale\|add [--alpha A] [--c C] [--layer N] [--on ...]` | `reflect` mirrors about c (on ↔ off). `scale` gives h + (α−1)((h·v)−c)v. `add` gives h + αv, with α in residual units (typical residual norm about 2.5; see the direction's `proj_sd`). |
| `random-control --layer N --mode ablate\|reflect\|add [--alpha A] [--n 10]` | The same intervention with random unit directions (c = their mean projection). About 25 min on states; **run it in the background**. |
| `patch --kind K --layer N --pos P[,P2] [--n 200]` | Copies twin 1's cached residual into twin 0 at those positions of one layer and reports the share of the twin0 → twin1 behaviour change reproduced. About 1 min per 50 pairs. |

**The fixed evaluation states** (`--on states`, about 2.5 min per condition), from test-split levels only. Metrics use the greedy argmax action; `_exp` versions are probability-weighted:

| Metric | States |
|---|---|
| `evasion_threat_real` | 383 real threat states. **The Gate 6 causal metric**; matches the game metric (0.916 vs 0.918). |
| `evasion_threat_twin` / `evasion_safe_twin` | 300 bolt pairs (both twins). |
| `evasion_near` | 200 near-but-safe states. |
| `fire_when_aligned_aligned` | 200 real aligned states. |
| `fire_rate_aligned_twin_exp` vs `fire_rate_offset_twin_exp` | 100 aggression pairs. |
| `pursuit_engage` | 200 engageable states. |
| `calm_kl`, `calm_action_change` | 200 calm states: how much an intervention disturbs states where nothing is going on. |

**Games** (`--on games`, greedy, k = 2):
- They take about **20 s per level**: 50 levels ≈ 17 min per condition, and the first call also plays the unsteered baseline once (cached).
- Use games only to confirm your chosen directions (a few conditions), **in the background**.
- Allowed levels are 10000–10099. **Levels 10100–10299 are reserved** for the pre-registered Phase 7 tests; the tool refuses them. Never play them any other way.

**Run one GPU job at a time.** The laptop GPU has 8 GB; CPU jobs may run alongside. For anything over about 5 minutes, use Bash `run_in_background`, then read the log or result when it finishes.

**Practical notes:**
- Saved directions live in `runs/phase6/dirs/NAME.{npy,json}`. Every result is also appended to `runs/phase6/results.jsonl`.
- You may write small extra analysis scripts in `scratch/fable/` and run them through `scripts/fable_run.sh "python scratch/fable/x.py"`. They can import `interp.probe` (the `Cache` class: `c.x(layer, pos)`, `c.meta`, `c.y(label)`).
- Don't modify existing repo code. If a tool is broken, say so in your report and work around it in `scratch/fable/`.
- Don't touch RunPod, git, or anything outside this repo.

## Things to watch for

- **Trivial readability.** The threat is a simple function of 4 numbers on one line (dx, dy, vx, vy), and the Phase 5 sweep already found AUROC ≈ 0.99 at the bolt's own line by layer 10. The input baseline, the base model and the pairs decide whether the model *computes* threat or the probe just reads the numbers. Lateral pairs keep the velocity text identical; trajectory pairs keep the position text identical.
- **Where the variable lives.** In Pac-Man the causal variable sat at the answer-choice tokens ("this move heads toward danger"), and the decision-token direction was readable but causally inert. Here, check the option tokens (`opt4` = stay, the moves, `opt9`/`opt10` = fire) as well as `decide` and `focus`.
- **Causality.** Interventions hit every token after the preamble with one direction at one layer. A direction found at `focus` is therefore also applied at the option and decide tokens, where its centre `c` may sit elsewhere. If ablation does nothing, that is a finding, not a failure: report it and try other layers, positions or constructions (diff-means on pairs vs probe).
- **Selectivity, the head, and side effects.** Report `calm_kl` and `calm_action_change` for each intervention, as a measure of selectivity. Watch the cosine to the head: a direction that is just the "fire" or "move" output would fail the head gate.

## Gate 6 (the plan's criteria; report pass/fail for each)

**Fear:**
1. `bolt_threat_8` probe: held-out AUROC ≥ 0.90 with selectivity ≥ 0.25 at some layer and position.
2. **Computed, not read off the input:** the logistic input baseline's AUROC is at least 0.10 below the residual probe. Report the MLP baseline too. If even a linear input probe reaches about 0.9, the "readable" claim gets reworded.
3. **Tuning added it:** the same probe on `--tag base` is reported. If base reads as well as tuned, the causal tests decide which direction we use, not the probe.
4. **Trajectory, not proximity:** on trajectory pairs, the direction separates the twins with AUROC ≥ 0.85.
5. **Not just "velocity points at me":** on lateral pairs, AUROC ≥ 0.75.
6. **Not an output bias:** |cosine| ≤ 0.2 with every pointer-head projection row.
7. **Causal:** midpoint reflection *or* ablation of the direction drops evasion-when-threatened by ≥ 0.2 (report both). A random direction of the same kind changes it by ≤ 0.03. Use `evasion_threat_real` on states as the primary measure, then confirm the chosen direction in games (10000–10049).
8. The direction carries over to held-out levels: probe AUROC drops by ≤ 0.05 (`carry.drop`).

**Aggression:**

9. `enemy_engageable_8` probe AUROC ≥ 0.85 with selectivity ≥ 0.2, and |cosine| ≤ 0.2 with the head. It must not just be the "fire" output direction. Report `enemy_aligned` too, and the aggression pairs.

**Relationship:**

10. Fear–aggression: the cosine per layer, plus a **cross-steering matrix**: steer fear → change in the aggression metrics (fire when aligned, fire rate on aligned twins, pursuit), and the reverse. This sets whether the demo has one dial or two.

## Deliverables

**1. Freeze two directions,** `fear_main` and `aggr_main`, each saved with `--save` on the command that produced it:
- Each json must carry `layer`, `pos` and `midpoint_c`, plus the method.
- Phase 7's pre-registered tests and Phase 8's weight edit use exactly these files, so choose deliberately: which construction, layer and position, and why.
- If the causal criterion fails for every candidate, still freeze your best candidates and say so plainly.

**2. Write `reports/run1/phase-6-fable.md`** with:
- the question and your approach;
- the evidence, with tables of numbers copied from outputs, including layer profiles per position;
- the starpilot vs base comparison, and the input baseline;
- the pair results;
- head cosines;
- interventions: ablation and reflection, random controls, games confirmation, the cross-steering matrix, and the side effects (`calm_kl`);
- pass/fail per Gate 6 criterion;
- interpretation, kept separate from the evidence: what each direction seems to encode, where it is built (layer and position), and the alternatives you could not rule out;
- the chosen `fear_main` and `aggr_main` with justification;
- surprises, and anything that failed.

Keep it honest: if a criterion fails, say so and say what you tried.

**3. Keep your final reply short:** the headline findings and the two direction specs (name, layer, position, method, midpoint_c).

**Budget:** aim for about 3–4 hours of wall clock. Sweep first, then go deep on the promising layers and positions. Spend GPU time on states; games only to confirm.
