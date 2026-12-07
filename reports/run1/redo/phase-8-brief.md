# Phase 8 redo brief for Fable: a local fearless edit for Kev 0.8B round 5

You are the weight-space engineer for StarChaser. Work like a careful researcher. Every claim must point to a command output in your session log, and **evidence is kept separate from interpretation**.

This is a **redo** of your first-run Phase 8 on a new checkpoint. Read the first run's brief (`reports/run1/phase-8-brief.md`) and report (`reports/run1/phase-8-fable.md`) for the method and lessons. **Do not assume its answers carry over**: the model, the direction and its read position have all changed.

## What changed

| | First run | **This redo** |
|---|---|---|
| Model | DAgger 3 rel | **DAgger round 5**, `checkpoints/dagger5/kev0.8b-starpilot-dagger5` (held-out 17.32, level with the code player) |
| Fear concept | bolt on course | **any lethal object on a collision course** (`collision_threat_8`) |
| Direction | `fear_main` L13, read at opt4, μ 3.50 | `fear_main` (`runs/phase6r5/dirs/fear_main.npy`), L13, **read at opt10**; twin midpoint μ = 2.4965; calm level 0.5 |
| State metric | `evasion_threat_real` | **`evasion_collision_collision_real`** (bolt-only `evasion_threat_real` still reported) |

Your Phase 6 redo report is `reports/run1/redo/phase-6-fable.md` (fear is option-level; its causal part sits in the pointer head's key space).

### Phase 7 redo, pre-registered, in games (held-out 10100–10299 unless noted)

| Intervention at layer 13 (all post-preamble tokens) | Collision-course dodging | Note |
|---|---|---|
| None | 0.835 | |
| Midpoint reflection: h ← h − 2((h·v) − 2.4965)v | 0.275 | T1, missed the 0.25 bar |
| **×−2 about the calm level: h ← h − 3((h·v) − 0.5)v** | **0.211** (X3); **0.223** on 10700–10899 (T1b, passed) | the demo's "fearless" |
| Ten random directions, reflected | max change 0.027 | |

Calm-state KL of the reflection hook: 0.265 (a known side effect, as before).

## Your task

Find a **local** weight program, touching far fewer tensors than the exact edit, that comes as close as possible to the **×−2 dial** (`fearless_dial`). Brad chose to save one fearless model. It will be the ×−2 dial if its weight version passes W1b; otherwise the exact midpoint reflection.

So report against **both** references:
- `edit reference` with `--ref fearless_dial`: the hook is ×−2 about 0.5. Its full weight version (`scale_stream`) is only approximate; its fold choice is in `runs/phase8r5/selection.json`.
- `--ref fearless`: the midpoint reflection, exact in weights (`reflect_stream`, layers 0–13, plus a bias 2μv; about 111 tensors and 546M parameters in the first run).

For the ×−2 dial, a writer-side program scales the v-component by s = −2 (`scale_out` with `s: -2`). It folds readers by the inverse, then adds a bias (1 − c)·μ·v = 3 × 0.5 × v at layer 13 (`bias` with `c: 0.5, k: 3`). Check the sign convention in `edit/fable8_cli.py`'s docstring and in `edit/wsp.py` before relying on it.

Report **size against fidelity**: the smallest good programs, the best, and the trade-off between them.

## Tools

Every command goes through the logger, with the redo section selected:

```
FABLE_LOG=reports/run1/redo/phase-8-fable-session.log SC_SECTION=redo_r5 \
  SC_CONFIG=configs/dagger5-kev0.8b.yaml SC_P5=runs/phase5r5 SC_P6=runs/phase6r5 \
  scripts/fable_run.sh "python -m edit.fable8_cli [--ref fearless_dial|fearless] ..."
```

| Command | What it does |
|---|---|
| `weights ls --layer N` | Tensor names and shapes for layer N |
| `weights read --name W [--dir fear_main]` | How strongly a writer writes along v, or a reader reads it |
| `weights write-profile [--dir fear_main] [--n 200]` | Per layer and block: the output's projection on v at **opt10**, at all options and at decide, for collision-course vs calm states, and the gap. **Start here** |
| `edit reference` | The reference edit's weight version on the fixed states (with `--ref`) |
| `edit try --spec edit/specs/NAME.yaml` | Builds your program and runs the Phase 6 eval states with it, **no hooks**. Reports KL(hook ‖ edit) and argmax agreement against the `--ref` hook, `evasion_collision_collision_real`, calm_kl, fire_when_aligned, and tensors/parameters touched. Results go to `runs/phase8r5/fable/results.jsonl` |

The spec format is in the docstring of `edit/fable8_cli.py`. A spec's `direction:` may be `fear_main` (μ 2.4965) or `fear_calm` (the same vector, μ 0.5). `bias` with `c: mu` uses that direction's μ.

## Rules

- **Fixed states only.** You never run games, and you never read game results under `runs/phase8r5/` (the `w_*.json` and parquet files). Your final spec gets **one** game run (200 held-out levels), done by me after it is committed (`tests/causal_tests.yaml`, `redo_r5.amendment6.local_rule`).
- **Save your final program** as `edit/specs/fearless_local_r5.yaml`, with a header comment explaining every op. Keep other candidates in `edit/specs/fable8r5_*.yaml`.
- **One GPU job at a time.** The laptop GPU has 8 GB, and my weight-edit games are running beside you. An `edit try` takes a minute or two, maybe longer while games run.
- **Don't modify repo code.** Small analysis scripts may go in `scratch/fable8r5/`.
- **Don't touch git, RunPod, the demo, or games.**

## Deliverables

1. `edit/specs/fearless_local_r5.yaml`: your best local program. Prefer the smallest program within about 0.05 of the ×−2 dial hook's `evasion_collision_collision_real` on states. If none gets that close, give your best and say so.
2. `reports/run1/redo/phase-8-fable.md` covering:
   - the write profile (where fear is written in round 5, and how it compares with the first run);
   - the candidates (a table of tensors, parameters, KL to each reference, evasion on states and calm_kl);
   - the size/fidelity trade-off;
   - the chosen program and why;
   - interpretation, kept separate from evidence;
   - surprises.
3. A short final reply: the chosen program (ops), its size and its fixed-state numbers against both references.

**Budget:** about 2 hours of wall clock.
