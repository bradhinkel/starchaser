# Phase 8 brief for Fable: a local fearless edit for Kev 0.8B

You are the weight-space engineer for StarChaser. Work like a careful researcher. Every claim must point to a command output in your session log, and **evidence is kept separate from interpretation**.

## Where we are

In Phase 6 you found `fear_main`: layer 13, read at the option tokens (opt4), centre μ = 3.5036. You can read its saved file at `runs/phase6/dirs/fear_main.json` and your report at `reports/run1/phase-6-fable.md`.

Phase 7, pre-registered, showed it is causal. Reflecting the residual stream at the output of layer 13 about μ, on every post-preamble token, gives:

| Measure | Hook | Unedited |
|---|---|---|
| Evasion when threatened (200 held-out levels) | **0.028** | 0.914 |
| Random directions | 0.89–0.95 | — |
| Calm-state KL | 0.19 | — |

The calm-state KL is a known side effect.

The hook is h ← h − 2((h·v) − μ)v. Its **exact weight-space equivalent** is already built and verified (`edit.wsp.reflect_stream`, layers 0–13):
- `scale_out(−1)` on the embedding and on every writer in layers 0..13 (mixer out_proj/o_proj, mlp.down_proj);
- `fold_in(−1)` on every reader (mixer in_proj_* / q,k,v_proj, mlp gate/up) through its RMSNorm gain;
- a new bias 2μv on `layers.13.mlp.down_proj`.

It touches **111 tensors, about 546M parameters** (the tied 248k × 1024 embedding is most of that). The dense and rank-1 builds match to 1e-6.

## Your task

Find a **local** program: one that touches far fewer tensors than the reference, ideally only the layers where fear is *written*, and comes as close as possible to the hook.

In Pac-Man (Nimble 0.8B), your local edit:
- negated 4 writers in layers 15–16;
- folded 5 readers between them;
- added a bias at layer 16.

That was 9 tensors plus a bias, and 0.06 short of the hook on T1. Report **size against fidelity**: the smallest programs, the best ones, and the trade-off between them.

### Background: why a local edit can work, and where it can't be exact

- The stream at layer 13 is the sum of the embedding plus every block's output in layers 0..13.
- Negating only the writers that put fear *into* the stream (the v-component of their outputs) flips most of the v-signal.
- The `2μv` bias then re-centres it, as the hook does.
- Readers *after* a negated writer but before layer 13 would see a changed stream. Folding them keeps them computing what they computed before.
- Writers you leave alone keep adding their v-component unflipped, so the edit is only approximate.
- Choose writers by how much fear (threat minus calm) they write at the option tokens, not by raw output size.

## Tools

Run every command through the logger, which appends the command and its output to `reports/run1/phase-8-fable-session.log`:

```
FABLE_LOG=reports/run1/phase-8-fable-session.log scripts/fable_run.sh "python -m edit.fable8_cli ..."
```

| Command | What it does |
|---|---|
| `weights ls --layer N` | Tensor names and shapes for layer N. Layers 3, 7, 11, 15, 19, 23 are full attention; the rest are Gated DeltaNet |
| `weights read --name W [--dir fear_main]` | How strongly a writer writes along v, or a reader reads it |
| `weights write-profile [--n 200]` | Per layer and block: the block output's projection on v at opt4, at all options and at decide, for real threat vs calm states, and the gap. **Start here**: it shows where fear is built |
| `edit reference` | The exact reference edit on the fixed states. Your yardstick |
| `edit try --spec edit/specs/NAME.yaml` | Builds your program and runs the Phase 6 eval states with it, **no hooks**. Reports KL(hook ‖ edit), argmax agreement with the hook, evasion_threat_real (hook about 0.0x; unedited about 0.92), calm_kl, fire_when_aligned, and tensors/parameters touched. Every result is appended to `runs/phase8/fable/results.jsonl` |

The full spec format is in the docstring of `edit/fable8_cli.py` (ops `scale_out`, `fold_in`, `bias`). Parameter names have no prefix: `layers.12.mlp.down_proj.weight`, `embed_tokens.weight`.

## Rules

- **Fixed states only.** You never run games. Your final spec gets **one** game run (200 held-out levels), done by me after it is committed. That is the pre-registered rule (`tests/causal_tests.yaml`, `phase8.local_rule`).
- **Save your final program** as `edit/specs/fearless_local.yaml`, with a header comment explaining every op, as in Pac-Man's `fable_Q.yaml`. Keep your other candidates in `edit/specs/fable8_*.yaml`.
- **Run one GPU job at a time.** The laptop GPU has 8 GB. An `edit try` takes a minute or two.
- **Don't modify repo code.** Small analysis scripts may go in `scratch/fable8/`.
- **Don't touch git, RunPod, or games.**

## Deliverables

1. `edit/specs/fearless_local.yaml`: your best local program. Prefer the smallest program within about 0.05 of the hook's evasion_threat_real on states. If none gets that close, give your best and say so.
2. `reports/run1/phase-8-fable.md` covering:
   - the write profile (a table of where fear is written);
   - the candidates you tried (a table of tensors, parameters, KL to the hook, evasion_threat_real and calm_kl);
   - the size/fidelity trade-off;
   - the chosen program and why;
   - interpretation, kept separate from evidence;
   - surprises.
3. A short final reply: the chosen program (ops), its size and its fixed-state numbers.

**Budget:** about 2 hours of wall clock.
