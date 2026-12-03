# Run 1 · Phase 8 — Bake it into the weights (Kev 0.8B) · Gate 8

> **Gate 8 APPROVED by Brad on 2026-12-03.** Fable's 6-tensor local edit is kept as the published small edit. The weight edits are wired into the demo (commit `fed07bd`).

**Verdict:** Gate 8 passes on all five pre-registered gating tests (G8_algebra, W1, W2, W4, W7). Fearlessness now lives in the weights, with no hooks:

| Edit | Evasion when threatened (200 held-out levels) |
|---|---|
| Exact edit, weights only | **0.025** |
| Phase 7 hook | 0.028 |
| Unedited | 0.914 |
| 10 random directions, baked the same way | 0.876–0.948 |

**Saved** (pre-registered save rule):
- `fearless` (exact edit);
- `hesitant` (aggression ×−4; T11 pass).

**Not saved:** `reckless` (fear ×−0.5). Its approximate weight version is *more* fearless than the hook (0.231 vs 0.338), outside the ±0.05 tolerance.

**Fable's local edit:**
- 6 tensors (5 weight tensors plus a new bias), 15.2M parameters (2.8% of the exact edit's 546M);
- **0.009** evasion in its single pre-registered game run;
- non-gating, reported.

## Provenance

- **Pre-registration:** Amendment 2 adds the `phase8` section to `tests/causal_tests.yaml`.
  - Committed in `309d33b` (2026-12-02), before any fixed-state or game run on edited weights.
  - Gate 8 is judged by **equivalence to the Phase 7 hook** (Brad, 2026-12-02). The hook fails T2, and a linear weight edit can only reproduce it.
- **Fold choice for approximate programs:** made on fixed states by the pre-registered rule, before any game; `runs/phase8/selection.json`, commit `892e130`.
- **Fable's local spec:** committed in `a3abe77` before its one game run. Fable saw no game results.
- **Code:**
  - `edit/wsp.py`: `reflect_stream`, plus the new `scale_stream`.
  - `edit/phase8.py`: algebra | equiv | run | eval | save | `load_edited`.
  - `edit/fable8_cli.py`: Fable's tools.
  - Games reuse `interp.steer.game_condition` with a weights context instead of a hook.
- **One code bug, fixed mid-run:** `e7d33f3`. The c = 0 program crashed, because the runner ignored the "no fold" choice already in `selection.json`. No result changed: the crash happened before that condition played.
- **Model and levels:** checkpoint `checkpoints/dagger3rel/kev0.8b-starpilot-dagger3rel`, bf16, greedy, k = 2. Same levels as Phase 7: held-out 10100–10299, training 0–199, subsets per the YAML.
- **Results:** `runs/phase8/`. Small files are copied to `reports/run1/phase8/`; Fable's work is in `reports/run1/phase-8-fable.md`, its session log, and `reports/run1/phase8/fable/`.

## Gate 8

| Test | Pass rule | Result | Verdict |
|---|---|---|---|
| **G8_algebra** | Dense vs rank-1 build < 1e-5; same tensor set; bias exact; undo bitwise; double reflection < 1e-5 | 1.06e-6 over 110 matrices; bias diff 0; undo bitwise; double reflection 3.2e-8 | **PASS** |
| **W1** T1 in weights | evasion ≤ 0.25 and \|weights − hook\| ≤ 0.05 | 0.025 vs 0.028 | **PASS** |
| **W2** T2 equivalence | \|calm KL − 0.190\| ≤ 0.05 and \|Δ fire_when_aligned − 0.012\| ≤ 0.05 | calm KL 0.186; Δ fire_when_aligned +0.012 (identical); action change 0.38 vs 0.37 | **PASS** (T2's failure carried over, as expected) |
| **W4** T4 in weights | none ≤ 0.25 and max \|Δ\| ≤ 0.05 vs base on 50 levels (0.902) | 0.876–0.948; Δ from −0.026 to +0.046 | **PASS** |
| **W7** T7 in weights | \|held-out − training\| ≤ 0.05, for evasion and for calm KL | 0.025 vs 0.028; KL 0.186 vs 0.186 | **PASS** |

The plan's other Gate 8 items:
- "No-threat capability within 5%" is replaced by W2, per Brad's decision.
- "T11 reported" is in the next section.

## T11: dial values in weights vs the hook (non-gating)

Δ is measured against base_heldout on the same levels. Tolerance ±0.05.

| Program | Build | Metric | Weights | Hook | Base | Weights − hook | Verdict |
|---|---|---|---|---|---|---|---|
| fear ×−1 (fearless) | exact | evasion | 0.025 | 0.028 | 0.914 | −0.003 | pass |
| fear ×−0.5 (reckless) | scale, folded | evasion | 0.231 | 0.338 | 0.914 | **−0.108** | fail |
| fear ×0 | scale, no fold (c = 0 has no inverse) | evasion | 0.784 | 0.872 | 0.916 | **−0.088** | fail |
| fear ×0.5 | scale, folded | evasion | 0.870 | 0.842 | 0.916 | +0.027 | pass |
| fear ×2 | scale, folded | evasion | 0.881 | 0.912 | 0.914 | −0.031 | pass |
| aggression ×−4 (hesitant) | scale, folded | fire when aligned | 0.228 | 0.223 | 0.363 | +0.006 | pass |

What the table shows:
- **Only c = −1 is exact.** For any other c, the stream rescaled by S = I + (c−1)vvᵀ changes the RMSNorm denominators. The folded readers are then off by that ratio.
- **The errors are largest where the change is biggest** (−0.5, and 0 without folds). Both overshoot: the weight version is more fearless than the hook.
- **The fixed states predicted the reckless miss** (0.44 vs 0.58), before games were played.

## Fable's local edit (W_local, non-gating)

`edit/specs/fearless_local.yaml`:

| # | Operation | Tensor |
|---|---|---|
| 1 | `scale_out(−1)` | layer-12 mixer out_proj |
| 2 | `scale_out(−1)` | layer-13 mixer out_proj |
| 3 | `fold_in(−1)` | layer-13 MLP gate_proj |
| 4 | `fold_in(−1)` | layer-13 MLP up_proj |
| 5 | `scale_out(−1)` | layer-13 MLP down_proj |
| 6 | new bias **1.8μv** on layer 13's down_proj (the hook uses 2μv) | — |

**Comparison:**

| | Tensors | Parameters | KL to hook (states) | Evasion (states) | Calm KL (states) | **Evasion (200 held-out games)** |
|---|---|---|---|---|---|---|
| Hook | — | — | 0 | 0.138 | 0.180 | 0.028 |
| Exact edit | 111 | 546.1M | 0.002 | 0.144 | 0.175 | 0.025 |
| **Local edit (Fable)** | **6** | **15.2M** | 0.018 | 0.154 | 0.130 | **0.009** |

Notes:
- **Where fear is written,** from Fable's write profile (threat − calm gap along v at the stay token): layer-13 mixer +2.36, layer-13 MLP +0.92, layer-12 mixer +0.22, everything in layers 0–11 under 0.03. So the fear variable is built almost entirely in layers 12–13, just before where we read it.
- **Compared with Pac-Man:** the Nimble 0.8B local edit was 9 tensors plus a bias and fell 0.06 short of its hook. Here 6 tensors **overshoot** slightly, at 0.009 vs 0.028, well within ±0.05.
- **Fable departed from the brief's tie-break.** The brief said "prefer the smallest program within about 0.05". Fable chose the 6-tensor program over a 2-tensor one (`fable8_b_s1.65_k1.5`, KL to the hook 0.086, argmax agreement 0.79). Its reasoning: the 2-tensor program reaches the hook's evasion only with a gain tuned on the outcome measure, and matches the hook's overall behaviour much less well. I agree and kept its choice. Swapping is a file copy, but it would need a new game run.
- **Not pre-registered for the local edit:** its calm-state cost (W2). On fixed states its calm KL is *lower* than the hook's (0.13 vs 0.18). In games its fire rate is higher (0.84 vs 0.72 for the exact edit).
- **Cost:** 34 candidate programs in about 65 minutes of laptop GPU time; about 100k Fable tokens.

## Saved checkpoints (`checkpoints/phase8/`, gitignored, 2.5 GB each)

| Name | Program | Requirement | Saved |
|---|---|---|---|
| fearless | exact reflect_stream(0..13) + 2μv | W1, W2, W4, W7 | yes |
| hesitant | aggression ×−4, scale_stream folded + 5μv | T11 (w_aggr_c-4) | yes |
| reckless | fear ×−0.5 | T11 (w_fear_c-0.5) | **no** (−0.108) |

Each saved directory holds:
- `delta.safetensors`: only the changed tensors and the new bias;
- `full/`: the checkpoint with `model.safetensors` rewritten, plus **`full/extra_params.safetensors`**;
- `MODEL_CARD.md`: the program and its test results.

**Loading caveat, found and fixed during this phase:** the new layer-13 bias is not part of the stock architecture, and a plain load **silently drops it**.
- Measured on 150 threat states: fearless loaded plainly dodges **0.73**, against **0.18** with the bias attached.
- The bias is therefore stored in `extra_params.safetensors`, and `edit.phase8.load_edited(dir)` attaches it.
- Verified: fearless 0.18 and hesitant 0.89 on the same 150 states, as expected.
- The model card says to use `load_edited`.

**Tied embedding:** the edited embedding also changes Kev's LM head, which the pointer head doesn't use. This is noted in the card.

## Cost

| | Plan §1.1 estimate | Actual |
|---|---|---|
| GPU hours | 3 h (24 GB card at about $0.30/hr ≈ $0.90) | **≈ 5 h on the laptop RTX 5070** |
| Spend | ≈ $0.90 | **$0 RunPod** |

Breakdown of the 5 h: games 2.97 h, fixed-state equivalence 0.4 h, Fable 1.1 h, eval / save / verify about 0.5 h.

Fable used about 100k tokens. Run 1 RunPod spend is unchanged.

## Surprises

1. **A plain checkpoint load silently drops the edit's bias.** That breaks the model (0.73 instead of 0.18 on 150 states) with only a load-time "UNEXPECTED key" notice. Phase 9 (Kev 9B) and the demo must use `load_edited` or the delta.
2. **Approximate dial values overshoot rather than fall short.** Reckless and c = 0 are both more fearless in weights than under the hook. A smaller |c − 1|, or folding with a measured rms ratio, might close the gap; that is not tested.
3. **The local edit beats the exact edit on fearlessness** (0.009 vs 0.025). Its bias is 1.8μv, and it leaves layers 0–11 alone. It also fires even more (fire rate 0.84).
4. **The preamble doesn't matter.** A weight edit changes the cached preamble too, but the hook on all tokens including the preamble differs from the Phase 7 hook by KL 0.002. The exact edit matches the all-tokens hook to KL 0.000.
5. **The c = 0 crash** (see Provenance) left the GPU idle overnight until it was noticed. The resumed run finished the last four conditions in 1.3 h.

## Decisions needed

1. Approve Gate 8.
2. Accept Fable's 6-tensor local edit as the published "small edit", or require the literal smallest-program rule (which needs a new game run).
3. What next: Run 2 (Kev 9B, Phases 1–8), which the plan puts before the Phase 9 demo build, or first wire the saved fearless and hesitant weights into the 0.8B demo. Reckless stays a hook-only dial.
