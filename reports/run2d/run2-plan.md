# Run 2 (Kev 9B), restart via the DAgger route — plan and decisions (2026-12-03)

**Decisions (Brad, 2026-12-03):**
- Lean Run 2; Run 3 (Nimble) deferred until Run 2's Gate 8 actuals.
- Phase 4 trains on a 64k subsample of the DAgger 3 rel data.
- A40 secure at $0.59/hr.
- Old pod `7gdk0di5otit53` terminated: confirmed gone by `list-pods`. It held only the failed plain-BC 9B checkpoint; its adapter is on the laptop (`runs/run2/bc-kev9b`).

**Live read (2026-12-03):**
- A40 secure $0.59/hr, community $0.35 (no community stock); stock MEDIUM in CA-MTL-1 and EU-SE-1.
- Balance $102.59.
- StarChaser compute to date ≈ $26, from the phase reports.

**Forecast** (A40, measured rates: train 0.736 s/record, play 12.7 decisions/s):

| Phase | GPU h | $ | Notes |
|---|---|---|---|
| 4: train on 64k + Gate 4 eval | 15 | 8.9 | +$5–9 if a 9B DAgger round is needed |
| 5: activation cache + pairs | 2 | 1.2 | fewer layers (d = 4096) |
| 6: Fable (on the pod over SSH) | 5 | 3.0 | |
| 7: causal tests | 25 | 14.8 | 100 levels per condition, 5 random controls (to pre-register) |
| 8: bake | 10 | 5.9 | 5 random controls, fewer T11 points |
| 9: demo recordings | 2 | 1.2 | |
| + 25% overhead | | 8.8 | |
| **Total** | **≈ 59** | **≈ $44** | project ≈ $70 |

**Phase 4 config:** `configs/run2d-kev9b.yaml`.
- Base Qwen3.5-9B-Base, initialised from `jaredpalmer/kev-9b`.
- 1 epoch, lr 5e-5, effective batch 8, LoRA 16, `max_state` 1280, bf16, gradient checkpointing.
- Data: `runs/run2d/bc/train64k.jsonl`, `random.Random(0).sample` of 64,000 of the 126,746 DAgger 3 rel records (sha256 `f6a1fe6c1edd40ef…`).

**Gate 4 bar:** the same lowered bar as Run 1, i.e. ≥ 50% of the oracle (8.4) plus the evasion split. We also compare against Kev 0.8B DAgger 3 rel (68% of the oracle).
