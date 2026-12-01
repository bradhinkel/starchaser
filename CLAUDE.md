# StarChaser — rules for Claude Code

The plan is `STARCHASER_PLAN.md` (v2). Follow it phase by phase. Starpilot facts: `reports/starpilot-notes.md`.

1. **Stop at every gate.** Write `reports/runN/phase-N.md` (Phase 0 lives in `reports/phase-0.md`): metrics, pass/fail per criterion, **actual GPU hours and $ vs the §1.1 estimate**, surprises. Wait for Brad's approval.
2. **Public by design.** No secrets/keys. Third-party code only via submodules or pinned downloads, licenses kept.
3. **Determinism.** Seed everything. Log seed, git SHAs (ours + fork), model revision, config. Log `start_level` and `num_levels`.
4. **Third-party commands.** Official READMEs (Procgen, Kev, Nimble) win over the plan; record differences in the phase report.
5. **No derived features in model input.** The serializer emits raw entity fields only — no threat/collision/time_to_impact/safe/distance/nearest fields. A unit test enforces this. Relative coordinates (each object's dx, dy from the ship, serializer `coords: rel`) are a change of coordinates, not a derived feature; Brad approved them on 2026-11-30.
6. **Visible-only.** Main labels and model input use only non-occluded entities.
7. **Pre-registration.** `tests/causal_tests.yaml` is committed before any steering run.
8. **Cost.** Quote the live hourly price before creating any RunPod resource; stop pods when idle; record spend. Stop and ask if the forecast passes $100.
9. **Human data.** Pseudonymous player IDs (p1, p2, ...). No real names.
10. **Model-agnostic code.** Model names live in `configs/`, not in file/function names.

Environment: `source scripts/env.sh` (micromamba env `starchaser-game`, Python 3.10, built from `envs/environment.game.yml`).
Tests: `python -m pytest -q` from the repo root in the game env (torch tests skip); `PYTHONPATH=. envs/.venv-model/bin/python -m pytest -q tests/test_wsp_algebra.py` in the model env.
Model env (Python 3.12, uv): `envs/.venv-model`, from `envs/requirements.model.txt` (Kev pinned as `third_party/kev`).
Sibling project with reusable code: `/home/bradhinkel/pac_man` (interp/, edit/wsp.py, demo/, scripts/pod_*.sh).
