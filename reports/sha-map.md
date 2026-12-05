# Commit SHA map (history rewrite, 2026-12-05)

Before the first push to GitHub, the commit author email was changed to the GitHub noreply address. That rewrote every commit SHA; file contents (trees) are byte-identical, checked commit by commit. Run logs, parquet metadata and reports record the **old** SHAs (`git` fields). Use this table to find the matching published commit.

| Old SHA (in logs) | New SHA (on GitHub) | Date | Subject |
|---|---|---|---|
| `aa08ebf3d0cb` | `03f4075fccd0` | 2026-11-28 | Phase 0: repo, Procgen fork submodule, game env, server, human recorder, determinism tests, Starpilot notes |
| `424a8e37ac04` | `3f290a761132` | 2026-11-28 | Phase 0: browser gamepad UI with latency probe, Phase 0 report |
| `b782473f6008` | `4b093eaafa6d` | 2026-11-28 | Phase 1: state export decoder, overlay contact sheet, velocity check; submodule -> fork branch starchaser |
| `7fe11a1edf64` | `bdcb744fea1f` | 2026-11-28 | Phase 1: serializer v1, action schema, Kev scorer with preamble prefix cache, agent loop; model env |
| `ca3f7f60613d` | `942c2e08bc79` | 2026-11-28 | Phase 1: weight-space edits (wsp port), residual hooks, single-copy switching check, algebra tests |
| `50793d4e9fcb` | `84a78078e8a8` | 2026-11-28 | Phase 1: throughput benchmark, RunPod setup/sync/run scripts, pinned SHAs |
| `0ee6dde396a8` | `7a34ba0d9798` | 2026-11-28 | Phase 1 progress report; laptop bench and switch-check results |
| `f90fb2c6c754` | `1b8e293c526c` | 2026-11-28 | Web gamepad UI: default port 8010 (8000 is taken locally) |
| `4c0f4585c73a` | `d7fc3c2769bf` | 2026-11-28 | Web UI: show controller status while paused; Start button toggles pause |
| `713e6a9d80b7` | `689c8f1efe86` | 2026-11-28 | Gate 1: A40 benchmarks (Kev 9B 12.7 dec/s), dead-norm-channel fix for weight edits, human baseline |
| `f595978a1e85` | `21341773aed7` | 2026-11-28 | Phase 2: concept labels (simulator-checked), batched runner, spot-check sheet; Gate 2 report |
| `1cf2f2f10266` | `e610aaea3810` | 2026-11-28 | Phase 3: rollout oracle, metrics (fear/aggression axes), human replay, Gate 3 report |
| `da64a3e70471` | `1c7bbe2fab3a` | 2026-11-29 | Phase 4: BC dataset builder, kev.train launcher, fp32 merge to full-weight bf16, tensor fingerprint, oracle --eps |
| `a11d00e9e6eb` | `90b99c5fe741` | 2026-11-29 | Phase 4 report: Kev 0.8B BC fails Gate 4 (1.12 vs oracle 16.77; underfits), merge parity, cost |
| `a02807056bca` | `6516098cceb4` | 2026-11-29 | Run 2 Phase 4 setup: Kev 9B BC config (bf16 frozen backbone on A40), bf16-aware fp32 merge, chained pod pipeline |
| `2eccf102df41` | `7ce9093b5b8d` | 2026-11-30 | Phase 4 report, Run 2: Kev 9B BC fails Gate 4 (1.02 held-out), same dev fit as 0.8B; data not capacity |
| `609c6404de2e` | `1205f12690ba` | 2026-11-30 | DAgger round 1: oracle relabelling of model-visited states (replay-verified), build_bc --dagger/--tie_spread, config, pod pipeline reads data path |
| `c3a33654720e` | `9de417260a0c` | 2026-11-30 | Phase 4 retry report: label check (labels mostly visible-state learnable) and DAgger round 1 (0.8B: survival 90->168 steps, evasion 0.09->0.36, still Gate 4 fail) |
| `fd8bb36e9877` | `e3bf02b18262` | 2026-11-30 | Serializer v2 option (coords: rel adds dx, dy per object; abs unchanged byte for byte), run_games --sample, build_bc --coords/--threat_dup/--calm_frac, configs for DAgger 2 / rel-coords / k=1 arms |
| `a7245ccd3c0e` | `0c0f692d65ad` | 2026-11-30 | eval/devcheck: target-independent dev check (fatal pick, regret) from oracle values |
| `0f3ff014af76` | `f2523cdabc7e` | 2026-12-01 | build_bc: --bolt_frac (own RNG stream); DAgger round 3 config (rel coords, max_state 1280) |
| `1e9f11c95c67` | `0dcd8168d910` | 2026-12-01 | Phase 4 DAgger rounds 2-3 report: Kev 0.8B (rel coords) reaches 68% of oracle held-out (11.39), threat evasion 0.92; proposed lower Gate 4 bar; rel-coords note in CLAUDE.md |
| `d48c05361b0a` | `3cf1798b6a28` | 2026-12-01 | Gate 4 decision: pass at >=50% of oracle (Brad); stopped duplicate pods terminated |
| `7339157ea50a` | `4dd0f6e4e6b6` | 2026-12-01 | Phase 5: counterfactual pair builder (trajectory/lateral/distance/aggression, Gate 5 checks), activation cache with token-position capture, layer sweep, pod script |
| `0ac153b236cb` | `424ce0126cd2` | 2026-12-01 | Phase 5 report: 9,000 counterfactual pairs (100% diff/label/range checks), 20k steps, residual cache for starpilot+base (18 layers, 36.9 GiB); aggression-pair amendment in plan |
| `96b7abaaba3c` | `8f8cea8146b5` | 2026-12-01 | Phase 6 toolbox (probe/baseline/pairs/head cosine/ablate/steer/patch on states and games, laptop GPU) and Fable's brief; Phase 7 levels 10100-10299 reserved |
| `b4c838d12ea7` | `d46b5d74af00` | 2026-12-01 | Phase 6 report (Gate 6): Fable finds fear (fear_main L13 opt4, causal by reflection: -0.78 states, -0.91 games) and aggression (aggr_main L13 fire tokens, modest one-sided dial); two dials; all 10 criteria met as written, laptop only, $0 |
| `80f826148339` | `f8abb0eb201a` | 2026-12-01 | Phase 7a prep: option-token steering scope, Phase 7 runner/evaluator, control and proximity directions, DRAFT causal_tests.yaml (not frozen; no steering run yet); plan amended for Gate 6 decisions (aggression readable, aggr_main, option scope) |
| `1eeac8d44695` | `ea83192caf16` | 2026-12-01 | Gate 6 addendum: option-scope calibration on fixed states (option-only fear steering weaker and less specific than all-token); T9 fire-based; YAML still DRAFT |
| `0911df22a995` | `727e7de5e5b0` | 2026-12-02 | Phase 7a: freeze tests/causal_tests.yaml (all-token scope after option-scope calibration; T2 threshold unchanged; T9 fire-based; T5 near_perp); controls rebuilt on all-position statistics |
| `46339ca5771d` | `ee8be570304a` | 2026-12-02 | Demo (Run 1 build): page server (CPU: human play, deterministic replay with meters and action bars), Kev pilot with fear/aggression tuners, laptop pilot service and RunPod Serverless handler with the same API |
| `3bfbc92f60f2` | `4f94afaf5369` | 2026-12-02 | Demo: rename fear detents from Phase 7 results, side-by-side replay view, pair recorder |
| `36643b932350` | `ac136adab2d4` | 2026-12-02 | Gate 7 report: causal tests for Kev 0.8B (T1/T3/T4/T5/T7 pass, T2 fails); aggression dial to [-4, 1] |
| `508de1b0138a` | `bb472a18d0fd` | 2026-12-02 | Gate 7 approved (T2 failure recorded); Amendment 1: T3 tolerance; project paused |
| `6a32f933e14c` | `4d02a4413638` | 2026-12-02 | Demo: four trained-vs-fearless pairs (levels 10017, 10027, 10045, 10078), verified replays |
| `309d33b29581` | `685ead01bbae` | 2026-12-02 | Phase 8a: pre-register Gate 8 (Amendment 2: equivalence to the hook), weight programs for any dial value, runner |
| `892e1305947b` | `d0f8589de609` | 2026-12-02 | Phase 8: algebra + fixed-state equivalence results, fold selection (before games); Fable toolbox and brief |
| `e7d33f3acbed` | `e9faf842d6cf` | 2026-12-03 | edit.phase8: c = 0 uses fold=False (crashed at w_fear_c0; selection.json already said False) |
| `a3abe77805bf` | `aa687ab7dce6` | 2026-12-03 | Phase 8: Fable's local fearless edit (6 tensors incl. bias, 15.2M params) frozen before its single game run |
| `5f1db14c0964` | `c81e21fa69e6` | 2026-12-03 | Gate 8 report: weight edits pass G8_algebra/W1/W2/W4/W7; fearless + hesitant saved; Fable local edit 6 tensors (0.009); load_edited for the new bias |
| `fed07bdf14cb` | `d94b570fb4c9` | 2026-12-03 | Demo: serve Phase 8 weight edits (fearless exact, Fable 6-tensor local, hesitant) via WeightSwitch; decoded meters |
| `355091e5c0ab` | `714293c03563` | 2026-12-03 | Gate 8 approved; Fable local edit kept |
| `c2ef0ed71d31` | `153c8ed21e36` | 2026-12-03 | Run 2 restart (DAgger route): plan, decisions, live quote, Kev 9B config on a 64k DAgger 3 rel subsample |
| `eb314cd548a7` | `2884919a892a` | 2026-12-03 | Demo: level 10126 (best held-out game, 29 pts) with trained vs fearless (hook, weights, Fable edit) recordings |
| `504d1110fe17` | `aa304ac9810a` | 2026-12-03 | Run 2 (DAgger route) Gate 4 report: Kev 9B 7.99 (48% of oracle), evasion split passes; pod stopped |
| `5cb04499ff9d` | `1edae65a968b` | 2026-12-04 | Nimble 9B round 1 (race vs Kev 9B): nimble scorer backend, train.train_nimble, config, pod pipeline for both trainers |
| `0b196d850a24` | `643e9c35e569` | 2026-12-04 | pod_phase4.sh: fix unbound $2 in the config getter (set -u) that blanked the output paths |
| `638b6239f980` | `36fc2bb7b324` | 2026-12-04 | Pod scripts: USE_HUB_KERNELS=0 (transformers auto-loaded kernels-community/fla, incompatible triton; Nimble run crashed) |
| `5b4b6e79b0d7` | `e2ac8728f50a` | 2026-12-04 | Batched --levels play (--parallel N; measured: no gain, GPU-bound) + Kev 0.8B survival diagnosis |
| `d28dc0ff8012` | `2a9d44430c8a` | 2026-12-04 | Code-based players (tier 1 rules, tier 2 look-ahead on visible state), frozen after dev tuning on levels 0-49, before held-out play |
| `4da00dfc4539` | `377fd51b4202` | 2026-12-04 | Code-player report: tier 2 look-ahead 17.17 held-out (oracle 16.77, Kev 0.8B 11.39); tier 1 rules 7.83 |
| `e410cdee827d` | `4927ce6f5398` | 2026-12-05 | Demo line-up: Kev trained, Kev fearless (weights) and the code player recorded on held-out 10000-10099; side-by-side picks a level, then left/right players |
| `71e66daa810f` | `4b5c0c997426` | 2026-12-05 | DAgger round 4 plan (pre-registered teacher selection, regret and collision weighting) + blended teacher, collision label, teacher augmentation |
| `3197ca632e48` | `a76a39da9c7a` | 2026-12-05 | DAgger 4: teacher selected by the pre-registered rule (blend D=0.5: 19.35 vs oracle 16.87 on training levels 0-99); build_bc blend/regret/threat-column options |
| `c9bdfb5d8c9d` | `412ef3ba5b59` | 2026-12-05 | DAgger round 4: training config (from the DAgger 3 rel adapter, blended-teacher data) |
