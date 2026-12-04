# Code-based players vs the trained models — 2026-12-04

**Question (Brad):** can "old school" code, seeing exactly what the model sees, play Starpilot as well as the trained decision models?

**Answer:** yes. A ~150-line look-ahead player scores **17.17 ± 1.05** on the 100 held-out levels.
- That is **+5.8 over Kev 0.8B** (11.39) and level with the oracle (16.77), which can see the future.
- It needs no training and no GPU, and runs at about 170 decisions per second on the laptop CPU.
- A simpler rule-based player scores 7.83, the same as Kev 9B (7.99).

Not a gate. All work ran on the laptop CPU: $0, about 2 hours including building.

## Players

| Player | What it knows | How it decides |
|---|---|---|
| Random | — | uniform |
| **Tier 1 `code1`** (rules) | the model's information (below) | Priority rules: dodge anything on a collision course; fire at an enemy in the lane; line up with an enemy ahead; drift to a home spot. Each rule is vetoed if its move would hit something |
| **Tier 2 `code2`** (look-ahead) | the model's information | For each of the 11 actions: play it for 2 steps, then try 9 continuations to a 16-step horizon, assuming everything moves straight. Value = survival (earliest hit penalised) + clearance + a simulated-shot kill bonus + a small pull toward home |
| Kev 0.8B / Kev 9B | the serialized prompt | trained decision models (BC + DAgger) |
| Oracle | the **real game state, including future spawns and RNG** | searches the actual simulator 20 steps ahead |

**Fairness contract** (`harness/code_player.py`). Code players get exactly what the model's prompt contains:
- visible (non-occluded) objects only, rounded as the serializer prints them (positions 1 decimal, velocities 2);
- the rules the preamble states: straight-line motion, box collisions, the ship's thrust formula, shot speed.

They get no simulator copy, no future spawns, no hidden objects and no labels.

**Protocol:**
- Tuned only on training levels 0–49: tier 1 in 3 rounds, tier 2 with a 3-setting sweep.
- Frozen and committed (`d28dc0f`) **before** any held-out play.
- Then played held-out levels 10000–10099 and training levels 0–99 once each: greedy, k = 2, same procgen fork and rand_seed as every other eval.

## Results, held-out levels 10000–10099 (100 levels, one episode each)

| | Oracle | **Tier 2 code** | Kev 0.8B (DAgger 3) | Kev 9B (Run 2d) | **Tier 1 code** |
|---|---|---|---|---|---|
| Mean score | 16.77 | **17.17 ± 1.05** | 11.39 ± 0.71 | 7.99 ± 0.69 | **7.83 ± 0.79** |
| Kills per level | 6.97 | **11.17** | 5.49 | 4.09 | 7.03 |
| Levels finished | 98% | **60%** | 59% | 39% | 8% |
| Deaths | 2 | 40 | 41 | 61 | 92 |
| Bolt deaths per 1k steps | 0.0 | 0.77 | 0.54 | 0.99 | 2.36 |
| Fire rate | 0.55 | **0.16** | 0.53 | 0.46 | 0.23 |
| Fire when aligned | 0.35 | 0.76 | 0.40 | 0.31 | 0.87 |
| Evasion when threatened | 0.87 | 0.62 | 0.92 | 0.89 | 0.78 |
| Evasion when merely near | 0.23 | 0.50 | 0.22 | 0.38 | 0.17 |
| Decisions per second | — | ~170 (CPU) | ~24 (laptop GPU) | ~4.4 (A40) | ~760 (CPU) |

**Training levels 0–99** (generalisation check): tier 2 16.91 ± 0.91, tier 1 7.00 ± 0.73. Neither player has a gap between training and held-out levels, as expected for code.

Deaths on held-out levels:

| Player | Flyer bolts | Turret bolts | Rams (flyer + fast flyer + turret) | Meteors |
|---|---|---|---|---|
| Tier 2 | 22 | 12 | 6 | 0 |
| Tier 1 | 39 | 14 | 19 | 20 |

## What it shows

### Evidence

1. **Tier 2 equals the oracle's score in a different way.**
   - It survives no better than Kev 0.8B: it finishes 60% of levels against Kev's 59%.
   - It kills twice as much: 11.2 per level against 5.5, from a quarter of the shots (fire rate 0.16 against 0.53). It fires only when its simulated shot will hit.
2. **Tier 1 equals Kev 9B on score, but by aggression.** It kills a lot and dies early: median death around step 220, and 8% finishes.
3. **The trained models' style is the oracle's style.** They are survival-first and spray shots: Kev 0.8B's fire rate of 0.53 and evasion of 0.92 match the oracle's 0.55 and 0.87. The code players' style is not like that.

### Interpretation

- **For gameplay alone, old-school code wins.** Starpilot is close to an ideal case for code: objects move in straight lines, the physics is in the prompt, and the state is small and fully listed. A look-ahead over 11 actions is cheap and nearly exact. The trained models learn this physics only approximately, from about 125k examples.
- **This supports Brad's thesis.** The value of the decision model here is not that it plays better. It plays worse and is about 7× slower than a CPU script. The value is in what it lets us do:
  - learn a policy from a teacher without writing the policy;
  - **find, steer and bake in internal variables such as fear**, which a code player has only if someone wrote them as a parameter.
- **The DAgger targets came from the oracle, so the model inherited the oracle's style.** That style plays it safe and shoots constantly. Tier 2 shows a much higher-scoring style exists on the same information: precise shots plus the same survival. Two caveats:
  - The oracle's own 98% finish rate depends on seeing future spawns. Tier 2's 60% is what the model could hope for from visible information with a 16-step look-ahead.
  - A teacher combining the oracle's survival with tier 2's shot selection might raise the model's ceiling. That is untested.

## Ideas this opens (not done)

1. **An explicit fear dial for comparison.** Tier 2's `DEATH` weight is a literal "fear" parameter. Sweeping it and measuring the same fear metrics would set a *written* dial beside Kev's *discovered* one, a clean demo contrast.
2. **Tier 2 as a teacher.** Use it for DAgger labels, or blend it with the oracle (oracle survival plus tier 2 shot selection), to see whether the model's kill rate rises.
3. **Real-time co-op.** At about 170 decisions per second on a CPU, a code partner is trivially real-time. The 9B is not (see the co-op notes).

## Provenance

| Item | Value |
|---|---|
| Code | `harness/code_player.py`, frozen at commit `d28dc0f` (tuning history in its docstring). Runner: `python -m harness.run_games --policy code1\|code2 --levels A:B --parallel 8` |
| Outputs | `runs/codeplayer/` (parquets, gitignored); metadata JSON in `reports/codeplayer/` |
| Comparison data | Oracle `runs/run1/oracle_k2.parquet` (first episode per level); Kev 0.8B `runs/dagger3rel/bc_heldout.parquet`; Kev 9B `runs/run2d/bc_heldout.parquet` |
| Seeds | game rand_seed 0, k = 2, greedy. Code players are deterministic |
