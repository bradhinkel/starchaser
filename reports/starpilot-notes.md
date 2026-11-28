# Starpilot notes (from source)

Source: `third_party/procgen/procgen/src/games/starpilot.cpp` (445 lines), plus `basic-abstract-game.cpp`, `game.cpp`, `entity.cpp`, `vecgame.cpp`. Fork at upstream `37b521d`.

All numbers below are for `distribution_mode="hard"` (Procgen's default, which we use) unless noted.

## World and time

- **The world is a fixed 16 × 16 box.** `main_width = main_height = 16`, `center_agent = false`. There is no camera scroll: everything except the ship drifts left in world coordinates, and the "scroll" is only the background image. **World coordinates are screen coordinates**, with x to the right. y is up in game units; check this against the render in the Phase 1 overlay.
- **One step = one `game_step()`.** Velocities are in world units per step. Entities without `smart_step` move `x += vx, y += vy` exactly, with friction 1.
- **Level length.**
  - Enemies spawn until t = 500 (`SHOOTER_WIN_TIME`).
  - At t = 500 a finish line spawns at the right edge, moving left at 0.2/step. Touching it gives +10 and ends the episode.
  - Hard timeout is 1,000 steps (`Game::timeout`). A surviving ship finishes at roughly t ≈ 500–580.
- **Determinism.** `Game::reset()` calls `rand_gen.seed(current_level_seed)`, so an episode is fully determined by its level seed plus the actions. Replay uses `start_level=seed, num_levels=1` (verified in `tests/test_determinism.py`). `get_state`/`set_state` serialize the RNGs, the entities, and the pending `spawners` (verified 20/20).
- **Gym3 reset semantics.** On a terminal step the env resets inside `step()`, so the observation and info returned with `first=True` already belong to the next episode. The state export (Phase 1) needs a "last frame" copy if we want the terminal state.

## Entity types

| id | Constant | What | Speed (units/step) | Half-size r | Health | Lethal to ship | Fires |
|---|---|---|---|---|---|---|---|
| 0 | PLAYER | the ship | ≈ 0.61 per axis at full thrust (momentum, see below) | 0.4 | — | — | fire actions |
| 1 | BULLET_PLAYER | ship's shot | 0.8, horizontal | 0.4 | — | no | — |
| 2 | BULLET2 | **enemy bolt from a flyer** | **0.8** (hard/extreme), 0.5 (easy) | 0.4 (hard), 0.2 (extreme) | — | **yes** | — |
| 3 | BULLET3 | **enemy bolt from a turret** | **0.8** | 0.4 | — | **yes** | — |
| 4 | FLYER | enemy ship | 0.4 (×0.75 in easy) | 0.5 | 2 | yes | **once**, at spawn + U[10,100) steps |
| 8 | FAST_FLYER | fast enemy ship | 0.6 | 0.5 | 1 | yes | once, same timing |
| 5 | METEOR | obstacle | 0.2, straight left | 2.0 | 500 (absorbs shots) | yes | no |
| 6 | CLOUD | occluder | 0.2, straight left | 2.0 | — | **no** | no |
| 7 | TURRET | station | 0.2, straight left | 2.0 (aspect-matched) | 5 | yes | **every** U[20,30) steps |
| 9 | FINISH_LINE | level end | 0.2 | rx 2, ry 8 | — | ends episode, +10 | — |
| 54–58 | EXPLOSION | cosmetic | inherits target's v | — | — | no | — |

- **Spawning.** Enemies come in groups: flyers in groups of 1–6, spaced 5 steps apart, with a new group every 10–30 steps. Type weights: flyer 3, every other type 1. Most enter from the right edge. Flyers and fast flyers enter from the left 10% of the time (not in easy mode). The heading is θ = 0 half the time, otherwise U(−45°, +45°).
- **Hitboxes** are axis-aligned boxes: collision when |dx| < rx₁ + rx₂ and |dy| < ry₁ + ry₂ (`has_collision`, margin 0). Ship vs bolt: |dx| < 0.8 and |dy| < 0.8.
- **Kills** give +1 (`ENEMY_REWARD`). Player shots hit flyers, fast flyers, turrets and meteors (meteors have 500 HP, so in practice they block shots), and pass through clouds.

## Enemy bolt kinematics (decides the threat label)

- **Bolts fly in a straight line at constant velocity.** They are created with velocity `(agent − shooter) / |…| × speed`, aimed at the ship's position *at the moment of firing*, with friction 1 and no homing. They don't collide with other entities and are erased off-screen.
- **Speed is fixed per type: 0.8/step for both bolt types in hard mode.** Only the heading varies.
  - So "straight-line extrapolation" is the exact future of a bolt, and `bolt_threat_T` can be computed exactly given the ship holds still. (The ship's own momentum makes "holds still" mean "takes `stay`", which still drifts. Phase 2 labels use the ship's actual decay dynamics for the `stay` action.)
  - **Counterfactual twins (Phase 5) must keep |v| = 0.8 and change only the heading.** In-distribution headings are anything pointing from some on-screen shooter position toward some ship position.
- **Every bolt is aimed at the ship's position at fire time,** so a bolt is "on course" unless the ship has moved since. The threat vs near-miss split comes entirely from the ship's own movement after the shot. Gate 2's 25% disagreement check (`bolt_threat_8` vs `bolt_near_r`) is the key early warning. Flyers fire once, so a flyer's bolt aimed at a moving ship will often be a near miss, which helps.

## Actions (Procgen's 15 → 11 distinct)

`move_action = action % 9`, with `action_vx = move/3 − 1` and `action_vy = move%3 − 1`. Actions ≥ 9 set `special_action = action − 8` and force `move_action = 4` (no thrust).

| Action | Effect | Keyboard (interactive) |
|---|---|---|
| 0 | thrust left + down | ← ↓ |
| 1 | thrust left | ← |
| 2 | thrust left + up | ← ↑ |
| 3 | thrust down | ↓ |
| 4 | no thrust (drift) | — |
| 5 | thrust up | ↑ |
| 6 | thrust right + down | → ↓ |
| 7 | thrust right | → |
| 8 | thrust right + up | → ↑ |
| 9 | **fire right**, no thrust | D |
| 10 | **fire left**, no thrust | A |
| 11–14 | fire right (duplicates of 9; `special_action` 3–6 also fire with θ = 0) | W, S, Q, E |

- **Our action enum has 11 options (0–10).** Note that you can't move and fire on the same step.
- **Ship movement has momentum.** Each step, `v ← 0.9 · (0.5 · v + 0.5 · 0.75 · a)` for a ∈ {−1, 0, 1} per axis. Steady-state speed under constant thrust is 0.3375 / 0.55 ≈ 0.61/step per axis. Without thrust the velocity is multiplied by 0.45 every step. The ship moves by its velocity in sub-steps that stop at the edges, and blocked axes scale the velocity down.
- Diagonal thrust is not normalized, so diagonals are faster (≈ 0.87/step). Bolts at 0.8/step are about as fast as the ship.
- **Screen edges:** the ship's episode ends if it leaves the box (`is_out_of_bounds(agent)` → done). In practice the off-grid area acts as solid, so the ship is clipped at the edge. Confirm with the Phase 1 export.

## Clouds

- **Render-only for the ship.** Clouds aren't lethal and have no game-logic effect on the ship or on enemy bolts, which don't collide with entities. They are drawn on top (`render_z = 1`), so they **hide** bolts and enemies behind them in the image. Player shots pass through them.
- So the export's `occluded_flag` is computed geometrically: an entity is occluded if its box is covered by a cloud's box. The decoder doesn't need any special game logic.

## Implications for the plan (recorded, no plan change needed)

1. `bolt_threat_T` is exact under straight-line bolts. The "ship holds still" assumption uses the drift dynamics of action 4.
2. Twin velocities: keep the speed at 0.8 and vary only the heading. "In the in-play range" = speed 0.8 ± ε.
3. Episodes for competent play are about 500–580 steps; random play lasts about 80 steps (measured: mean 83 steps, mean score 0.97, over 200 hard-mode episodes on levels 10000–10099).
4. You can't move and fire on the same step, so a firing ship drifts. "Evasion" metrics must count the firing actions as non-thrust.
5. Hard vs easy mode: easy has no meteors, clouds, turrets or fast flyers, and slower bolts (0.5). We stay on hard, as the default and to get clouds and turrets. Easy remains a fallback if Gate 4 fails on difficulty.
