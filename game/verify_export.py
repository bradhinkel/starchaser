"""Gate 1 velocity consistency check for the state export.

    python -m game.verify_export [--steps 1000] [--out reports/run1/export_check.json]

Entities: for every exported entity at step t, predict pos(t) + v(t) and look for an entity of the same type within
TOL at step t+1. Entities that legitimately disappear are counted separately: off-screen (auto-erased), destroyed by
a collision (shots, killed enemies), or the episode ended. Pass: >= 99% of the rest are found.
Ship (away from the edges): exported (vx, vy) at t+1 must equal pos(t+1) - pos(t), and must follow the momentum
rule v' = 0.9 * (0.5 v + 0.5 * 0.75 * a). At an edge the engine moves the ship in sub-steps and scales v by the
unblocked fraction, so v can differ from the clipped displacement by up to one sub-step; those frames are counted
as ship_edge_frames and not checked.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from game.env import EnvConfig, make_env
from game.state_export import WORLD_H, WORLD_W, decode

TOL = 1e-3


def off_screen(e) -> bool:
    return (e["x"] + e["rx"] < 0) or (e["x"] - e["rx"] > WORLD_W) or (e["y"] + e["ry"] < 0) or (e["y"] - e["ry"] > WORLD_H)


def thrust(a: int):
    if a >= 9:
        return 0, 0
    return a // 3 - 1, a % 3 - 1


def run(steps=1000, num=4, seed=0):
    env = make_env(EnvConfig(num=num, start_level=20000, num_levels=50, rand_seed=seed))
    rng = np.random.default_rng(seed)
    prev = [decode(i) for i in env.get_info()]
    c = dict(checked=0, found=0, off_screen=0, vanished_near_collision=0, episode_end=0, missing=[],
             ship_checked=0, ship_disp_ok=0, ship_rule_ok=0, ship_rule_checked=0)
    move = rng.integers(0, 11, size=num)
    for t in range(steps):
        if t % 5 == 0:
            move = rng.integers(0, 11, size=num)
        env.act(move.astype(np.int32))
        _, _, first = env.observe()
        cur = [decode(i) for i in env.get_info()]
        for k in range(num):
            p, q = prev[k], cur[k]
            if first[k]:
                c["episode_end"] += len(p["entities"])
                continue
            qs = q["ship"]; ps = p["ship"]
            ax, ay = thrust(int(move[k]))
            exp_vx = 0.9 * (0.5 * ps["vx"] + 0.5 * 0.75 * ax)
            exp_vy = 0.9 * (0.5 * ps["vy"] + 0.5 * 0.75 * ay)
            clipped = min(qs["x"], qs["y"], WORLD_W - qs["x"], WORLD_H - qs["y"]) < qs["rx"] + 0.05
            if clipped:
                c["ship_edge_frames"] = c.get("ship_edge_frames", 0) + 1
            else:
                c["ship_checked"] += 1
                if abs(qs["x"] - ps["x"] - qs["vx"]) < TOL and abs(qs["y"] - ps["y"] - qs["vy"]) < TOL:
                    c["ship_disp_ok"] += 1
                c["ship_rule_checked"] += 1
                if abs(qs["vx"] - exp_vx) < TOL and abs(qs["vy"] - exp_vy) < TOL:
                    c["ship_rule_ok"] += 1
            if p["meta"]["n_candidates"] > 64 or q["meta"]["n_candidates"] > 64:
                continue  # truncated frames: order-based presence is not guaranteed
            qa = [(e["type"], e["x"], e["y"]) for e in q["entities"]]
            for e in p["entities"]:
                px, py = e["x"] + e["vx"], e["y"] + e["vy"]
                if any(tt == e["type"] and abs(xx - px) < TOL and abs(yy - py) < TOL for tt, xx, yy in qa):
                    c["checked"] += 1
                    c["found"] += 1
                    continue
                moved = dict(e, x=px, y=py)
                if off_screen(moved):
                    c["off_screen"] += 1
                    continue
                # destroyed this step: a shot hit something / an enemy was shot / the ship touched it
                hit = any(abs(px - o["x"]) < e["rx"] + o["rx"] + 0.9 and abs(py - o["y"]) < e["ry"] + o["ry"] + 0.9
                          for o in p["entities"] + [p["ship"]] if o is not e and o.get("type") != 6)
                if hit and e["type"] in (1, 4, 5, 7, 8, 2, 3):
                    c["vanished_near_collision"] += 1
                    continue
                c["checked"] += 1
                if len(c["missing"]) < 20:
                    c["missing"].append(dict(t=t, env=k, entity=e))
        prev = cur
    c["entity_match_rate"] = c["found"] / max(1, c["checked"])
    c["ship_disp_rate"] = c["ship_disp_ok"] / max(1, c["ship_checked"])
    c["ship_rule_rate"] = c["ship_rule_ok"] / max(1, c["ship_rule_checked"])
    return c


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--out", default="reports/run1/export_check.json")
    a = p.parse_args(argv)
    c = run(a.steps)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(c, indent=1))
    print({k: v for k, v in c.items() if k != "missing"})


if __name__ == "__main__":
    main()
