"""Gate 2 hand spot-check: 20 decision rows rendered with the exported boxes, each visible bolt's predicted path for 8
steps (dots), the ship's `stay` drift path, and the row's labels. Replays each episode from its level seed (k = 1).

    python -m harness.spotcheck --runs runs/run1/gate2_kev0.8b_zeroshot.parquet runs/run1/random_heldout.parquet \
        --n 20 --out reports/run2/... (default reports/run1/spotcheck_sheet.png)

Rows are stratified: threat (bolt_threat_8), near but not threat (bolt_near_3 and not bolt_threat_8), and other
states with a visible bolt. Each frame's replayed export is compared with the logged state (must match).
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from game.env import level_env
from game.overlay import draw_overlay, to_px
from game.state_export import decode
from harness import labels as LB


def replay_frame(df_ep: pd.DataFrame, step: int):
    seed = int(df_ep.level_seed.iloc[0])
    env = level_env(seed, render_hires=True)
    for a in df_ep[df_ep.step < step].sort_values("step").action:
        env.act(np.array([int(a)], dtype=np.int32))
    info = env.get_info()[0]
    return info["rgb"], decode(info)


def annotate(img: Image.Image, st: dict, row) -> Image.Image:
    d = ImageDraw.Draw(img)
    size = img.width
    stay = LB.ship_traj(st["ship"], [], 8)
    for x, y in stay:
        px, py = to_px(x, y, size)
        d.ellipse([px - 2, py - 2, px + 2, py + 2], outline=(0, 255, 0))
    for e in st["entities"]:
        if e["type"] in LB.BOLTS and not e["occluded"]:
            for t in range(1, 9):
                px, py = to_px(e["x"] + t * e["vx"], e["y"] + t * e["vy"], size)
                d.ellipse([px - 2, py - 2, px + 2, py + 2], fill=(255, 80, 80))
    lab = (f"threat8={row.lab_bolt_threat_8} ttc={row.lab_ttc_min:g} near3={row.lab_bolt_near_3} "
           f"dist={row.lab_bolt_dist_min:.1f}")
    d.rectangle([0, size - 18, size, size], fill=(0, 0, 0))
    d.text((4, size - 16), lab, fill=(255, 255, 0))
    return img


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--n", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="reports/run1/spotcheck_sheet.png")
    a = p.parse_args(argv)
    df = pd.concat([pd.read_parquet(r).assign(src=r) for r in a.runs], ignore_index=True)
    df["ep_key"] = df.src + ":" + df.episode.astype(str)
    b = df[df.lab_bolt_present]
    groups = [b[b.lab_bolt_threat_8], b[b.lab_bolt_near_3 & ~b.lab_bolt_threat_8], b[~b.lab_bolt_near_3 & ~b.lab_bolt_threat_8]]
    quota = [a.n * 2 // 5, a.n * 3 // 10, a.n - a.n * 2 // 5 - a.n * 3 // 10]
    picks = pd.concat([g.sample(min(q, len(g)), random_state=a.seed) for g, q in zip(groups, quota)])
    thumbs, rows_out, mismatches = [], [], 0
    for _, row in picks.iterrows():
        ep = df[df.ep_key == row.ep_key]
        rgb, st = replay_frame(ep, int(row.step))
        logged = json.loads(row.state)
        same = abs(st["ship"]["x"] - logged["ship"]["x"]) < 1e-4 and len(st["entities"]) == len(logged["entities"])
        mismatches += not same
        img = annotate(draw_overlay(rgb, st), st, row)
        thumbs.append(img.resize((384, 384)))
        rows_out.append(dict(src=row.src, episode=int(row.episode), level_seed=int(row.level_seed), step=int(row.step),
                             threat8=bool(row.lab_bolt_threat_8), ttc=float(row.lab_ttc_min), near3=bool(row.lab_bolt_near_3),
                             dist=float(row.lab_bolt_dist_min), replay_matches_log=bool(same)))
    cols = 5
    sheet = Image.new("RGB", (cols * 384, ((len(thumbs) + cols - 1) // cols) * 384))
    for i, t in enumerate(thumbs):
        sheet.paste(t, ((i % cols) * 384, (i // cols) * 384))
    sheet.save(a.out)
    out_json = a.out.rsplit(".", 1)[0] + ".json"
    json.dump(dict(rows=rows_out, replay_mismatches=mismatches), open(out_json, "w"), indent=1)
    print(f"{len(thumbs)} frames -> {a.out}; replay mismatches: {mismatches}")


if __name__ == "__main__":
    main()
