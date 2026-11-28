"""Draw exported entities (hitbox + velocity) on the high-res render, and build the Gate 1 contact sheet.

    python -m game.overlay --sheet reports/run1/overlay_sheet.png [--frames 50 --levels 5]

Colour key: ship white, enemy bolts red, turret bolts orange, flyers yellow, fast flyers gold, turrets magenta,
meteors grey, clouds cyan (dashed), player shots green, finish line blue. Occluded entities are drawn dashed with an
'occ' tag. Velocity arrows are 4 steps long.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from game.env import level_env
from game.state_export import WORLD_H, WORLD_W, decode

COLORS = {"ship": (255, 255, 255), "enemy_bolt": (255, 60, 60), "turret_bolt": (255, 150, 40),
          "flyer": (255, 235, 60), "fast_flyer": (255, 200, 0), "turret": (255, 80, 255), "meteor": (170, 170, 170),
          "cloud": (80, 230, 255), "player_shot": (80, 255, 120), "finish_line": (90, 130, 255)}
ARROW_STEPS = 4


def to_px(x, y, size):
    s = size / WORLD_W
    return x * s, (WORLD_H - y) * s  # y up in the world, down in the image


def draw_overlay(rgb: np.ndarray, st: dict) -> Image.Image:
    img = Image.fromarray(rgb).convert("RGB")
    d = ImageDraw.Draw(img)
    size = img.width

    def box(e, name, occluded=False):
        x0, y0 = to_px(e["x"] - e["rx"], e["y"] + e["ry"], size)
        x1, y1 = to_px(e["x"] + e["rx"], e["y"] - e["ry"], size)
        c = COLORS.get(name, (255, 255, 255))
        if occluded or name == "cloud":
            for t in np.linspace(0, 1, 24, endpoint=False):  # dashed rectangle
                for (ax, ay, bx, by) in ((x0, y0, x1, y0), (x1, y0, x1, y1), (x1, y1, x0, y1), (x0, y1, x0, y0)):
                    px0, py0 = ax + (bx - ax) * t, ay + (by - ay) * t
                    px1, py1 = ax + (bx - ax) * (t + 0.5 / 24), ay + (by - ay) * (t + 0.5 / 24)
                    d.line([(px0, py0), (px1, py1)], fill=c, width=2)
        else:
            d.rectangle([x0, y0, x1, y1], outline=c, width=2)
        cx, cy = to_px(e["x"], e["y"], size)
        ex, ey = to_px(e["x"] + ARROW_STEPS * e["vx"], e["y"] + ARROW_STEPS * e["vy"], size)
        if name != "cloud":
            d.line([(cx, cy), (ex, ey)], fill=c, width=2)
            d.ellipse([ex - 3, ey - 3, ex + 3, ey + 3], fill=c)
        if occluded:
            d.text((x1 + 2, y0), "occ", fill=c)

    for e in st["entities"]:
        box(e, e["name"], e["occluded"])
    box(st["ship"], "ship")
    m = st["meta"]
    d.text((4, 4), f"lvl {m['level_seed']} t {m['step']} n {len(st['entities'])}", fill=(255, 255, 255))
    return img


def sample_frames(levels, per_level, seed=0, min_bolts=0):
    """Play each level with a dodgy scripted policy and keep frames spread over the episode, preferring busy ones."""
    rng = np.random.default_rng(seed)
    out = []
    for lv in levels:
        env = level_env(lv, render_hires=True)
        cand = []
        move = 4
        for t in range(600):
            if t % 6 == 0:  # wander: hold a random move for 6 steps, firing every third step
                move = int(rng.choice([2, 5, 8, 7, 6, 3, 0, 1, 5, 3]))
            a = 9 if t % 3 == 2 else move
            env.act(np.array([a], dtype=np.int32))
            _, _, first = env.observe()
            if first[0]:
                continue  # the ship died; the env restarts the same level, keep sampling
            info = env.get_info()[0]
            st = decode(info)
            nb = sum(e["name"] in ("enemy_bolt", "turret_bolt") for e in st["entities"])
            busy = nb * 3 + st["counts"]["cloud"] * 2 + st["counts"]["turret"] * 2 + len(st["entities"]) * 0.2
            cand.append((busy, t, info["rgb"].copy(), st))
        cand.sort(key=lambda c: -c[0])
        picked = []
        for c in cand:  # busiest frames first, at least 12 steps apart
            if all(abs(c[1] - q[1]) >= 12 for q in picked):
                picked.append(c)
            if len(picked) == per_level:
                break
        out.extend(sorted(picked, key=lambda c: c[1]))
    return out


def contact_sheet(frames, cols=10, thumb=256):
    rows = int(np.ceil(len(frames) / cols))
    sheet = Image.new("RGB", (cols * thumb, rows * thumb), (20, 20, 20))
    for i, (_, _, rgb, st) in enumerate(frames):
        im = draw_overlay(rgb, st).resize((thumb, thumb), Image.NEAREST)
        sheet.paste(im, ((i % cols) * thumb, (i // cols) * thumb))
    return sheet


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--sheet", default="reports/run1/overlay_sheet.png")
    p.add_argument("--frames", type=int, default=50)
    p.add_argument("--levels", default="10000,10001,10002,10003,10004")
    p.add_argument("--full-dir", default="runs/overlay", help="also save each overlaid frame at full res here")
    a = p.parse_args(argv)
    levels = [int(x) for x in a.levels.split(",")]
    frames = sample_frames(levels, a.frames // len(levels))
    Path(a.sheet).parent.mkdir(parents=True, exist_ok=True)
    contact_sheet(frames).save(a.sheet)
    fd = Path(a.full_dir)
    fd.mkdir(parents=True, exist_ok=True)
    for i, (_, t, rgb, st) in enumerate(frames):
        draw_overlay(rgb, st).save(fd / f"f{i:02d}_lvl{st['meta']['level_seed']}_t{t}.png")
    print(f"{len(frames)} frames -> {a.sheet} and {fd}/")


if __name__ == "__main__":
    main()
