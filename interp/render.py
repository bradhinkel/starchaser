"""Schematic contact sheet of states (game env: needs PIL; no game render, drawn from the exported state alone).

    python -m interp.render in.json out.png      # in.json: [{"title": str, "state": <state dict or json str>}, ...]

Colours follow game/overlay.py. Visible entities solid, occluded dashed-grey; velocity arrows 4 steps long.
"""
from __future__ import annotations

import json
import sys

from PIL import Image, ImageDraw

COLORS = {"ship": (255, 255, 255), "enemy_bolt": (255, 60, 60), "turret_bolt": (255, 150, 40),
          "flyer": (255, 235, 60), "fast_flyer": (255, 200, 0), "turret": (255, 80, 255), "meteor": (170, 170, 170),
          "cloud": (80, 230, 255), "player_shot": (80, 255, 120), "finish_line": (90, 130, 255)}
W = 16.0
S = 256


def px(x, y):
    return x * S / W, (W - y) * S / W


def draw(st: dict, title: str) -> Image.Image:
    im = Image.new("RGB", (S, S + 28), (12, 12, 24))
    d = ImageDraw.Draw(im)
    ents = [dict(st["ship"], name="ship", occluded=False)] + list(st["entities"])
    for e in ents:
        col = COLORS.get(e.get("name", ""), (200, 200, 200))
        if e.get("occluded"):
            col = (90, 90, 90)
        x0, y0 = px(e["x"] - e["rx"], e["y"] + e["ry"])
        x1, y1 = px(e["x"] + e["rx"], e["y"] - e["ry"])
        if e.get("name") == "cloud":
            d.rectangle([x0, y0, x1, y1], outline=col)
            continue
        d.rectangle([x0, y0, x1, y1], outline=col, width=2)
        if abs(e["vx"]) + abs(e["vy"]) > 1e-3:
            a, b = px(e["x"], e["y"])
            c_, e_ = px(e["x"] + 4 * e["vx"], e["y"] + 4 * e["vy"])
            d.line([a, b, c_, e_], fill=col, width=1)
    for i, line in enumerate(title.split("\n")[:2]):
        d.text((4, S + 2 + 12 * i), line[:60], fill=(230, 230, 230))
    return im


def main(argv=None):
    a = argv or sys.argv[1:]
    items = json.load(open(a[0]))
    tiles = [draw(json.loads(it["state"]) if isinstance(it["state"], str) else it["state"], it["title"]) for it in items]
    cols = min(5, len(tiles))
    rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * (S + 6), rows * (S + 34)), (0, 0, 0))
    for i, t in enumerate(tiles):
        sheet.paste(t, ((i % cols) * (S + 6), (i // cols) * (S + 34)))
    sheet.save(a[1])
    print(a[1])


if __name__ == "__main__":
    main()
