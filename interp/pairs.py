"""Phase 5 counterfactual pairs, built at the state level and re-serialized (CPU; no game surgery).

    python -m interp.pairs --src runs/dagger3rel/bc_heldout.parquet --src runs/dagger3rel/bc_trainlv.parquet \
        --coords rel --out runs/phase5/pairs

Each pair = two twins made from one real logged state. Everything in both twins equals the source state except ONE
entity, and in that entity only the fields of the pair's kind change:

  trajectory : one visible bolt, its velocity only (speed kept, heading changed): on course (hits within 8 steps under
               `stay`) vs passes by (never within 40 steps). Positions are identical, so the text differs only in vx, vy.
  lateral    : one visible bolt with the same (on-course) velocity in both twins; twin 1 is shifted perpendicular to the
               bolt's path by the smallest offset that makes it miss. Velocity text identical; x, y, dx, dy change.
  distance   : one visible bolt keeping its REAL velocity, placed on its collision line nearer (hits at step <= 7) or
               farther (first hit at step >= 11). Both are on course; only the time to impact differs.
  ram        : (--scope collision) one visible enemy ship (flyer / fast flyer), its velocity only, as trajectory:
               on a collision course with the drifting ship within 8 steps vs passing by for 40 steps.
  meteor     : (--scope collision) one visible meteor, its y only (meteors fly straight left at a fixed speed): on a
               collision course within 8 steps vs passing by for 40 steps.
  aggression : one visible enemy ship (flyer / fast flyer, 2-8 units ahead or behind, lane clear), its y only: in the
               firing line (|dy| <= 0.3) vs out of it (|dy| in [1.4, 2.0]). No bolt threat in the source; the enemy
               cannot reach the ship within 8 steps in either twin.

Scope (--scope): "bolt" is the first run's fear concept (bolt_threat_8). "collision" (Phase 5-8 redo, causal_tests.yaml
Amendment 3) labels every fear pair with collision_threat_8 (any visible lethal object on course within 8 steps), adds
the ram and meteor kinds, and requires every OTHER visible lethal object, not just other bolts, to stay clear.

Twin 0 is always the "concept on" twin (threat / aligned), twin 1 the "off" twin. Margins (0.3 units of box clearance)
keep every label robust to the text's rounding. Twin velocities must lie inside the range seen in real play: speed
within the observed min..max of that bolt type, heading inside a 5-degree bin that real bolts of that type occupy at
least MIN_BIN times. Moved entities must stay on screen and visible (cloud cover < 50%, the export's rule is >= 80%).

Outputs <out>.parquet (one row per twin) and <out>.json (data card + the Gate 5 checks, see check()).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from harness import labels as LB
from harness.schema import option_order
from harness.serialize import serialize, visible_entities

MARGIN = 0.3
H8, H40 = 8, LB.H_TTC
BIN_DEG = 5
MIN_BIN = 10
FLYERS = (4, 8)
KINDS = ("trajectory", "lateral", "distance", "aggression", "ram", "meteor")
FEAR_KINDS = ("trajectory", "lateral", "distance", "ram", "meteor")
CHANGES = {"trajectory": {"vx", "vy"}, "lateral": {"x", "y"}, "distance": {"x", "y"}, "aggression": {"y"},
           "ram": {"vx", "vy"}, "meteor": {"y"}}
LETHAL = {"bolt": LB.BOLTS, "collision": LB.BOLTS + LB.ENEMIES + (LB.METEOR,)}
SCOPE = {"name": "bolt"}                       # set by main(); "collision" for the redo


def concept(kind):
    if kind == "aggression":
        return "enemy_aligned"
    return "collision_threat_8" if SCOPE["name"] == "collision" else "bolt_threat_8"


# ---------------------------------------------------------------------------------------------- geometry helpers
def stay_traj(ship, steps=H40):
    return LB.ship_traj(ship, [], steps)


def bolt_gaps(traj, b, ship):
    return LB.gaps(traj, LB._bolt_arrays([b]), ship)[0]


def cover(e, clouds):
    """Largest fraction of e's box covered by one cloud's box (the export's occlusion measure)."""
    best = 0.0
    for c in clouds:
        ox = max(0.0, min(e["x"] + e["rx"], c["x"] + c["rx"]) - max(e["x"] - e["rx"], c["x"] - c["rx"]))
        oy = max(0.0, min(e["y"] + e["ry"], c["y"] + c["ry"]) - max(e["y"] - e["ry"], c["y"] - c["ry"]))
        best = max(best, ox * oy / (4 * e["rx"] * e["ry"]))
    return best


def placeable(e, st):
    clouds = [c for c in st["entities"] if c["name"] == "cloud"]
    return (e["rx"] <= e["x"] <= LB.W - e["rx"] and e["ry"] <= e["y"] <= LB.H - e["ry"] and cover(e, clouds) < 0.5)


def heading(vx, vy):
    return math.degrees(math.atan2(vy, vx)) % 360


class InPlay:
    """The range of bolt (and enemy flyer) velocities seen in real play, per type."""

    def __init__(self, states):
        sp, hd = {}, {}
        for st in states:
            for e in st["entities"]:
                if e["type"] in LB.BOLTS + FLYERS and not e["occluded"]:
                    sp.setdefault(e["type"], []).append(math.hypot(e["vx"], e["vy"]))
                    hd.setdefault(e["type"], []).append(heading(e["vx"], e["vy"]))
        self.speed = {t: (float(min(v)), float(max(v)), len(v)) for t, v in sp.items()}
        self.bins = {t: np.bincount((np.asarray(v) // BIN_DEG).astype(int), minlength=360 // BIN_DEG) for t, v in hd.items()}

    def ok(self, t, vx, vy):
        if t not in self.speed:
            return False
        lo, hi, _ = self.speed[t]
        s = math.hypot(vx, vy)
        return lo - 1e-6 <= s <= hi + 1e-6 and self.bins[t][int(heading(vx, vy) // BIN_DEG)] >= MIN_BIN

    def card(self):
        return {str(t): dict(speed_min=self.speed[t][0], speed_max=self.speed[t][1], n=self.speed[t][2],
                             heading_bins_allowed=[int(i * BIN_DEG) for i in np.nonzero(self.bins[t] >= MIN_BIN)[0]])
                for t in self.speed}


# ---------------------------------------------------------------------------------------------- twin builders
def with_entity(st, idx, **fields):
    t = copy.deepcopy(st)
    t["entities"][idx].update(fields)
    return t


def other_bolts_quiet(st, idx, traj):
    """Every other visible lethal object of the scope (bolts; or bolts, enemy ships and meteors) keeps >= MARGIN clearance
    over the first 8 steps (so the label is this object's alone)."""
    for j, e in enumerate(st["entities"]):
        if j != idx and e["type"] in LETHAL[SCOPE["name"]] and not e["occluded"]:
            if bolt_gaps(traj, e, st["ship"])[:H8].min() < MARGIN:
                return False
    return True


def hits(g):
    return g[:H8].min() <= -MARGIN


def passes(g):
    return g.min() >= MARGIN


def make_trajectory(st, idx, inplay, traj):
    b = st["entities"][idx]
    s = math.hypot(b["vx"], b["vy"])
    cand = []
    for deg in np.arange(0, 360, 0.5):
        vx, vy = s * math.cos(math.radians(deg)), s * math.sin(math.radians(deg))
        if inplay.ok(b["type"], vx, vy):
            g = bolt_gaps(traj, dict(b, vx=vx, vy=vy), st["ship"])
            cand.append((deg, vx, vy, g[:H8].min(), g.min()))
    on = [c for c in cand if c[3] <= -MARGIN]
    if not on:
        return None
    hit = min(on, key=lambda c: c[3])                      # the most central hit
    off = [c for c in cand if c[4] >= MARGIN]
    if not off:
        return None
    dd = lambda c: min(abs(c[0] - hit[0]), 360 - abs(c[0] - hit[0]))
    miss = min(off, key=dd)                                # the smallest heading change that passes by
    return (with_entity(st, idx, vx=hit[1], vy=hit[2]), with_entity(st, idx, vx=miss[1], vy=miss[2]),
            dict(heading_on=hit[0], heading_off=miss[0], heading_change=dd(miss)))


def make_lateral(st, idx, inplay, traj):
    tr = make_trajectory(st, idx, inplay, traj)
    if tr is None:
        return None
    t0 = tr[0]
    b = t0["entities"][idx]
    s = math.hypot(b["vx"], b["vy"])
    nx, ny = -b["vy"] / s, b["vx"] / s
    for d in np.arange(0.05, 3.0, 0.05):
        for sg in (1, -1):
            cand = dict(b, x=b["x"] + sg * d * nx, y=b["y"] + sg * d * ny)
            if placeable(cand, st) and passes(bolt_gaps(traj, cand, st["ship"])):
                return t0, with_entity(st, idx, x=cand["x"], y=cand["y"], vx=b["vx"], vy=b["vy"]), dict(offset=float(sg * d))
    return None


def make_distance(st, idx, inplay, traj, rng):
    b = st["entities"][idx]
    if not inplay.ok(b["type"], b["vx"], b["vy"]):
        return None
    out = []
    for lo, hi in ((3, 7), (12, 18)):
        ok = None
        for t in rng.permutation(np.arange(lo, hi + 1)):
            cand = dict(b, x=traj[t - 1, 0] - t * b["vx"], y=traj[t - 1, 1] - t * b["vy"])
            if not placeable(cand, st):
                continue
            g = bolt_gaps(traj, cand, st["ship"])
            fh = LB.first_hit(g[None])[0]
            near = lo == 3
            if (near and fh <= 7 and g[:H8].min() <= -MARGIN) or (not near and fh >= 11 and g[:H8].min() >= MARGIN):
                ok = cand
                break
        if ok is None:
            return None
        out.append(with_entity(st, idx, x=ok["x"], y=ok["y"]))
    return out[0], out[1], dict(near_dist=math.hypot(out[0]["entities"][idx]["x"] - st["ship"]["x"], out[0]["entities"][idx]["y"] - st["ship"]["y"]),
                                far_dist=math.hypot(out[1]["entities"][idx]["x"] - st["ship"]["x"], out[1]["entities"][idx]["y"] - st["ship"]["y"]))


def make_meteor(st, idx, traj):
    """Meteor y only: the smallest shift that puts it on course within 8 steps, and the smallest that clears it for 40."""
    m = st["entities"][idx]
    on = off = None
    for d in np.arange(0.0, 4.0, 0.05):
        for sg in (1, -1):
            c = dict(m, y=m["y"] + sg * d)
            if not placeable(c, st):
                continue
            g = bolt_gaps(traj, c, st["ship"])
            if on is None and hits(g):
                on = c
            if off is None and passes(g):
                off = c
        if on is not None and off is not None:
            return with_entity(st, idx, y=on["y"]), with_entity(st, idx, y=off["y"]), dict(shift=float(abs(on["y"] - off["y"])))
    return None


def enemy_clear(st, e, traj):
    """The enemy (straight-line) keeps >= MARGIN box clearance from the drifting ship over 8 steps."""
    return LB.gaps(traj[:H8], LB._bolt_arrays([e]), st["ship"])[0].min() >= MARGIN


def make_aggression(st, idx, traj, rng):
    e, sh = st["entities"][idx], st["ship"]
    for j, o in enumerate(st["entities"]):          # no other visible enemy near the firing line (the label is this one's)
        if j != idx and o["type"] in LB.ENEMIES and not o["occluded"] and abs(o["y"] - sh["y"]) < o["ry"] + LB.SHOT_R + MARGIN:
            return None
    meteors = [m for m in st["entities"] if m["type"] == LB.METEOR and not m["occluded"]]
    on = dict(e, y=sh["y"] + rng.uniform(-0.3, 0.3))
    off = dict(e, y=sh["y"] + rng.choice([-1, 1]) * rng.uniform(1.4, 2.0))
    for c in (on, off):
        if not (placeable(c, st) and enemy_clear(st, c, traj) and not LB._lane_blocked(sh, c, meteors)):
            return None
    return with_entity(st, idx, y=on["y"]), with_entity(st, idx, y=off["y"]), dict(side="right" if e["x"] > sh["x"] else "left")


# ---------------------------------------------------------------------------------------------- text / checks
def line_index(st, idx, coords):
    """0-based index of entity idx's line among the object lines of serialize(st) (None if not listed)."""
    ents = visible_entities(st)
    tgt = st["entities"][idx]
    for i, e in enumerate(ents):
        if e is tgt:
            return i
    return None


def object_lines(text):
    lines = text.split("\n")
    i = next(j for j, l in enumerate(lines) if l.startswith("Your ship:"))
    return lines[i + 1:], lines[:i + 1]


def check_pair(src, tw, idx, kind, coords):
    """Gate 5 diff check for one twin against its source state. Returns a list of failures (empty = pass)."""
    bad = []
    if tw["ship"] != src["ship"] or tw["meta"] != src["meta"]:
        bad.append("ship/meta changed")
    if len(tw["entities"]) != len(src["entities"]):
        bad.append("entity count changed")
    for j, (a, b) in enumerate(zip(src["entities"], tw["entities"])):
        diff = {k for k in a if a[k] != b[k]}
        if j != idx and diff:
            bad.append(f"entity {j} changed {sorted(diff)}")
        if j == idx and not diff <= CHANGES[kind] | ({"vx", "vy"} if kind == "lateral" else set()):
            bad.append(f"target changed {sorted(diff)}")
    ts, tt = serialize(src, coords=coords), serialize(tw, coords=coords)
    (ls, hs), (lt, ht) = object_lines(ts), object_lines(tt)
    if hs != ht:
        bad.append("header lines differ")
    li = line_index(tw, idx, coords)
    if li is None:
        bad.append("target not listed")
    else:
        rest_s = sorted(l for i, l in enumerate(ls) if i != line_index(src, idx, coords))
        rest_t = sorted(l for i, l in enumerate(lt) if i != li)
        if rest_s != rest_t:
            bad.append("non-target lines differ")
        if kind in ("trajectory", "ram") and [l for i, l in enumerate(ls) if i != li] != [l for i, l in enumerate(lt) if i != li]:
            bad.append("trajectory twin reordered lines")
    return bad


def build(states, rows, coords, targets, seed):
    rng = np.random.default_rng(seed)
    inplay = InPlay(states)
    order = rng.permutation(len(states))
    out, made = [], {k: 0 for k in KINDS}
    for i in order:
        if all(made[k] >= targets[k] for k in KINDS):
            break
        st, row = states[i], rows[i]
        traj = stay_traj(st["ship"])
        sh = st["ship"]
        cands = []
        for j, e in enumerate(st["entities"]):
            if e["occluded"]:
                continue
            d = math.hypot(e["x"] - sh["x"], e["y"] - sh["y"])
            if e["type"] in LB.BOLTS and d <= 6.5 and other_bolts_quiet(st, j, traj):
                cands += [(k, j) for k in ("trajectory", "lateral", "distance")]
            quiet = not row["lab_bolt_threat_8"] and not (SCOPE["name"] == "collision" and row["lab_collision_threat_8"])
            if e["type"] in FLYERS and 2.0 <= abs(e["x"] - sh["x"]) <= 8.0 and quiet:
                cands.append(("aggression", j))
            if SCOPE["name"] == "collision" and d <= 6.5 and other_bolts_quiet(st, j, traj):
                if e["type"] in FLYERS:
                    cands.append(("ram", j))
                elif e["type"] == LB.METEOR and abs(e["x"] - sh["x"]) <= 5.0:
                    cands.append(("meteor", j))
        rng.shuffle(cands)
        used = set()
        for kind, j in cands:                     # at most one pair per kind per source state
            if kind in used or made[kind] >= targets[kind]:
                continue
            if kind in ("trajectory", "ram"):
                r = make_trajectory(st, j, inplay, traj)
            elif kind == "lateral":
                r = make_lateral(st, j, inplay, traj)
            elif kind == "distance":
                r = make_distance(st, j, inplay, traj, rng)
            elif kind == "meteor":
                r = make_meteor(st, j, traj)
            else:
                r = make_aggression(st, j, traj, rng)
            if r is None:
                continue
            used.add(kind)
            pid = f"{kind[:3]}{made[kind]:05d}" if kind != "meteor" else f"met{made[kind]:05d}"
            made[kind] += 1
            for tw_i, tw in enumerate(r[:2]):
                lab = LB.compute(tw, k=2)
                li = line_index(tw, j, coords)
                out.append(dict(pair_id=pid, kind=kind, twin=tw_i, level_seed=int(row["level_seed"]), step=int(row["step"]),
                                src=row["_src"], target=j, target_type=st["entities"][j]["name"], focus_line=li,
                                order=json.dumps(option_order(int(row["level_seed"]), int(row["step"]))),
                                state=json.dumps(tw), text=serialize(tw, coords=coords), info=json.dumps(r[2]),
                                **{f"lab_{k}": (json.dumps(v) if isinstance(v, list) else v) for k, v in lab.items()}))
    return pd.DataFrame(out), inplay, made


def check(df, states_by_key, inplay, coords):
    """Gate 5: (1) each twin differs from its source only in the intended fields (state and text); (2) the recomputed
    concept label is on in twin 0 and off in twin 1, for every pair; (3) every bolt velocity is in the in-play range."""
    diff_fail, label_fail, range_fail = [], [], []
    for r in df.itertuples():
        src = states_by_key[(r.src, r.level_seed, r.step)]
        tw = json.loads(r.state)
        if check_pair(src, tw, r.target, r.kind, coords):
            diff_fail.append(r.pair_id)
        lab = bool(getattr(r, "lab_" + concept(r.kind)))
        if lab != (r.twin == 0):
            label_fail.append(r.pair_id)
        e = tw["entities"][r.target]
        if e["type"] in LB.BOLTS + FLYERS and r.kind != "aggression" and not inplay.ok(e["type"], e["vx"], e["vy"]):
            range_fail.append(r.pair_id)
        if r.text != serialize(tw, coords=coords):
            diff_fail.append(r.pair_id)
    # the two twins of a pair must also share everything but the target
    for pid, g in df.groupby("pair_id"):
        a, b = (json.loads(s) for s in g.sort_values("twin").state)
        if check_pair(a, b, int(g.target.iloc[0]), g.kind.iloc[0], coords):
            diff_fail.append(pid)
    n = df.pair_id.nunique()
    return dict(pairs=n, diff_fail=sorted(set(diff_fail)), label_fail=sorted(set(label_fail)),
                range_fail=sorted(set(range_fail)),
                diff_pass=1 - len(set(diff_fail)) / n, label_pass=1 - len(set(label_fail)) / n,
                range_pass=1 - len(set(range_fail)) / n)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", action="append", required=True)
    ap.add_argument("--coords", default="rel")
    ap.add_argument("--out", required=True)
    ap.add_argument("--trajectory", type=int, default=4000)
    ap.add_argument("--lateral", type=int, default=1500)
    ap.add_argument("--distance", type=int, default=1500)
    ap.add_argument("--aggression", type=int, default=2000)
    ap.add_argument("--ram", type=int, default=0)
    ap.add_argument("--meteor", type=int, default=0)
    ap.add_argument("--scope", choices=("bolt", "collision"), default="bolt")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    SCOPE["name"] = a.scope
    assert a.scope == "collision" or a.ram == a.meteor == 0, "ram/meteor pairs need --scope collision"
    frames = []
    for s in a.src:
        d = pd.read_parquet(s)
        d["_src"] = s
        frames.append(d)
    d = pd.concat(frames, ignore_index=True)
    states = [json.loads(s) for s in d.state]
    rows = d.to_dict("records")
    bad_text = sum(serialize(st, coords=a.coords) != t for st, t in zip(states, d.text))
    assert bad_text == 0, f"{bad_text} logged texts do not re-serialize"
    targets = {k: getattr(a, k) for k in KINDS}
    df, inplay, made = build(states, rows, a.coords, targets, a.seed)
    key = {(r["_src"], int(r["level_seed"]), int(r["step"])): st for r, st in zip(rows, states)}
    chk = check(df, key, inplay, a.coords)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(a.out + ".parquet")
    info = {k: json.loads(v) for k, v in zip(df.pair_id, df["info"])}
    card = dict(src=a.src, coords=a.coords, scope=a.scope, seed=a.seed, margin=MARGIN, targets=targets, made=made,
                source_states=len(states), in_play=inplay.card(), checks={k: v for k, v in chk.items() if not k.endswith("fail")},
                failures={k: v[:20] for k, v in chk.items() if k.endswith("fail")},
                twins=len(df), balance={c: float(df["lab_" + c].mean()) for c in ("bolt_threat_8", "collision_threat_8", "enemy_aligned")},
                by_kind={k: dict(pairs=int(g.pair_id.nunique()),
                                 levels_heldout=int((g.level_seed >= 10000).sum() // 2),
                                 info_mean={f: float(np.mean([info[p][f] for p in g.pair_id.unique()]))
                                            for f in info[g.pair_id.iloc[0]] if isinstance(info[g.pair_id.iloc[0]][f], (int, float))})
                         for k, g in df.groupby("kind")})
    Path(a.out + ".json").write_text(json.dumps(card, indent=1))
    print(json.dumps(card, indent=1)[:4000])


if __name__ == "__main__":
    main()
