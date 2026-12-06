"""Phase 5 activation cache (model env, GPU).

    # 1. choose the cached step states (CPU, game env): writes <out>/steps.parquet
    python -m interp.cache select --src runs/dagger3rel/bc_heldout.parquet --src runs/dagger3rel/bc_trainlv.parquet \
        --n 20000 --out runs/phase5
    # 2. cache residuals (GPU): one model, one item set, chosen layers
    python -m interp.cache run --run checkpoints/dagger3rel/kev0.8b-starpilot-dagger3rel --tag starpilot \
        --items runs/phase5/steps.parquet --name steps --layers all --limit 5000 --out runs/phase5/cache

For every item it stores, per kept layer, the residual stream (output of decoder layer L) at 13 positions, fp16:
  pos 0      the <decide> token (the question's final token)
  pos 1..11  each option's closing </opt> token, in ACTION-ID order (0 left-down .. 10 fire-left), not request order
  pos 12     the last token of the focus line: for step states the most threatening visible bolt's line (or, with no
             visible bolt, the "Your ship" line; focus_kind says which); for pairs the changed entity's line
-> <out>/<tag>/<name>.resid.npy  [N, n_layers, 13, d]  (np.memmap, fp16)
   <out>/<tag>/<name>.meta.parquet  item id, labels, focus position, the model's probabilities (action-id order), argmax
   <out>/<tag>/<name>.json  layers, positions, shapes, sizes, model info, parity of probs vs KevScorer.score()
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

POS_NAMES = ["decide"] + [f"opt{a}" for a in range(11)] + ["focus"]


# ------------------------------------------------------------------------------------------------ selection (CPU)
def focus_of_step(st: dict) -> tuple[int, str]:
    """Object-line index of the most threatening visible bolt (labels.threat_bolt), or -1 (the ship line)."""
    from harness import labels as LB
    from harness.serialize import visible_entities
    lab = LB.compute(st, k=2)
    ram_or_meteor = lab["collision_threat_8"] and not lab["bolt_threat_8"]
    if lab["threat_bolt"] < 0 or ram_or_meteor:
        if lab["collision_threat_8"]:        # Phase 5 redo: no bolt threat, so focus on the earliest-colliding lethal object
            lethal = [e for e in st["entities"] if not e["occluded"] and e["type"] in LB.BOLTS + LB.ENEMIES + (LB.METEOR,)]
            fc = LB.first_hit(LB.gaps(LB.ship_traj(st["ship"], [], LB.H_TTC), LB._bolt_arrays(lethal), st["ship"]))
            tgt = lethal[int(np.argmin(fc))]
            for i, e in enumerate(visible_entities(st)):
                if e is tgt:
                    return i, "lethal"
        if lab["threat_bolt"] < 0:
            return -1, "ship"
    vb = [e for e in st["entities"] if not e["occluded"] and e["type"] in LB.BOLTS]
    tgt = vb[lab["threat_bolt"]]
    for i, e in enumerate(visible_entities(st)):
        if e is tgt:
            return i, "bolt"
    return -1, "ship"                 # the bolt is beyond the listed lines (never seen in practice; counted)


def select(a):
    frames = []
    for s in a.src:
        d = pd.read_parquet(s)
        d["src"] = s
        frames.append(d)
    d = pd.concat(frames, ignore_index=True)
    rng = np.random.default_rng(a.seed)
    on = d.lab_bolt_threat_8 | d.lab_enemy_aligned
    if "lab_collision_threat_8" in d:                                          # Phase 5 redo: collision-course fear scope
        on |= d.lab_collision_threat_8.astype(bool)
    must = d.index[on].to_numpy()                                              # keep every concept-on state
    rest = np.setdiff1d(d.index.to_numpy(), must)
    take = np.concatenate([must, rng.choice(rest, size=max(0, a.n - len(must)), replace=False)])
    d = d.loc[np.sort(take)].reset_index(drop=True)
    foc = [focus_of_step(json.loads(s)) for s in d.state]
    d["focus_line"] = [f for f, _ in foc]
    d["focus_kind"] = [k for _, k in foc]
    d["item"] = [f"s{i:06d}" for i in range(len(d))]
    d["order"] = d.order.map(lambda o: o if isinstance(o, str) else json.dumps(list(o)))
    keep = ["item", "src", "level_seed", "step", "action", "order", "text", "focus_line", "focus_kind", "state"] + \
        [c for c in d.columns if c.startswith("lab_")]
    Path(a.out).mkdir(parents=True, exist_ok=True)
    d[keep].to_parquet(f"{a.out}/steps.parquet")
    card = dict(src=a.src, seed=a.seed, n=len(d), heldout=int((d.level_seed >= 10000).sum()),
                bolt_threat_8=float(d.lab_bolt_threat_8.mean()), enemy_aligned=float(d.lab_enemy_aligned.mean()),
                bolt_near_3=float(d.lab_bolt_near_3.mean()),
                collision_threat_8=float(d.lab_collision_threat_8.mean()) if "lab_collision_threat_8" in d else None, focus_kind=d.focus_kind.value_counts().to_dict())
    Path(f"{a.out}/steps.json").write_text(json.dumps(card, indent=1))
    print(card)


# ------------------------------------------------------------------------------------------------ caching (GPU)
def line_end_token(tok, text: str, line_no: int) -> int:
    """Index (within user_tokens(text)) of the token holding the last character of text line `line_no`."""
    lines = text.split("\n")
    end = sum(len(l) + 1 for l in lines[:line_no]) + len(lines[line_no]) - 1
    offs = tok(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
    for t, (s, e) in enumerate(offs):
        if s <= end < e:
            return t
    raise ValueError("line end not on a token")


def run(a):
    import torch
    from harness.scorer import KevScorer, ScorerConfig
    from harness.schema import NAME_TO_ID, request
    from harness.serialize import preamble
    from interp.hooks import ResidualHooks
    from kev.model import rows_per_pass, user_tokens

    items = pd.read_parquet(a.items)
    if a.limit:
        items = items.iloc[: a.limit]
    if "item" not in items.columns:                                   # pairs: <pair_id>_<twin>
        items = items.assign(item=items.pair_id + "_" + items.twin.astype(str))
    s = KevScorer(ScorerConfig(run=a.run, dtype="bf16", max_state=a.max_state))
    L = len(ResidualHooks(s.backbone).layers)
    layers = list(range(L)) if a.layers == "all" else [int(x) for x in a.layers.split(",")]
    hooks = ResidualHooks(s.backbone)
    pt = preamble(a.coords) + "\n"
    s.build_prefix(pt)
    _, pids, cache = s._prefix
    P = len(pids)
    d = s.backbone.config.hidden_size
    out = Path(a.out) / a.tag
    out.mkdir(parents=True, exist_ok=True)
    arr = np.lib.format.open_memmap(str(out / f"{a.name}.resid.npy"), mode="w+", dtype=np.float16,
                                    shape=(len(items), len(layers), len(POS_NAMES), d))
    cur = {}

    def mk(Lr, slot):
        def fn(_m, _i, o):
            h = o[0] if isinstance(o, tuple) else o
            g = h[cur["bi"], cur["idx"]]                     # [b, 13, d]
            cur["buf"][:, slot] = g.to(torch.float16)
        return fn
    hnds = [hooks.layers[Lr].register_forward_hook(mk(Lr, j)) for j, Lr in enumerate(layers)]
    probs_all, n_bad_prefix, t0 = [], 0, time.perf_counter()
    try:
        for b0 in range(0, len(items), a.batch):
            part = items.iloc[b0: b0 + a.batch]
            reqs, foc = [], []
            for r in part.itertuples():
                reqs.append(request(r.text, json.loads(r.order)))
                ln = 2 if r.focus_line < 0 else 3 + int(r.focus_line)       # text lines: preamble, Step, ship, objects
                foc.append(1 + line_end_token(s.tok, r.text, ln))            # +1: the <state> token
            encs, keys = zip(*(s.encode(q) for q in reqs))
            rows = s.rows(encs)
            for rw, q in zip(rows, reqs):
                assert rw["ids"][:P] == pids, "preamble prefix mismatch"
                assert rw["ids"][1:1 + len(user_tokens(s.tok, q["state"]))] == user_tokens(s.tok, q["state"])
            idx = []
            for rw, k, f in zip(rows, keys, foc):
                by_id = {NAME_TO_ID[name]: p for name, p in zip(k, rw["opts"])}
                pos = [rw["decide"]] + [by_id[i] for i in range(11)] + [f]
                assert min(pos) >= P, "a cached position falls inside the shared preamble"
                idx.append([p - P for p in pos])
            chunk = rows_per_pass([r["ids"][P:] for r in rows], P)
            hs = []
            for c0 in range(0, len(rows), chunk):
                sub = rows[c0: c0 + chunk]
                cur["bi"] = torch.arange(len(sub), device=s.cfg.device)[:, None]
                cur["idx"] = torch.tensor(idx[c0: c0 + chunk], device=s.cfg.device)
                cur["buf"] = torch.empty((len(sub), len(layers), len(POS_NAMES), d), dtype=torch.float16, device=s.cfg.device)
                with torch.no_grad():
                    hh = s.model._rows_hidden([(r["ids"][P:], r["pos"][P:]) for r in sub], cache=cache, prefix_len=P)
                arr[b0 + c0: b0 + c0 + len(sub)] = cur["buf"].cpu().numpy()
                hs += hh
            for hh, rw, k in zip(hs, rows, keys):
                o = torch.tensor([x - P for x in rw["opts"]], device=hh.device)
                with torch.no_grad():
                    p = torch.softmax(s.model.head(hh[rw["decide"] - P], hh[o]).float(), -1).cpu().numpy()
                pa = np.zeros(11)
                for name, v in zip(k, p):
                    pa[NAME_TO_ID[name]] = v
                probs_all.append(pa)
            if (b0 // a.batch) % 200 == 0:
                print(f"{a.tag}/{a.name} {b0 + len(part)}/{len(items)} {time.perf_counter() - t0:.0f}s", flush=True)
    finally:
        for h in hnds:
            h.remove()
    arr.flush()
    probs = np.stack(probs_all)
    # parity: the same items through the plain scorer (no hooks) must give the same probabilities
    n_par = min(64, len(items))
    ref = s.score([request(r.text, json.loads(r.order)) for r in items.iloc[:n_par].itertuples()], prefix_text=pt)
    names = sorted(NAME_TO_ID, key=NAME_TO_ID.get)
    ref_p = np.stack([[dict(zip(o["keys"], o["probs"]))[n] for n in names] for o in ref])
    meta = items.drop(columns=[c for c in ("state", "text") if c in items.columns]).copy()
    meta["probs"] = [json.dumps([float(x) for x in p]) for p in probs]
    meta["argmax"] = probs.argmax(1)
    meta.to_parquet(out / f"{a.name}.meta.parquet")
    info = dict(run=a.run, tag=a.tag, items=a.items, name=a.name, n=len(items), layers=layers, positions=POS_NAMES,
                shape=list(arr.shape), dtype="float16", bytes=int(arr.nbytes), gib=round(arr.nbytes / 2**30, 2),
                prefix_tokens=P, coords=a.coords, wall_s=round(time.perf_counter() - t0, 1), model=s.info(),
                parity=dict(n=n_par, max_abs_dp=float(np.abs(ref_p - probs[:n_par]).max()),
                            argmax_agreement=float((ref_p.argmax(1) == probs[:n_par].argmax(1)).mean())))
    (out / f"{a.name}.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info))


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("select")
    p.add_argument("--src", action="append", required=True)
    p.add_argument("--n", type=int, default=20000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    p = sub.add_parser("run")
    p.add_argument("--run", required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--items", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--layers", default="all")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--coords", default="rel")
    p.add_argument("--max_state", type=int, default=4096)
    p.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    select(a) if a.cmd == "select" else run(a)


if __name__ == "__main__":
    main()
