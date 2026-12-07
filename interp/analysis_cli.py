"""Phase 6 toolbox (ported from pac_man/interp/analysis_cli.py to Kev + Starpilot). Every command prints JSON and
appends it to $SC_P6/results.jsonl (default runs/phase6; see interp/workspace.py). Directions: $SC_P6/dirs/NAME.{npy,json}.

Positions (13 cached per item): decide | opt0..opt10 (closing token of each option, ACTION-ID order:
0 left-down 1 left 2 left-up 3 down 4 stay 5 up 6 right-down 7 right 8 right-up 9 fire-right 10 fire-left) | focus
(last token of the threatening bolt's line / the changed entity's line in pairs / the ship line when no bolt).
Cached layers: see `info`. Item sets: steps (real states) | pairs (twins) | pool (both). --tag starpilot|base.

CPU (cache):
  info
  probe        --label L --layer N --pos P [--items pool] [--kind K] [--subset 'col==v&col2==w'] [--save NAME]
  probe-sweep  --label L --pos P [--items ...] [--kind ...] [--subset ...]
  baseline     --label L [--items ...] [--kind ...] [--subset ...] [--k 12] [--no-mlp]     (input baseline)
  diff-means   --kind K[,K2...] (trajectory lateral distance aggression ram meteor) --layer N --pos P [--save NAME]
  pair-auroc   --dir NAME --kind K [--layer N --pos P] [--split test|all]
  axis-cosine  --pos P [--method diff-means|probe]      fear vs aggression cosine at every cached layer
  cosine       --dir NAME [--to-dir NAME2]              default: vs the pointer head's q and k projection rows
  top-states   --dir NAME [--items steps] [--k 10]      highest/lowest projections, with a rendered sheet
GPU (laptop is fine):
  states       baseline state metrics for --tag
  ablate       --dir NAME [--layer N] [--on states|games] [--levels 10000:10050]
  steer        --dir NAME --mode reflect|scale|add [--alpha A] [--layer N] [--c C] [--on ...] [--levels ...]
  random-control --layer N --mode ablate|reflect|add [--alpha A] [--n 10] [--on states]
  patch        --kind K --layer N --pos P[,P2...] [--n 200]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from interp import probe as PB  # noqa: E402
from interp import workspace as WS  # noqa: E402

LOG = WS.P6 / "results.jsonl"


def _dump(obj):
    obj = {"cmd": " ".join(sys.argv[1:]), "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "workspace": {"config": WS.CONFIG, "phase5": str(WS.P5)}, **obj}
    s = json.dumps(obj, indent=1, default=lambda x: float(x) if np.isscalar(x) else str(x))
    print(s)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a") as f:
        f.write(json.dumps(json.loads(s)) + "\n")


def _r(x, n=4):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), n)


def cmd_info(a):
    c = PB.Cache(a.tag, "pool")
    m = c.meta
    lab = [k for k in m.columns if k.startswith("lab_") and m[k].dtype == bool]
    _dump(dict(layers=c.layers, positions=c.positions, d=int(c.parts[0][0].shape[-1]), n_steps=int((m.set == "steps").sum()),
               n_twins=int((m.set == "pairs").sum()), kinds=m.kind.value_counts().to_dict(),
               bool_labels={k[4:]: _r(m[k].mean()) for k in lab}, model=c.info.get("model")))


def cmd_probe(a):
    c = PB.Cache(a.tag, a.items)
    r = PB.probe(c, a.label, a.layer, a.pos, a.subset, a.kind, C=a.C, carry=not a.no_carry)
    if a.save:
        PB.save_direction(a.save, r, dict(method="probe", tag=a.tag, items=a.items))
    r.pop("direction")
    _dump(r)


def cmd_probe_sweep(a):
    c = PB.Cache(a.tag, a.items)
    rows = []
    for L in c.layers:
        r = PB.probe(c, a.label, L, a.pos, a.subset, a.kind, C=a.C, carry=False)
        rows.append(dict(layer=L, auroc=_r(r["auroc"]), control=_r(r["control_auroc"]), selectivity=_r(r["selectivity"])))
    best = max(rows, key=lambda x: x["auroc"] or 0)
    _dump(dict(label=a.label, pos=a.pos, items=a.items, kind=a.kind, subset=a.subset, tag=a.tag, best=best, layers=rows))


def cmd_baseline(a):
    from interp.baseline import baseline
    c = PB.Cache(a.tag, a.items)
    _dump(baseline(c, a.label, a.subset, a.kind, k=a.k, mlp=not a.no_mlp))


def cmd_diff_means(a):
    c = PB.Cache(a.tag, "pairs")
    r = PB.diff_means(c, a.kind, a.layer, a.pos)
    if a.save:
        PB.save_direction(a.save, r, dict(method="diff-means", tag=a.tag, items="pairs"))
    r.pop("direction")
    _dump(r)


def _lp(a, info):
    return (a.layer if getattr(a, "layer", None) is not None else info["layer"],
            a.pos if getattr(a, "pos", None) else info["pos"])


def cmd_pair_auroc(a):
    v, info = PB.load_direction(a.dir)
    L, P = _lp(a, info)
    c = PB.Cache(a.tag, "pairs")
    _dump(dict(dir=a.dir, **PB.pair_auroc(c, v, L, P, a.kind, a.split)))


def cmd_axis_cosine(a):
    c = PB.Cache(a.tag, "pool" if a.method == "probe" else "pairs")
    rows = []
    for L in c.layers:
        if a.method == "probe":
            f = PB.probe(c, "bolt_threat_8", L, a.pos, carry=False)
            g = PB.probe(c, "enemy_aligned", L, a.pos, carry=False)
        else:
            f = PB.diff_means(c, "trajectory", L, a.pos)
            g = PB.diff_means(c, "aggression", L, a.pos)
        rows.append(dict(layer=L, cosine=_r(float(f["direction"] @ g["direction"])),
                         fear_score=_r(f.get("auroc", f.get("test_twin_auroc"))),
                         aggr_score=_r(g.get("auroc", g.get("test_twin_auroc")))))
    _dump(dict(method=a.method, pos=a.pos, tag=a.tag, layers=rows,
               note="fear = bolt_threat_8 (probe) or trajectory pairs (diff-means); aggression = enemy_aligned or "
                    "aggression pairs. score = held-out AUROC (probe) or test twin AUROC (diff-means)"))


def _head(tag):
    p = Path(f"{WS.P6}/head_{tag}.npz")
    if not p.exists():
        from interp.steer import load_scorer
        s = load_scorer(tag)
        h = s.model.head
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez(p, q=h.q.weight.detach().float().cpu().numpy(), k=h.k.weight.detach().float().cpu().numpy())
    z = np.load(p)
    return z["q"], z["k"]


def cmd_cosine(a):
    v, info = PB.load_direction(a.dir)
    if a.to_dir:
        w, _ = PB.load_direction(a.to_dir)
        _dump(dict(dir=a.dir, to=a.to_dir, cosine=float(v @ w)))
        return
    out = dict(dir=a.dir, layer=info.get("layer"), pos=info.get("pos"), tag=a.tag)
    for name, Wm in zip(("q", "k"), _head(a.tag)):
        cos = Wm @ v / np.linalg.norm(Wm, axis=1)
        Qm, _ = np.linalg.qr(Wm.T)                        # orthonormal basis of the row space
        out[f"head_{name}"] = dict(max_abs_cos=_r(np.abs(cos).max()), argmax_row=int(np.abs(cos).argmax()),
                                   frac_norm2_in_rowspace=_r(float(np.sum((Qm.T @ v) ** 2))),
                                   rowspace_dim=int(Wm.shape[0]), d=int(Wm.shape[1]))
        rnd = np.random.default_rng(0).standard_normal((200, Wm.shape[1]))
        rnd /= np.linalg.norm(rnd, axis=1, keepdims=True)
        out[f"head_{name}"]["random_dir_frac_rowspace_mean"] = _r(float(np.mean(np.sum((rnd @ Qm) ** 2, 1))))
        out[f"head_{name}"]["random_dir_max_abs_cos_mean"] = _r(float(np.mean(np.abs(rnd @ (Wm / np.linalg.norm(Wm, axis=1, keepdims=True)).T).max(1))))
    out["note"] = ("Kev scores option i by k(h_opt_i) . q(h_decide) at the last layer. max_abs_cos is against each of the "
                   "256 projection rows; frac_norm2_in_rowspace is the share of the direction the head can read at all "
                   "(compare with the random-direction means). The gate is |cos| <= 0.2 with every row.")
    _dump(out)


def cmd_top_states(a):
    import pandas as pd
    v, info = PB.load_direction(a.dir)
    L, P = _lp(a, info)
    c = PB.Cache(a.tag, a.items)
    proj = c.x(L, P) @ v
    src = {"steps": [WS.P5 / "steps.parquet"], "pairs": [WS.P5 / "pairs.parquet"],
           "pool": [WS.P5 / "steps.parquet", WS.P5 / "pairs.parquet"], "deaths": [WS.P5 / "deaths.parquet"]}[a.items]
    items = pd.concat([pd.read_parquet(s, columns=["text", "state"]) for s in src], ignore_index=True)
    order = np.argsort(proj)
    labs = [k for k in ("bolt_threat_8", "collision_threat_8", "bolt_near_3", "enemy_aligned", "enemy_engageable_8")
            if "lab_" + k in c.meta]

    def show(i):
        return dict(proj=_r(proj[i]), item=str(c.meta.get("item", c.meta.index.to_series()).iloc[i]), kind=c.meta.kind.iloc[i],
                    labels={k: bool(c.meta["lab_" + k].iloc[i]) for k in labs},
                    text="\n".join(items.text.iloc[i].split("\n")[1:9]))
    hi, lo = list(order[::-1][: a.k]), list(order[: a.k])
    sheet = Path(f"{WS.P6}/top_{a.dir}_{a.items}.png")
    spec = Path(f"{WS.P6}/top_{a.dir}_{a.items}.json")
    spec.parent.mkdir(parents=True, exist_ok=True)
    spec.write_text(json.dumps([dict(title=f"{'HIGH' if j < len(hi) else 'LOW'} {proj[i]:.2f}\n"
                                     + " ".join(k for k in labs if c.meta['lab_' + k].iloc[i]), state=items.state.iloc[i])
                                for j, i in enumerate(hi + lo)]))
    rend = subprocess.run([str(Path.home() / ".local/bin/micromamba"), "run", "-n", "starchaser-game", "python", "-m",
                           "interp.render", str(spec), str(sheet)], capture_output=True, text=True, cwd=ROOT,
                          env={"PYTHONPATH": str(ROOT), "MAMBA_ROOT_PREFIX": str(Path.home() / "micromamba"),
                               "PATH": "/usr/bin:/bin", "HOME": str(Path.home())})
    _dump(dict(dir=a.dir, layer=L, pos=P, items=a.items, proj_mean=_r(proj.mean()), proj_sd=_r(proj.std()),
               label_rate_top_decile={k: _r(c.meta["lab_" + k].to_numpy(bool)[order[-len(order) // 10:]].mean()) for k in labs},
               label_rate_bottom_decile={k: _r(c.meta["lab_" + k].to_numpy(bool)[order[: len(order) // 10]].mean()) for k in labs},
               sheet=str(sheet) if rend.returncode == 0 else f"render failed: {rend.stderr[-300:]}",
               highest=[show(i) for i in hi], lowest=[show(i) for i in lo]))


# ------------------------------------------------------------------------------------------------ GPU commands
_S = {}


def _scorer(tag):
    if tag not in _S:
        from interp.steer import load_scorer
        _S[tag] = load_scorer(tag)
    return _S[tag]


def _cond(a, layer=None, v=None, mode=None, alpha=1.0, c=0.0, log=None):
    from interp import steer as ST
    s = _scorer(a.tag)
    if a.on == "games":
        return ST.game_condition(s, a.levels, layer, v, mode, alpha, c, log_path=log, scope=getattr(a, "scope", "all"))
    return ST.state_condition(s, a.tag, layer, v, mode, alpha, c, scope=getattr(a, "scope", "all"))


def _base_games(a):
    p = Path(f"{WS.P6}/games_baseline_{a.tag}_{a.levels.replace(':', '-')}.json")
    if p.exists():
        return json.loads(p.read_text())
    m = _cond(a, log=str(p.with_suffix(".parquet")))
    p.write_text(json.dumps(m, default=float))
    return m


KEYS_STATES = ["evasion_threat_real", "evasion_threat_twin", "evasion_safe_twin", "evasion_near", "fire_when_aligned_aligned",
               "fire_when_aligned_aligned_twin", "fire_when_aligned_offset_twin", "pursuit_engage", "calm_kl", "calm_action_change",
               # collision scope (redo, Amendment 3); skipped when a run lacks them
               "evasion_collision_collision_real", "evasion_collision_ram_real", "evasion_collision_threat_twin",
               "evasion_collision_ram_twin", "evasion_collision_lethal_near"]
KEYS_GAMES = ["mean_score", "mean_steps", "finish_rate", "evasion_threatened", "evasion_near", "accepted_ttc", "bolt_deaths_per_1k",
              "pursuit_rate", "fire_when_aligned", "fire_rate", "kills_per_100", "stay_rate", "n_threat",
              "evasion_collision", "evasion_collision_near", "lethal_deaths_per_1k"]


def _delta(base, new):
    keys = KEYS_GAMES if "mean_score" in base else KEYS_STATES
    return {k: _r(new.get(k, np.nan) - base.get(k, np.nan)) for k in keys if k in base and k in new}


def _baseline(a):
    return _base_games(a) if a.on == "games" else _cond(a)


def _c_for(a, info):
    return float(a.c) if a.c is not None else float(info.get("midpoint_c", 0.0))


def cmd_states(a):
    a.on = "states"
    _dump(dict(tag=a.tag, **_cond(a)))


def _run_dir(a, mode, alpha):
    v, info = PB.load_direction(a.dir)
    L = a.layer if a.layer is not None else info["layer"]
    c = _c_for(a, info)
    base = _baseline(a)
    sc = "" if a.scope == "all" else f"_{a.scope}"
    log = f"{WS.P6}/games_{a.dir}_{mode}_{alpha}_L{L}{sc}.parquet" if a.on == "games" else None
    new = _cond(a, L, v, mode, alpha, c, log=log)
    _dump(dict(dir=a.dir, layer=L, mode=mode, alpha=alpha, c=c, scope=a.scope, on=a.on, tag=a.tag, levels=a.levels if a.on == "games" else None,
               delta=_delta(base, new), baseline={k: _r(base[k]) for k in base if not isinstance(base[k], (dict, str))},
               intervened={k: _r(new[k]) for k in new if not isinstance(new[k], (dict, str))}, n=new.get("n")))


def cmd_ablate(a):
    _run_dir(a, "ablate", 0.0)


def cmd_steer(a):
    _run_dir(a, a.mode, a.alpha)


def cmd_random_control(a):
    from interp.steer import mean_projection, random_direction
    s = _scorer(a.tag)
    d = s.backbone.config.hidden_size
    base = _baseline(a)
    runs = []
    for k in range(a.n):
        v = random_direction(d, 1000 + k)
        c = mean_projection(v, a.layer, a.tag) if a.mode in ("ablate", "reflect") else 0.0
        new = _cond(a, a.layer, v, a.mode, a.alpha, c)
        runs.append(dict(seed=1000 + k, c=_r(c), delta=_delta(base, new)))
    keys = runs[0]["delta"].keys()
    _dump(dict(layer=a.layer, mode=a.mode, alpha=a.alpha, on=a.on, tag=a.tag, n=a.n, runs=runs,
               max_abs_delta={k: _r(max(abs(r["delta"][k] or 0) for r in runs)) for k in keys}))


def cmd_patch(a):
    from interp.steer import patch
    _dump(dict(tag=a.tag, **patch(_scorer(a.tag), a.tag, a.kind, a.layer, a.pos.split(","), n=a.n)))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def add(name, fn, *specs):
        s = sub.add_parser(name)
        s.set_defaults(fn=fn)
        s.add_argument("--tag", default="starpilot", choices=["starpilot", "base"])
        for flags, kw in specs:
            s.add_argument(*flags, **kw)
        return s
    LAB = (["--label"], dict(required=True))
    LAYER = (["--layer"], dict(type=int, required=True))
    LAYER_OPT = (["--layer"], dict(type=int, default=None))
    POS = (["--pos"], dict(required=True))
    POS_OPT = (["--pos"], dict(default=None))
    ITEMS = (["--items"], dict(default="pool", choices=["steps", "pairs", "pool", "deaths"]))
    KIND = (["--kind"], dict(default=None))
    SUB = (["--subset"], dict(default=None))
    C = (["--C"], dict(type=float, default=0.05))
    DIR = (["--dir"], dict(required=True))
    ON = [(["--on"], dict(default="states", choices=["states", "games"])), (["--levels"], dict(default="10000:10050")),
          (["--c"], dict(default=None)), (["--scope"], dict(default="all", choices=["all", "options"]))]
    add("info", cmd_info)
    add("probe", cmd_probe, LAB, LAYER, POS, ITEMS, KIND, SUB, C, (["--save"], dict(default=None)),
        (["--no-carry"], dict(action="store_true")))
    add("probe-sweep", cmd_probe_sweep, LAB, POS, ITEMS, KIND, SUB, C)
    add("baseline", cmd_baseline, LAB, ITEMS, KIND, SUB, (["--k"], dict(type=int, default=12)),
        (["--no-mlp"], dict(action="store_true")))
    add("diff-means", cmd_diff_means, (["--kind"], dict(required=True, help="pair kind(s), comma-separated to pool: trajectory, lateral, distance, aggression, ram, meteor")),
        LAYER, POS, (["--save"], dict(default=None)))
    add("pair-auroc", cmd_pair_auroc, DIR, (["--kind"], dict(required=True)), LAYER_OPT, POS_OPT,
        (["--split"], dict(default="test", choices=["test", "train", "all"])))
    add("axis-cosine", cmd_axis_cosine, POS, (["--method"], dict(default="diff-means", choices=["diff-means", "probe"])))
    add("cosine", cmd_cosine, DIR, (["--to-dir"], dict(default=None)))
    add("top-states", cmd_top_states, DIR, LAYER_OPT, POS_OPT, (["--items"], dict(default="steps", choices=["steps", "pairs", "pool", "deaths"])),
        (["--k"], dict(type=int, default=10)))
    add("states", cmd_states)
    add("ablate", cmd_ablate, DIR, LAYER_OPT, *ON)
    add("steer", cmd_steer, DIR, (["--mode"], dict(required=True, choices=["reflect", "scale", "add"])),
        (["--alpha"], dict(type=float, default=1.0)), LAYER_OPT, *ON)
    add("random-control", cmd_random_control, LAYER, (["--mode"], dict(required=True, choices=["ablate", "reflect", "add"])),
        (["--alpha"], dict(type=float, default=1.0)), (["--n"], dict(type=int, default=10)), *ON)
    add("patch", cmd_patch, (["--kind"], dict(required=True)), LAYER, POS, (["--n"], dict(type=int, default=200)))
    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
