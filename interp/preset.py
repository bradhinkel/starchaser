"""Preset search (tests/causal_tests.yaml, redo_r5.amendment4.preset_search, fear dial widened by amendment5).

Two dials at layer 13, scope all: fear (fear_calm, scale) applied before aim (aim_main, scale). A dial at c = 1 adds
no hook. Commands:
  check    two-hook player == single-direction player on 10000:10002 (implementation_check)
  search   play every grid point on search_levels           -> OUT/search/<point>.{json,parquet}
  select   apply the pre-registered selection rule           -> OUT/selection.json
  confirm  play the picks and the unsteered model on confirm_levels, paired differences -> OUT/confirm.json

  SC_CONFIG=configs/dagger5-kev0.8b.yaml SC_P5=runs/phase5r5 SC_P6=runs/phase6r5 \\
    PYTHONPATH=. envs/.venv-model/bin/python -m interp.preset {check|search|select|confirm}
"""
from __future__ import annotations

import argparse
import json
import time
from contextlib import ExitStack, nullcontext
from pathlib import Path

import numpy as np
import pandas as pd

from interp import phase7 as P7

phase7_section = "redo_r5"


def preset_spec(check=True):
    P7.SECTION = phase7_section
    y = P7.spec(check=check)                         # guards: yaml frozen and committed, sha256s, workspace, checkpoint
    r = __import__("yaml").safe_load(P7.YAML.read_text())[phase7_section]
    ps = dict(r["amendment4"]["preset_search"])
    ps.update(r["amendment5"]["preset_search"])
    return y, ps, Path(ps["out"])


def name(a, f):
    return f"aim{a:g}_fear{f:g}"


def grid(ps):
    return [(float(a), float(f)) for f in ps["dials"]["fear"]["c"] for a in ps["dials"]["aim"]["c"]]


def ctx(s, y, ps, a, f):
    """fear hook registered first, so it runs first (forward hooks run in registration order); aim sees its output."""
    from interp import steer as ST
    L, scope = y["intervention"]["layer"], y["intervention"]["scope"]
    st = ExitStack()
    for dial, c in (("fear", f), ("aim", a)):
        if c == 1.0:
            continue
        d = y["directions"][ps["dials"][dial]["dir"]]
        v = np.load(d["file"]).astype(np.float32)
        st.enter_context(ST.steer_ctx(s, L, v, "scale", c, d["mu"], scope))
    return st


def play(s, y, ps, a, f, lv, out: Path, port=5741):
    from interp import steer as ST
    js, pq = out.parent / f"{out.name}.json", out.parent / f"{out.name}.parquet"   # not with_suffix: names contain "1.5", "0.5"
    if js.exists():
        print(f"{out.name}: done, skipped", flush=True)
        return json.loads(js.read_text())
    t0 = time.time()
    m = ST.game_condition(s, lv, port=port, log_path=str(pq), allow_reserved=True,
                          ctx=ctx(s, y, ps, a, f))
    m.update(P7_meta(), aim=a, fear=f, seconds=round(time.time() - t0, 1))
    js.write_text(json.dumps(m, default=float, indent=1))
    print(f"{out.name}: score {m['mean_score']:.2f} steps {m['mean_steps']:.0f} {y['fear']} {m.get(y['fear'], float('nan')):.3f} "
          f"({m['seconds']:.0f}s)", flush=True)
    return m


def P7_meta():
    return dict(yaml_commit=P7._git("log", "-1", "--format=%H", "--", str(P7.YAML)), head=P7._git("rev-parse", "HEAD"))


def check():
    from interp import steer as ST
    y, ps, out = preset_spec()
    s = ST.load_scorer("starpilot")
    L, scope = y["intervention"]["layer"], y["intervention"]["scope"]
    res = {}
    for a, f in ((3.0, 1.0), (1.0, 0.5)):
        dial, c = ("aim", a) if a != 1.0 else ("fear", f)
        d = y["directions"][ps["dials"][dial]["dir"]]
        v = np.load(d["file"]).astype(np.float32)
        acts = []
        # built lazily: steer_ctx registers its hooks when called, so both must never exist at once
        mk = {"two_hook": lambda: ctx(s, y, ps, a, f), "single": lambda: ST.steer_ctx(s, L, v, "scale", c, d["mu"], scope)}
        for k in ("two_hook", "single"):
            p = out / "check" / f"{name(a, f)}_{k}.parquet"
            ST.game_condition(s, "10000:10002", port=5742, log_path=str(p), ctx=mk[k]())
            acts.append(pd.read_parquet(p)["action"].to_numpy())
        same = len(acts[0]) == len(acts[1]) and bool((acts[0] == acts[1]).all())
        res[name(a, f)] = dict(decisions=[len(x) for x in acts], identical=same)
        print(name(a, f), res[name(a, f)], flush=True)
    res["composition"] = composition(s, y, ps)
    print("composition", res["composition"], flush=True)
    (out / "check.json").write_text(json.dumps(res, indent=1))
    if not all(r.get("identical", r.get("ok")) for r in res.values()):
        raise SystemExit("implementation check failed: two-hook player differs from single-direction player")


def composition(s, y, ps, a=3.0, f=0.5, n=8):
    """Both dials on: the layer-13 output under the two hooks equals fear-then-aim applied by hand to the unsteered
    output (each step rounded to bf16, as the hooks do)."""
    import torch
    from interp import steer as ST
    from interp.hooks import ResidualHooks
    L = y["intervention"]["layer"]
    rows = ST.eval_states()[:n]
    hk = ResidualHooks(s.backbone)

    def cap(cm):
        with cm, hk.capture([L]) as c:
            ST.score_states(s, rows)
        return [t for t in c[L]]
    h0, h2 = cap(nullcontext()), cap(ctx(s, y, ps, a, f))
    err, scale = 0.0, 0.0
    for x, z in zip(h0, h2):
        h = x.to(torch.bfloat16)
        for dial, c in (("fear", f), ("aim", a)):
            d = y["directions"][ps["dials"][dial]["dir"]]
            v = torch.tensor(np.load(d["file"]).astype(np.float32)); v = v / v.norm()
            hf = h.float()
            hf = hf + (c - 1.0) * (hf @ v - d["mu"])[..., None] * v
            h = hf.to(torch.bfloat16)
        err = max(err, float((h.float() - z).abs().max()))
        scale = max(scale, float((z - x).abs().max()))
    return dict(states=len(rows), passes=len(h0), max_abs_err=err, max_abs_change=scale, ok=bool(err <= 0.02 * max(scale, 1e-6)))


def search():
    from interp import steer as ST
    y, ps, out = preset_spec()
    ck = json.loads((out / "check.json").read_text()) if (out / "check.json").exists() else {}
    if not ck or not all(r.get("identical", r.get("ok")) for r in ck.values()):
        raise SystemExit("run and pass `check` first")
    s = ST.load_scorer("starpilot")
    (out / "search").mkdir(parents=True, exist_ok=True)
    for a, f in grid(ps):
        play(s, y, ps, a, f, ps["search_levels"], out / "search" / name(a, f))


def select():
    y, ps, out = preset_spec(check=False)
    rows = []
    for a, f in grid(ps):
        m = json.loads((out / "search" / f"{name(a, f)}.json").read_text())
        rows.append(dict(point=name(a, f), aim=a, fear=f, **{k: m[k] for k in (
            "mean_score", "se_score", "finish_rate", "mean_steps", "lethal_deaths_per_1k", y["fear"], "fire_when_aligned",
            "kills_per_100")}))
    t = pd.DataFrame(rows)
    hs = t.sort_values("mean_score", ascending=False, kind="stable").iloc[0]
    lp = t.assign(neg_ld=-t.lethal_deaths_per_1k).sort_values(
        ["mean_steps", "neg_ld", "mean_score"], ascending=False, kind="stable").iloc[0]
    R = dict(rule=ps["selection"], search_levels=ps["search_levels"], table=rows,
             highest_score=dict(point=hs.point, aim=float(hs.aim), fear=float(hs.fear)),
             longest_play=dict(point=lp.point, aim=float(lp.aim), fear=float(lp.fear)))
    (out / "selection.json").write_text(json.dumps(R, default=float, indent=1))
    print(t.to_string(index=False))
    print("highest_score:", hs.point, " longest_play:", lp.point)


def confirm():
    from eval.metrics import episodes
    from interp import steer as ST
    y, ps, out = preset_spec()
    sel = json.loads((out / "selection.json").read_text())
    pts = {(1.0, 1.0)} | {(sel[k]["aim"], sel[k]["fear"]) for k in ("highest_score", "longest_play")}
    s = ST.load_scorer("starpilot")
    (out / "confirm").mkdir(parents=True, exist_ok=True)
    M = {name(a, f): play(s, y, ps, a, f, ps["confirm_levels"], out / "confirm" / name(a, f)) for a, f in sorted(pts)}
    ep = {n: episodes(pd.read_parquet(out / "confirm" / f"{n}.parquet")) for n in M}
    base = name(1.0, 1.0)
    R = dict(confirm_levels=ps["confirm_levels"], rule=ps["confirmation"], points={})
    for n in M:
        j = ep[base].join(ep[n], lsuffix="_b", rsuffix="_p", how="inner")
        pr = {}
        for k, col in (("score", "score"), ("steps", "steps")):
            dd = j[f"{col}_p"] - j[f"{col}_b"]
            pr[k] = dict(mean=float(dd.mean()), se=float(dd.std(ddof=1) / np.sqrt(len(dd))) if n != base else 0.0, n=len(dd))
        R["points"][n] = dict(metrics={k: M[n][k] for k in ("mean_score", "se_score", "finish_rate", "mean_steps",
                                                             "lethal_deaths_per_1k", y["fear"], "fire_when_aligned",
                                                             "kills_per_100")}, paired_vs_unsteered=pr)
    for obj, k in (("highest_score", "score"), ("longest_play", "steps")):
        n = sel[obj]["point"]
        p = R["points"][n]["paired_vs_unsteered"][k]
        ok = n != base and p["mean"] > 0 and p["mean"] >= 2 * p["se"]
        R[obj] = dict(picked=n, objective=k, paired=p, confirmed_better=bool(ok), preset=n if ok else base)
    (out / "confirm.json").write_text(json.dumps(R, default=float, indent=1))
    print(json.dumps({k: R[k] for k in ("highest_score", "longest_play")}, default=float, indent=1))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["check", "search", "select", "confirm"])
    a = p.parse_args(argv)
    {"check": check, "search": search, "select": select, "confirm": confirm}[a.cmd]()


if __name__ == "__main__":
    main()
