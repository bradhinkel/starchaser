"""Phase 7b runner and evaluator for the pre-registered causal tests in tests/causal_tests.yaml.

    python -m interp.phase7 list                     # conditions and whether each is done
    python -m interp.phase7 run [--only ID,ID]       # play the conditions (resumable: done ones are skipped)
    python -m interp.phase7 eval                     # T1..T10, X1, X2, XC -> runs/phase7/tests.json
    python -m interp.phase7 smoke                    # baseline (no steering) on levels 10000-10001: plumbing check

The redo on DAgger round 5 adds `--section redo_r5` (tests/causal_tests.yaml, Amendments 3 and 4) and needs the redo
workspace: SC_CONFIG=configs/dagger5-kev0.8b.yaml SC_P5=runs/phase5r5 SC_P6=runs/phase6r5. It then reads directions,
conditions and the test mapping from redo_r5.amendment4, writes to runs/phase7r5, checks the checkpoint file's sha256,
and uses the primary fear metric (evasion_collision) and near metric (evasion_collision_near) in place of the bolt ones.

`run` refuses unless the YAML is FROZEN, tracked by git and identical to HEAD, and every direction file matches its
pre-registered sha256. Each condition's json records the YAML commit and the repo HEAD it ran against.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

YAML = Path("tests/causal_tests.yaml")
OUT = Path("runs/phase7")
SECTION = None           # set by --section
FIRST_RUN_TC = dict(T1="fear_c-1", T2="fear_c-1",
                    T3=dict(conditions=["base_heldout", "fear_c0.5", "fear_c0", "fear_c-0.5", "fear_c-1"], c=[1, 0.5, 0, -0.5, -1]),
                    T5="near_c-1", T6="fear_c2", T7="fear_c-1_train", T8="aggr_c8", T9="aggr_c-4",
                    T10=["fear_c-1", "fear_c-0.5", "aggr_c-4", "aggr_c8"], X1="fear_c-0.5",
                    X2=dict(condition="fear_sub3", control="ctl_sub3"),
                    XC={"ctl_fear_c-1": "fear_c-1", "ctl_fear_c-0.5": "fear_c-0.5", "ctl_aggr_c-4": "aggr_c-4",
                        "ctl_aggr_c8": "aggr_c8", "ctl_sub3": "fear_sub3"})


def _git(*a) -> str:
    return subprocess.run(["git", *a], capture_output=True, text=True, check=True).stdout.strip()


def spec(check=True) -> dict:
    """The effective spec: the top-level sections, or with SECTION the redo's amendment4 overrides, plus
    tc (test -> conditions), fear / fear2 / near metric names."""
    global OUT
    y = yaml.safe_load(YAML.read_text())
    y["tc"], y["fear"], y["fear2"], y["near"] = FIRST_RUN_TC, "evasion_threatened", None, "evasion_near"
    if SECTION:
        r = y[SECTION]
        a = r["amendment4"]
        for k in ("directions", "conditions", "intervention"):
            y[k] = a[k]
        y["tc"], y["model"] = a["test_conditions"], r["model"]
        if "amendment5" in r:                    # Amendment 5: T1b conditions (second attempt at T1), run and scored separately
            y["conditions"] = {**y["conditions"], **r["amendment5"]["conditions"]}
            y["t1b"] = r["amendment5"]["tests"]["T1b"]
        y["fear"], y["fear2"], y["near"] = r["primary_fear_metric"], r["secondary_fear_metric"], r["near_metric"]
        OUT = Path(a["out"])
        from interp import workspace as WS
        if WS.CONFIG != r["model"]["config"] or WS.models()["starpilot"] != r["model"]["checkpoint"]:
            raise SystemExit(f"workspace {WS.describe()} does not match {SECTION}.model; set SC_CONFIG/SC_P5/SC_P6")
        if check:
            f = Path(r["model"]["checkpoint"]) / "model.safetensors"
            if hashlib.sha256(f.read_bytes()).hexdigest() != a["model_file_sha256"]:
                raise SystemExit(f"{f}: sha256 mismatch with {SECTION}.amendment4.model_file_sha256")
    if check:
        if y.get("status") != "FROZEN":
            raise SystemExit(f"{YAML} status is {y.get('status')!r}, not FROZEN")
        try:
            _git("ls-files", "--error-unmatch", str(YAML))
        except subprocess.CalledProcessError:
            raise SystemExit(f"{YAML} is not tracked by git: commit it before any steering run")
        if subprocess.run(["git", "diff", "--quiet", "HEAD", "--", str(YAML)]).returncode:
            raise SystemExit(f"{YAML} differs from HEAD: commit (as an amendment) before running")
        for n, d in y["directions"].items():
            if "file" in d and hashlib.sha256(Path(d["file"]).read_bytes()).hexdigest() != d["sha256"]:
                raise SystemExit(f"direction {n}: sha256 mismatch with the pre-registration")
    return y


def levels(y, key) -> str:
    return key if ":" in key else y["play"]["levels"][key]   # a named set, or a literal "lo:hi" (Amendment 5)


def conditions(y) -> dict:
    out = {}
    for cid, c in y["conditions"].items():
        if cid.startswith("random_"):
            for i, seed in enumerate(y["directions"]["random"]["seeds"]):
                out[f"random_{i}"] = dict(dir="random", seed=seed, form=c["form"], c=c["c"], levels=c["levels"])
        else:
            out[cid] = dict(c)
    return out


def direction(y, c):
    """-> (v [d] or [k,d], mu scalar or list)"""
    if c.get("dir") is None:
        return None, None
    if c["dir"] == "random":
        from interp.steer import random_direction
        return random_direction(1024, c["seed"]), y["directions"]["random"]["mu"][str(c["seed"])]
    d = y["directions"][c["dir"]]
    return np.load(d["file"]).astype(np.float32), d["mu"]


def mode_of(c):
    if c.get("form") == "reflect":
        return "reflect", 1.0
    if c.get("form") == "scale":
        return "scale", float(c["c"])
    if c.get("form") == "subspace_ablate":
        return "ablate", 0.0
    return None, 1.0


def run(only=None, port=5731):
    from interp import steer as ST
    y = spec()
    meta = dict(yaml_commit=_git("log", "-1", "--format=%H", "--", str(YAML)), head=_git("rev-parse", "HEAD"))
    OUT.mkdir(parents=True, exist_ok=True)
    s = ST.load_scorer("starpilot")
    L, scope = y["intervention"]["layer"], y["intervention"]["scope"]
    for cid, c in conditions(y).items():
        if only and cid not in only:
            continue
        js = OUT / f"{cid}.json"
        if js.exists():
            print(f"{cid}: done, skipped", flush=True)
            continue
        v, mu = direction(y, c)
        mode, alpha = mode_of(c)
        lv = levels(y, c["levels"])
        t0 = time.time()
        print(f"{cid}: dir {c.get('dir')} {mode} {alpha} mu {mu if not isinstance(mu, list) else 'k=' + str(len(mu))} levels {lv}", flush=True)
        m = ST.game_condition(s, lv, L if v is not None else None, v, mode, alpha, mu if mu is not None else 0.0, port=port,
                              log_path=str(OUT / f"{cid}.parquet"), scope=scope, allow_reserved=True)
        m.update(meta, condition=cid, spec=c, layer=L, scope=scope, seconds=round(time.time() - t0, 1))
        js.write_text(json.dumps(m, default=float, indent=1))
        print(f"{cid}: {y['fear']} {m.get(y['fear'], float('nan')):.3f} score {m['mean_score']:.2f} ({m['seconds']:.0f}s)", flush=True)


# ------------------------------------------------------------------------------------------------ evaluation
def _log(cid, lv=None):
    df = pd.read_parquet(OUT / f"{cid}.parquet")
    if lv:
        lo, hi = map(int, lv.split(":"))
        df = df[df.episode.between(lo, hi - 1)]
    return df


def _m(cid, lv=None):
    from eval.metrics import compute
    return compute(_log(cid, lv))


def per_level(df, fear="evasion_threatened"):
    from eval.metrics import _evasive
    df = df.reset_index(drop=True)
    if fear == "evasion_collision":
        ev, thr = _evasive(df, "lab_collision_miss_dist"), df.lab_collision_threat_8.to_numpy(bool)
    else:
        ev, thr = _evasive(df), df.lab_bolt_threat_8.to_numpy(bool)
    al = df.lab_enemy_aligned.to_numpy(bool)
    ok = ((df.action.to_numpy() == 9) & df.lab_enemy_aligned_right.to_numpy(bool)) | \
         ((df.action.to_numpy() == 10) & df.lab_enemy_aligned_left.to_numpy(bool))
    g = pd.DataFrame(dict(ep=df.episode, ev=np.where(thr, ev, np.nan), fa=np.where(al, ok, np.nan)))
    return g.groupby("ep").agg(fear=("ev", "mean"), aggr=("fa", "mean"))


def specificity(s, y, base_cid, c, n=2000, seed=0, ctx_fn=None):
    """T2: no-bolt decisions of a baseline log re-scored without and with the condition's intervention.
    KL on n random no-bolt decisions; fire-when-aligned on up to n no-bolt decisions with an enemy aligned."""
    from interp import steer as ST
    df = _log(base_cid)
    df = df[~df.lab_bolt_present.to_numpy(bool)].reset_index(drop=True)
    df["order"] = [o if isinstance(o, str) else json.dumps(list(o)) for o in df.order]
    rng = np.random.default_rng(seed)
    al_all = np.flatnonzero(df.lab_enemy_aligned.to_numpy(bool))
    ia = np.sort(rng.choice(al_all, min(n, len(al_all)), replace=False)) if len(al_all) else al_all
    ir = np.sort(rng.choice(len(df), min(n, len(df)), replace=False))
    v, mu = direction(y, c) if c is not None else (None, None)
    mode, alpha = mode_of(c) if c is not None else (None, 1.0)
    out = {}
    for name, idx in (("random", ir), ("aligned", ia)):
        sub = df.iloc[idx]
        P0 = ST.score_states(s, sub)
        with (ctx_fn() if ctx_fn else ST.steer_ctx(s, y["intervention"]["layer"], v, mode, alpha, mu, y["intervention"]["scope"])):
            P1 = ST.score_states(s, sub)
        out[name] = (sub, P0, P1)
    sub, P0, P1 = out["random"]
    eps = 1e-12
    kl = float(np.mean(np.sum(P0 * (np.log(P0 + eps) - np.log(P1 + eps)), 1)))
    sa, A0, A1 = out["aligned"]
    R, Lf = sa.lab_enemy_aligned_right.to_numpy(bool), sa.lab_enemy_aligned_left.to_numpy(bool)

    def fwa(P):
        a = P.argmax(1)
        return float((((a == 9) & R) | ((a == 10) & Lf)).mean()) if len(P) else math.nan
    return dict(n_states=len(sub), n_aligned=len(sa), kl_calm=kl, fire_when_aligned_base=fwa(A0),
                fire_when_aligned_steered=fwa(A1), delta_fire_when_aligned=fwa(A1) - fwa(A0),
                action_change=float((P0.argmax(1) != P1.argmax(1)).mean()))


def evaluate():
    from scipy.stats import spearmanr

    from interp import steer as ST
    y = spec(check=False)
    C, tc, F, F2, NR = conditions(y), y["tc"], y["fear"], y["fear2"], y["near"]
    H100, H50 = levels(y, "heldout_100"), levels(y, "heldout_50")
    done = {cid for cid in C if (OUT / f"{cid}.json").exists()}
    M = {cid: _m(cid) for cid in done}
    b = M.get("base_heldout")
    R = dict(fear_metric=F, secondary_fear_metric=F2, near_metric=NR, section=SECTION)

    def d(cid, k, base=b):
        return M[cid][k] - base[k]

    def with2(r, fn):            # the secondary (bolt-only) fear metric beside the primary one, for continuity
        if F2:
            r[f"secondary_{F2}"] = fn(F2)
        return r
    t1 = tc["T1"]
    if {t1, "base_heldout"} <= done:
        R["T1"] = with2(dict(condition=t1, metric=M[t1][F], baseline=b[F], passed=M[t1][F] <= 0.25),
                        lambda k: dict(steered=M[t1][k], baseline=b[k]))
    s = None
    for base_cid, cond, key in (("base_heldout", tc["T2"], "T2"), ("base_training", tc["T7"], "T2_training")):
        if base_cid in done:
            s = s or ST.load_scorer("starpilot")
            r = specificity(s, y, base_cid, C[cond])
            r["passed"] = r["kl_calm"] <= 0.05 and abs(r["delta_fire_when_aligned"]) <= 0.05
            R[key] = r
    dose, cs = tc["T3"]["conditions"], tc["T3"]["c"]
    if set(dose) <= done:
        ev = [_m(cid, H100)[F] for cid in dose]
        rho = float(spearmanr(cs, ev).statistic)
        R["T3"] = with2(dict(conditions=dose, c=cs, metric=ev, spearman=rho, passed=rho >= 0.9 - 1e-9),   # Amendment 1 tolerance
                        lambda k: [_m(cid, H100)[k] for cid in dose])
    rnd = [f"random_{i}" for i in range(10)]
    if set(rnd) | {"base_heldout"} <= done:
        b50 = _m("base_heldout", H50)
        ev = [M[r][F] for r in rnd]
        dl = [e - b50[F] for e in ev]
        R["T4"] = with2(dict(baseline_50=b50[F], metric=ev, delta=dl, passed=min(ev) > 0.25 and max(abs(x) for x in dl) <= 0.05),
                        lambda k: [M[r][k] - b50[k] for r in rnd])
    t5 = tc["T5"]
    if {t5, t1, "base_heldout"} <= done:
        dn, df_ = d(t5, F), d(t1, F)
        R["T5"] = with2(dict(delta_near=dn, delta_fear=df_, passed=abs(dn) < abs(df_)), lambda k: dict(near=d(t5, k), fear=d(t1, k)))
    t6 = tc["T6"]
    if {t6, "base_heldout"} <= done:
        R["T6"] = dict(condition=t6, metric=NR, delta=d(t6, NR), passed=d(t6, NR) >= 0.2, gating=False)
    t7 = tc["T7"]
    if {t7, "base_training"} <= done and "T1" in R and "T2" in R and "T2_training" in R:
        et = M[t7][F]
        R["T7"] = dict(T1_training=et, T1_heldout=R["T1"]["metric"], T2_kl_training=R["T2_training"]["kl_calm"],
                       T2_kl_heldout=R["T2"]["kl_calm"],
                       passed=abs(et - R["T1"]["metric"]) <= 0.05 and abs(R["T2_training"]["kl_calm"] - R["T2"]["kl_calm"]) <= 0.05)
    t8, t9 = tc["T8"], tc["T9"]
    if {t8, "base_heldout"} <= done:
        R["T8"] = dict(condition=t8, delta_pursuit=d(t8, "pursuit_rate"), delta_engagement_range=d(t8, "engagement_range"),
                       delta_fire_when_aligned=d(t8, "fire_when_aligned"), delta_score=d(t8, "mean_score"),
                       passed=d(t8, "pursuit_rate") >= 0.2 and d(t8, "engagement_range") < 0, gating=False)
    if {t9, "base_heldout"} <= done:
        R["T9"] = with2(dict(condition=t9, delta_pursuit=d(t9, "pursuit_rate"), delta_fire_when_aligned=d(t9, "fire_when_aligned"),
                             delta_fire_rate=d(t9, "fire_rate"), delta_fear=d(t9, F), delta_score=d(t9, "mean_score"),
                             passed=d(t9, "fire_when_aligned") <= -0.15 and d(t9, "fire_rate") < 0 and abs(d(t9, F)) <= 0.05,
                             gating=False), lambda k: d(t9, k))
    t10 = tc["T10"]
    if set(t10) | {"base_heldout"} <= done:
        pb = per_level(_log("base_heldout"), F)
        sd = dict(fear=float(pb.fear.std()), aggr=float(pb.aggr.std()))
        rows = {}
        for cid in t10:
            pc = per_level(_log(cid), F)
            off = "aggr" if cid.startswith("fear") else "fear"
            dlt = float(pc[off].mean() - pb[off].mean())
            rows[cid] = dict(off_axis=off, delta=dlt, sd=sd[off], delta_over_sd=dlt / sd[off], ok=abs(dlt) <= 0.3 * sd[off])
        R["T10"] = dict(rows=rows, passed=all(r["ok"] for r in rows.values()), gating=False)
    keys = [k for k in (F, F2, NR, "evasion_near", "mean_score", "finish_rate", "mean_steps", "fire_rate", "fire_when_aligned",
                        "lethal_deaths_per_1k") if k]
    keys = list(dict.fromkeys(keys))
    x1 = tc["X1"]
    if {x1, "base_heldout"} <= done:
        R["X1"] = dict(condition=x1, **{k: d(x1, k) for k in keys})
    x3 = tc.get("X3")
    if x3 and {x3["condition"], "base_heldout"} <= done:
        R["X3"] = dict(condition=x3["condition"], gating=False, **{k: d(x3["condition"], k) for k in keys})
    x2, x2c = tc["X2"]["condition"], tc["X2"]["control"]
    if {x2, x2c, "base_heldout"} <= done:
        R["X2"] = dict(delta=d(x2, F), delta_control=d(x2c, F),
                       passed=d(x2, F) <= -0.2 and abs(d(x2c, F)) <= 0.05, gating=False)
    xk = list(dict.fromkeys(keys + ["pursuit_rate"]))
    R["XC"] = {ctl: dict(condition=cond, delta_condition={k: d(cond, k) for k in xk}, delta_control={k: d(ctl, k) for k in xk})
               for ctl, cond in tc["XC"].items() if {ctl, cond, "base_heldout"} <= done}
    mk = ["episodes", "mean_score", "se_score", "finish_rate", "mean_steps", "n_threat", "evasion_threatened", "evasion_near",
          "accepted_ttc", "bolt_deaths_per_1k", "pursuit_rate", "fire_when_aligned", "engagement_range", "kills_per_100",
          "fire_rate", "stay_rate", "n_collision", "evasion_collision", "evasion_collision_near", "lethal_deaths_per_1k"]
    R["metrics"] = {cid: {k: M[cid][k] for k in mk if k in M[cid]} for cid in sorted(done)}
    gate = ["T1", "T2", "T3", "T4", "T5", "T7"]
    R["gate7_tests_passed"] = {t: R[t]["passed"] if t in R else None for t in gate}
    (OUT / "tests.json").write_text(json.dumps(R, default=float, indent=1))
    print(json.dumps({k: v.get("passed") if isinstance(v, dict) and "passed" in v else None for k, v in R.items()
                      if k not in ("metrics", "fear_metric", "secondary_fear_metric", "near_metric", "section")}, indent=1))


def evaluate_t1b():
    """Amendment 5: T1b, the second attempt at T1 (fearless dial x-2 on 10700-10899). Writes OUT/t1b.json; tests.json
    (and T1's failure) is left as it is."""
    y = spec(check=False)
    t = y["t1b"]
    m, b = _m(t["condition"]), _m(t["baseline"])
    keys = [y["fear"], y["fear2"], y["near"], "mean_score", "finish_rate", "mean_steps", "lethal_deaths_per_1k",
            "fire_when_aligned", "n_collision"]
    R = dict(test="T1b", condition=t["condition"], baseline_condition=t["baseline"], rule=t["pass"],
             metric=m[y["fear"]], passed=bool(m[y["fear"]] <= 0.25),
             steered={k: m[k] for k in keys}, baseline={k: b[k] for k in keys})
    (OUT / "t1b.json").write_text(json.dumps(R, default=float, indent=1))
    print(json.dumps(R, default=float, indent=1))


def smoke():
    from interp import steer as ST
    s = ST.load_scorer("starpilot")
    m = ST.game_condition(s, "10000:10002", port=5739, log_path="runs/phase7_smoke/base.parquet")
    print(json.dumps({k: m[k] for k in ("episodes", "decisions", "mean_score", "evasion_threatened")}, default=float))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["list", "run", "eval", "eval-t1b", "smoke"])
    p.add_argument("--only", default=None)
    p.add_argument("--section", default=None, help="redo section of the YAML, e.g. redo_r5")
    a = p.parse_args(argv)
    global SECTION
    SECTION = a.section
    if a.cmd == "list":
        y = spec(check=False)
        for cid, c in conditions(y).items():
            print(f"{'done' if (OUT / f'{cid}.json').exists() else '    '}  {cid:16s} {c}")
    elif a.cmd == "run":
        run(a.only.split(",") if a.only else None)
    elif a.cmd == "eval":
        evaluate()
    elif a.cmd == "eval-t1b":
        evaluate_t1b()
    else:
        smoke()


if __name__ == "__main__":
    main()
