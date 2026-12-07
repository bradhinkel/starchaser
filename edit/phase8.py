"""Phase 8: bake the Phase 7 interventions into the weights and test them with NO hooks.

    python -m edit.phase8 algebra            # fp32: dense vs rank-1 build, undo, double reflection (no model behaviour)
    python -m edit.phase8 equiv              # fixed states: weights vs hook; picks fold / no-fold per program (pre-registered rule)
    python -m edit.phase8 list               # game conditions and whether each is done
    python -m edit.phase8 run [--only ID,..] # play the conditions on edited weights (resumable)
    python -m edit.phase8 eval               # Gate 8 tests -> runs/phase8/tests.json
    python -m edit.phase8 save [--only NAME] # alternate-tensor sets + full checkpoints + model cards (checkpoints/phase8/)

Programs and tests are pre-registered in tests/causal_tests.yaml (section `phase8`, Amendment 2). `run` and `equiv`
refuse unless that YAML is FROZEN and identical to HEAD (interp.phase7.spec). Edits are always built in fp32 from the
untouched tensors (edit.wsp), cast to the model dtype, and swapped in with WeightSwitch; the cached preamble prefix is
rebuilt under the edited weights (a weight edit, unlike the Phase 7 hook, also changes the preamble tokens).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
import yaml

from edit import wsp
from interp import phase7 as P7

OUT = Path("runs/phase8")
CKPT = Path("checkpoints/phase8")


# ------------------------------------------------------------------------------------------------ programs
def section(y) -> dict:
    """The phase8 section (Amendment 2), or with --section redo_r5 the redo's amendment6 (same shape; sets OUT, CKPT)."""
    global OUT, CKPT
    if P7.SECTION:
        a = y[P7.SECTION].get("amendment6")
        if not a:
            raise SystemExit(f"tests/causal_tests.yaml has no {P7.SECTION}.amendment6 (Phase 8 redo pre-registration)")
        OUT, CKPT = Path(a["out"]), Path(a["ckpt"])
        return a
    if "phase8" not in y:
        raise SystemExit("tests/causal_tests.yaml has no phase8 section (Amendment 2)")
    return y["phase8"]


def metric(y) -> str:
    return section(y).get("metric", "evasion_threatened")


def _hook_t1(P7t) -> float:
    return P7t["T1"].get("metric", P7t["T1"].get("evasion_threatened"))


def program_direction(y, prog):
    """-> (unit v as torch fp32, mu)"""
    if prog["dir"] == "random":
        from interp.steer import random_direction
        v, mu = random_direction(1024, prog["seed"]), y["directions"]["random"]["mu"][str(prog["seed"])]
    else:
        d = y["directions"][prog["dir"]]
        v, mu = np.load(d["file"]).astype(np.float32), float(d["mu"])
    v = torch.tensor(v, dtype=torch.float32)
    return v / v.norm(), float(mu)


def build(s, y, prog, fold=None) -> dict:
    """-> {param: tensor in model dtype} for one program (no hooks needed to run it)."""
    lay = wsp.layout_of(s.backbone)
    params = dict(s.backbone.named_parameters())
    L = int(section(y)["layer"])
    if prog.get("form") == "spec":                      # a hand/Fable-written local program
        return apply_spec(s, y, prog)
    v, mu = program_direction(y, prog)
    v = v.to(next(iter(params.values())).device)
    c = float(prog["c"])
    if c == -1.0:
        return wsp.reflect_stream(params, lay, v, L, c=mu, s=-1.0, out_dtype="model")
    fold = prog.get("fold", True) if fold is None else fold
    return wsp.scale_stream(params, lay, v, L, c=c, mu=mu, fold=fold, out_dtype="model")


def apply_spec(s, y, prog) -> dict:
    """Local program from a YAML spec (edit/specs/*.yaml): ops scale_out {name, s}, fold_in {name, s}, bias {layer, c}.
    fold_in finds its RMSNorm from the layout (input_layernorm for mixer readers, post_attention_layernorm for MLP)."""
    spec = yaml.safe_load(Path(prog["spec"]).read_text())
    lay = wsp.layout_of(s.backbone)
    params = dict(s.backbone.named_parameters())
    v, mu = program_direction(y, dict(dir=spec["direction"]))
    v = v.to(next(iter(params.values())).device)
    norm_of = {}
    for L in range(lay.n_layers):
        for nrm, rs in lay.layer_mats(L)["readers"].items():
            for r in rs:
                norm_of[r] = nrm
    out = {}
    get = lambda n: params[n].detach().float()
    for op in spec["ops"]:
        if op["op"] == "scale_out":
            out[op["name"]] = wsp.scale_out(get(op["name"]), v, float(op["s"]), is_embedding=op["name"] == lay.emb)
        elif op["op"] == "fold_in":
            out[op["name"]] = wsp.fold_in(get(op["name"]), get(norm_of[op["name"]]), v, float(op["s"]))
        elif op["op"] == "bias":
            c = mu if op.get("c", "mu") == "mu" else float(op["c"])
            out[lay.down_bias(int(op["layer"]))] = float(op.get("k", 2.0)) * c * v
        else:
            raise ValueError(op)
    return {n: (t.to(params[n].dtype) if n in params else t) for n, t in out.items()}


_SW = {}


@contextmanager
def weights(s, tensors: dict):
    """Run `s` on edited weights (no hooks); restores the untouched tensors and rebuilds the prefix on exit."""
    sw = _SW.setdefault(id(s), wsp.WeightSwitch(s.backbone))
    sw.add("_edit", tensors)
    sw.use("_edit")
    s.invalidate()
    try:
        yield
    finally:
        sw.use("base")
        sw.variants.pop("_edit", None)
        s.invalidate()
        torch.cuda.empty_cache()


def touched(tensors: dict, params: dict) -> dict:
    n_new = sum(t.numel() for k, t in tensors.items() if k not in params)
    return dict(n_tensors=len(tensors), n_params=int(sum(params[k].numel() for k in tensors if k in params)) + n_new,
                new_bias=[k for k in tensors if k not in params])


# ------------------------------------------------------------------------------------------------ algebra
def algebra():
    """Gate 8 algebra: (1) independent dense build == rank-1 build; (2) WeightSwitch restores the untouched tensors
    bitwise; (3) double reflection in fp32 restores the weights."""
    from interp import steer as ST
    y = P7.spec()
    s = ST.load_scorer("starpilot")
    lay = wsp.layout_of(s.backbone)
    params = dict(s.backbone.named_parameters())
    L = int(section(y)["layer"])
    v, mu = program_direction(y, section(y)["programs"]["fearless"])
    cpu = {n: p.detach().float().cpu() for n, p in params.items()}
    vc = v.cpu()
    rank1 = wsp.reflect_stream(cpu, lay, vc, L, c=mu, s=-1.0)
    # (1) dense: R = I - 2vv^T, readers W G R G^-1
    R = torch.eye(lay.d_model) - 2.0 * torch.outer(vc, vc)
    worst, worst_name, names = 0.0, None, []
    for n, t in rank1.items():
        if n not in cpu:
            continue
        names.append(n)
        T = cpu[n]
        if n == lay.emb:
            D = T @ R.T
        elif any(n == w for l in range(L + 1) for w in lay.layer_mats(l)["writers"]):
            D = R @ T
        else:
            nrm = next(nm for l in range(L + 1) for nm, rs in lay.layer_mats(l)["readers"].items() if n in rs)
            G = torch.diag(1.0 + cpu[nrm])
            D = T @ (G @ R @ torch.linalg.inv(G))
        d = float((D - t).abs().max() / (D.abs().max() + 1e-12))
        if d > worst:
            worst, worst_name = d, n
    expect = {lay.emb} | {w for l in range(L + 1) for w in lay.layer_mats(l)["writers"]} | \
        {r for l in range(L + 1) for rs in lay.layer_mats(l)["readers"].values() for r in rs}
    bias = rank1[lay.down_bias(L)]
    bias_diff = float((bias - 2.0 * mu * vc).abs().max())
    # (3) double reflection in fp32 (matrices; the bias is a new parameter, not composed)
    twice = wsp.reflect_stream({**cpu, **{k: t for k, t in rank1.items() if k in cpu}}, lay, vc, L, c=0.0, s=-1.0)
    dbl = max(float((twice[n] - cpu[n]).abs().max()) for n in twice if n in cpu)
    # (2) undo through WeightSwitch on the live model
    h0 = {n: hashlib.sha256(p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest() for n, p in params.items()}
    with weights(s, build(s, y, section(y)["programs"]["fearless"])):
        changed = sum(hashlib.sha256(p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest() != h0[n]
                      for n, p in params.items())
    h1 = {n: hashlib.sha256(p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest() for n, p in params.items()}
    restored = h0 == h1 and all(getattr(m, "bias", None) is None for n, m in s.backbone.named_modules() if n.endswith("mlp.down_proj"))
    out = dict(layer=L, mu=mu, n_tensors=len(names), same_tensor_set=set(names) == expect,
               max_rel_diff_dense_vs_rank1=worst, worst=worst_name, bias_max_abs_diff=bias_diff,
               dense_pass=worst < 1e-5 and bias_diff < 1e-5 and set(names) == expect,
               double_reflection_max_abs_diff=dbl, double_pass=dbl < 1e-5,
               tensors_changed_while_edited=int(changed), undo_bitwise=bool(restored), touched=touched(rank1, cpu))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "algebra.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out, indent=1, default=float))


# ------------------------------------------------------------------------------------------------ fixed states
def _kl(P0, P1):
    return float(np.mean(np.sum(P0 * (np.log(np.clip(P0, 1e-12, 1)) - np.log(np.clip(P1, 1e-12, 1))), 1)))


def equiv():
    """For each program: probabilities on the Phase 6 eval states with edited weights vs under the Phase 7 hook
    (post-preamble) and, for c = -1, vs the hook applied to every token including the preamble. For programs with a
    fold choice, the pre-registered rule picks the candidate with the lower mean KL(hook || weights) over all states."""
    from interp import steer as ST
    y = P7.spec()
    sec = section(y)
    L = int(sec["layer"])
    s = ST.load_scorer("starpilot")
    rows = ST.eval_states()
    P0 = ST.baseline_probs(s, "starpilot", rows)
    OUT.mkdir(parents=True, exist_ok=True)
    res, sel = {}, {}
    for name, prog in sec["programs"].items():
        if prog.get("form") == "spec" or name.startswith("random"):
            continue
        v, mu = program_direction(y, prog)
        c = float(prog["c"])
        mode, alpha = ("reflect", 1.0) if c == -1.0 else ("scale", c)
        with ST.steer_ctx(s, L, v.numpy(), mode, alpha, mu, "all"):
            Ph = ST.score_states(s, rows)
        r = dict(hook=ST.state_metrics(rows, Ph, P0))
        if c == -1.0:
            with ST.steer_ctx(s, L, v.numpy(), mode, alpha, mu, "all"):
                s.invalidate()                       # rebuild the preamble cache under the hook
                Pp = ST.score_states(s, rows)
            s.invalidate()
            r["hook_incl_preamble"] = ST.state_metrics(rows, Pp, P0)
            r["kl_hook_vs_hook_incl_preamble"] = _kl(Ph, Pp)
        cands = [True] if c == -1.0 else ([False] if c == 0 else [True, False])
        for fold in cands:
            with weights(s, build(s, y, prog, fold=fold)):
                Pw = ST.score_states(s, rows)
            key = "weights" if len(cands) == 1 else f"weights_fold{int(fold)}"
            r[key] = ST.state_metrics(rows, Pw, P0)
            r[key].update(kl_hook_vs_weights=_kl(Ph, Pw), max_abs_dp=float(np.abs(Ph - Pw).max()),
                          argmax_agree=float((Ph.argmax(1) == Pw.argmax(1)).mean()))
            if c == -1.0:
                r[key].update(kl_hook_incl_preamble_vs_weights=_kl(Pp, Pw),
                              max_abs_dp_vs_hook_incl_preamble=float(np.abs(Pp - Pw).max()),
                              argmax_agree_vs_hook_incl_preamble=float((Pp.argmax(1) == Pw.argmax(1)).mean()))
        if len(cands) > 1:
            sel[name] = bool(min(cands, key=lambda f: r[f"weights_fold{int(f)}"]["kl_hook_vs_weights"]))
        else:
            sel[name] = cands[0]
        res[name] = r
        print(name, json.dumps({k: (v_ if not isinstance(v_, dict) else {kk: v_[kk] for kk in v_ if kk.startswith(("kl", "max", "argmax", "evasion_threat_real", "fire_when_aligned_aligned", "calm_kl"))})
                                for k, v_ in r.items()}, default=float), flush=True)
    meta = dict(yaml_commit=P7._git("log", "-1", "--format=%H", "--", str(P7.YAML)), head=P7._git("rev-parse", "HEAD"))
    (OUT / "equiv.json").write_text(json.dumps(dict(meta, results=res), indent=1, default=float))
    (OUT / "selection.json").write_text(json.dumps(dict(meta, fold=sel), indent=1))
    print("selection (fold):", sel)


# ------------------------------------------------------------------------------------------------ games
def conditions(y) -> dict:
    sec = section(y)
    out = {}
    for cid, c in sec["conditions"].items():
        if cid == "w_random":
            for i, seed in enumerate(y["directions"]["random"]["seeds"]):
                out[f"w_random_{i}"] = dict(program=f"random_{i}", levels=c["levels"])
        else:
            out[cid] = dict(c)
    return out


def programs(y) -> dict:
    p = dict(section(y)["programs"])
    if "random" in p:
        r = p.pop("random")
        for i, seed in enumerate(y["directions"]["random"]["seeds"]):
            p[f"random_{i}"] = dict(dir="random", seed=seed, c=r["c"])
    return p


def _fold_choice(name, prog):
    if prog.get("form") == "spec" or float(prog.get("c", -1)) == -1.0:
        return None                                  # exact reflection or a hand-written spec: no fold choice
    if float(prog["c"]) == 0.0:
        return False                                 # c = 0 has no inverse (selection.json records False too)
    sel = OUT / "selection.json"
    if not sel.exists():
        raise SystemExit("run `edit.phase8 equiv` first: the fold choice is made on fixed states before any game")
    return json.loads(sel.read_text())["fold"][name]


def run(only=None, port=5741):
    from interp import steer as ST
    y = P7.spec()
    section(y)                                           # sets OUT for a redo section
    meta = dict(yaml_commit=P7._git("log", "-1", "--format=%H", "--", str(P7.YAML)), head=P7._git("rev-parse", "HEAD"))
    OUT.mkdir(parents=True, exist_ok=True)
    s = ST.load_scorer("starpilot")
    progs = programs(y)
    for cid, c in conditions(y).items():
        if only and cid not in only:
            continue
        js = OUT / f"{cid}.json"
        if js.exists():
            print(f"{cid}: done, skipped", flush=True)
            continue
        prog = progs[c["program"]]
        if prog.get("form") == "spec":                # Fable's local program: frozen in git before its game run
            sp = Path(prog["spec"])
            if not sp.exists():
                print(f"{cid}: {sp} not written yet, skipped", flush=True)
                continue
            if subprocess.run(["git", "ls-files", "--error-unmatch", str(sp)], capture_output=True).returncode or \
                    subprocess.run(["git", "diff", "--quiet", "HEAD", "--", str(sp)]).returncode:
                raise SystemExit(f"{sp} must be committed (unchanged at HEAD) before its game run")
        fold = _fold_choice(c["program"], prog)
        lv = P7.levels(y, c["levels"])
        t0 = time.time()
        T = build(s, y, prog, fold=fold)
        info = touched(T, dict(s.backbone.named_parameters()))
        print(f"{cid}: program {c['program']} fold {fold} levels {lv} ({info['n_tensors']} tensors)", flush=True)
        m = ST.game_condition(s, lv, port=port, log_path=str(OUT / f"{cid}.parquet"), allow_reserved=True, ctx=weights(s, T))
        del T
        m.update(meta, condition=cid, program=c["program"], spec=prog, fold=fold, touched=info, seconds=round(time.time() - t0, 1))
        js.write_text(json.dumps(m, default=float, indent=1))
        print(f"{cid}: {metric(y)} {m[metric(y)]:.3f} score {m['mean_score']:.2f} ({m['seconds']:.0f}s)", flush=True)


def _m8(cid, lv=None):
    from eval.metrics import compute
    import pandas as pd
    df = pd.read_parquet(OUT / f"{cid}.parquet")
    if lv:
        lo, hi = map(int, lv.split(":"))
        df = df[df.episode.between(lo, hi - 1)]
    return compute(df)


def evaluate():
    from interp import steer as ST
    y = P7.spec()
    sec = section(y)
    progs = programs(y)
    s = ST.load_scorer("starpilot")
    t = {}
    alg = json.loads((OUT / "algebra.json").read_text())
    t["G8_algebra"] = dict(dense=alg["dense_pass"], undo=alg["undo_bitwise"], double=alg["double_pass"],
                           passed=alg["dense_pass"] and alg["undo_bitwise"] and alg["double_pass"])
    P7t = json.loads((P7.OUT / "tests.json").read_text())
    tol, M = float(sec["tolerance"]), metric(y)
    h1 = _hook_t1(P7t)
    w1 = json.loads((OUT / "w_fearless.json").read_text())[M]
    t["W1"] = dict(metric=M, weights=w1, hook=h1, passed=w1 <= 0.25 and abs(w1 - h1) <= tol)
    cd = conditions(y).get("w_fearless_dial")
    if cd and (OUT / "w_fearless_dial.json").exists():          # W1b (redo, non-gating): the x-2 dial vs T1b's hook, same levels
        wb = json.loads((OUT / "w_fearless_dial.json").read_text())[M]
        hb, bb = P7._m(cd["hook_condition"])[M], P7._m(cd["base"])[M]
        t["W1b"] = dict(metric=M, weights=wb, hook=hb, base=bb, passed=wb <= 0.25 and abs(wb - hb) <= tol, gating=False)
    T = build(s, y, progs["fearless"])
    sp = {}
    for nm, base in (("heldout", "base_heldout"), ("training", "base_training")):
        sp[nm] = P7.specificity(s, y, base, None, ctx_fn=lambda: weights(s, T))
    del T
    h2 = P7t["T2"]
    t["W2"] = dict(weights=sp["heldout"], hook=dict(kl_calm=h2["kl_calm"], delta_fire_when_aligned=h2["delta_fire_when_aligned"]),
                   passed=abs(sp["heldout"]["kl_calm"] - h2["kl_calm"]) <= tol and
                   abs(sp["heldout"]["delta_fire_when_aligned"] - h2["delta_fire_when_aligned"]) <= tol)
    b50 = P7._m("base_heldout", P7.levels(y, "heldout_50"))[M]
    ev = [json.loads((OUT / f"w_random_{i}.json").read_text())[M] for i in range(len(y["directions"]["random"]["seeds"]))]
    t["W4"] = dict(metric=M, baseline_50=b50, evasion=ev, delta=[e - b50 for e in ev],
                   passed=min(ev) > 0.25 and max(abs(e - b50) for e in ev) <= 0.05)
    w7 = json.loads((OUT / "w_fearless_train.json").read_text())[M]
    t["W7"] = dict(T1_heldout=w1, T1_training=w7, kl_heldout=sp["heldout"]["kl_calm"], kl_training=sp["training"]["kl_calm"],
                   passed=abs(w1 - w7) <= 0.05 and abs(sp["heldout"]["kl_calm"] - sp["training"]["kl_calm"]) <= 0.05)
    # T11: weights vs hook per dial value, on the same levels
    t11 = {}
    for cid, c in conditions(y).items():
        ref = c.get("hook_condition")
        if not ref or c.get("base") or not (OUT / f"{cid}.json").exists():
            continue
        lv = P7.levels(y, c["levels"])
        mw, mh, mb = _m8(cid), P7._m(ref, lv), P7._m("base_heldout", lv)
        mt = c.get("t11_metric", M)
        dw, dh = mw[mt] - mb[mt], mh[mt] - mb[mt]
        t11[cid] = dict(metric=mt, delta_weights=dw, delta_hook=dh, diff=dw - dh, passed=abs(dw - dh) <= tol,
                        weights=mw[mt], hook=mh[mt], base=mb[mt], score_weights=mw["mean_score"], score_hook=mh["mean_score"])
    t["T11"] = dict(rows=t11, gating=False)
    if (OUT / "w_local.json").exists():
        ml = json.loads((OUT / "w_local.json").read_text())
        t["W_local"] = dict(metric=M, evasion=ml[M], hook=h1, gap=ml[M] - h1, touched=ml["touched"], gating=False)
        if "W1b" in t:
            t["W_local"].update(hook_t1b=t["W1b"]["hook"], gap_t1b=ml[M] - t["W1b"]["hook"])
    t["gate8"] = {k: t[k]["passed"] for k in ("G8_algebra", "W1", "W2", "W4", "W7")}
    (OUT / "tests.json").write_text(json.dumps(t, indent=1, default=float))
    print(json.dumps({k: (v.get("passed") if isinstance(v, dict) and "passed" in v else v) for k, v in t.items() if k != "T11"}, indent=1, default=float))
    print(json.dumps({k: dict(diff=round(v["diff"], 3), passed=v["passed"]) for k, v in t11.items()}, indent=1))


# ------------------------------------------------------------------------------------------------ save
def save(only=None):
    """For each program in phase8.save that passed its test: the touched tensors (+ new bias) as an alternate-tensor set,
    a full checkpoint (the original checkpoint dir with model.safetensors rewritten), and a model card with the program."""
    import shutil

    from safetensors.torch import load_file, save_file

    from interp import steer as ST
    y = P7.spec()
    sec = section(y)
    tests = json.loads((OUT / "tests.json").read_text())
    s = ST.load_scorer("starpilot")
    params = dict(s.backbone.named_parameters())
    src = Path(ST.MODELS["starpilot"])
    progs = programs(y)
    def passes(gate):                                     # a required test missing from tests.json counts as not passed
        return all((tests[g]["passed"] if g in tests else tests["T11"]["rows"].get(g, {}).get("passed", False)) for g in gate)
    for name, rule in sec["save"].items():
        if only and name not in only:
            continue
        gate = rule["requires"]
        if not passes(gate) and rule.get("fallback") and passes(rule["fallback"]["requires"]):
            print(f"{name}: {rule['program']} not passed ({gate}); using fallback {rule['fallback']['program']}")
            rule = rule["fallback"]
            gate = rule["requires"]
        if not passes(gate):
            print(f"{name}: not saved ({gate} not passed)")
            continue
        prog = progs[rule["program"]]
        T = build(s, y, prog, fold=_fold_choice(rule["program"], prog))
        out = CKPT / name
        if out.exists():
            shutil.rmtree(out)
        shutil.copytree(src, out / "full")
        sd = load_file(str(src / "model.safetensors"))
        key_of = {}
        for k in sd:
            for n in params:
                if k == n or k.endswith("." + n):
                    key_of[n] = k
        pre = key_of[wsp.layout_of(s.backbone).emb][: -len("embed_tokens.weight")]
        delta = {}
        for n, t in T.items():
            k = key_of.get(n, pre + n)
            sd[k] = t.detach().to(torch.bfloat16).cpu().contiguous()
            delta[k] = sd[k]
        extra = {k: v for k, v in delta.items() if k not in load_file(str(src / "model.safetensors"))}
        for k in extra:                                  # not in the stock architecture: kept out of model.safetensors
            sd.pop(k)
        save_file(sd, str(out / "full" / "model.safetensors"))
        save_file(extra, str(out / "full" / "extra_params.safetensors"))
        save_file(delta, str(out / "delta.safetensors"))
        info = touched(T, params)
        card = f"""# {name}

Weight-edited Kev 0.8B Starpilot pilot (StarChaser Run 1, Phase 8{' redo, ' + P7.SECTION if P7.SECTION else ''}). No hooks: the behaviour is in the weights.

- Base: `{src}` (sha256 of model.safetensors `{hashlib.sha256((src / 'model.safetensors').read_bytes()).hexdigest()[:16]}...`)
- Program: `{json.dumps(prog)}`, layer {sec['layer']}, fold {_fold_choice(rule['program'], prog)}
- Touched: {info['n_tensors']} tensors, {info['n_params']:,} parameters; new bias: {info['new_bias']}
- Test result: {json.dumps({g: (tests.get(g) or tests['T11']['rows'].get(g)) for g in gate}, default=float)[:1500]}
- `delta.safetensors` holds only the changed tensors (+ the new down_proj bias): load the base, then overwrite.
- The embedding is tied to the LM head in this architecture: the edited embedding also changes the (unused) LM head.
  Kev's pointer head (`head.pt`) is unchanged.
- **Load with `edit.phase8.load_edited(dir)`**, not a plain `from_pretrained`. The new bias on
  `layers.{sec['layer']}.mlp.down_proj` is not in the stock architecture: it is stored in `full/extra_params.safetensors`,
  and a plain load silently drops it (measured: evasion 0.73 instead of about 0.18 on 150 threat states for fearless).
"""
        (out / "MODEL_CARD.md").write_text(card)
        print(f"{name}: saved to {out} ({info['n_tensors']} tensors)")
        del T, sd, delta


def load_edited(path, dtype="bf16"):
    """-> KevScorer for a checkpoints/phase8/<name> directory: the full checkpoint plus its extra parameters (new biases),
    attached as WeightSwitch does. The preamble prefix is built after the bias is in place."""
    from safetensors.torch import load_file

    from harness.scorer import KevScorer, ScorerConfig
    from harness.serialize import preamble
    path = Path(path)
    s = KevScorer(ScorerConfig(run=str(path / "full"), dtype=dtype, max_state=4096))
    names = dict(s.backbone.named_parameters())
    extra = load_file(str(path / "full" / "extra_params.safetensors"))
    sw = wsp.WeightSwitch(s.backbone)
    sw.add("edited", {next(n for n in [k] + [k.split(".", i)[-1] for i in range(1, k.count(".") + 1)]
                           if n.startswith("layers.") or n in names): t for k, t in extra.items()})
    sw.use("edited")
    s.pt = preamble("rel") + "\n"
    s.invalidate()
    s.build_prefix(s.pt)
    return s


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["algebra", "equiv", "list", "run", "eval", "save"])
    ap.add_argument("--only", default=None)
    ap.add_argument("--section", default=None, help="redo section of the YAML, e.g. redo_r5 (uses its amendment6)")
    a = ap.parse_args(argv)
    P7.SECTION = a.section
    only = set(a.only.split(",")) if a.only else None
    if a.cmd == "algebra":
        algebra()
    elif a.cmd == "equiv":
        equiv()
    elif a.cmd == "list":
        y = P7.spec(check=False)
        for cid, c in conditions(y).items():
            print(("done " if (OUT / f"{cid}.json").exists() else "     ") + f"{cid:20s} {c}")
    elif a.cmd == "run":
        run(only)
    elif a.cmd == "eval":
        evaluate()
    elif a.cmd == "save":
        save(only)


if __name__ == "__main__":
    main()
