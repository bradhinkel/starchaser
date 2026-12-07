"""Phase 8 toolbox for Fable: read Kev 0.8B's weights along a direction and try local weight programs on fixed states.
Every command prints JSON. GPU, model env. No games (the local program's one game run is done by the orchestrator).

WEIGHTS (read)
  weights ls --layer N                  readers/writers of layer N (and the embedding), shapes, block type
  weights read --name W [--dir fear_main]
                                        writer: |v^T W| relative to |W| (how strongly it writes along v), top singular
                                        values of W; reader: |W G v| (how strongly it reads v through its norm gain)
  weights write-profile [--dir fear_main] [--n 200]
                                        per layer and block (embedding, mixer, mlp): mean projection of the block's
                                        OUTPUT on v at opt4 (stay), the mean over the 11 option tokens and decide, for
                                        real threat states vs calm states (Phase 6 eval states), and the threat-calm gap.
                                        Also the residual stream's projection after each layer. Shows where fear is written.
EDITS (fixed states only)
  edit try --spec S.yaml [--name NAME]  build the spec (ops below) in fp32 from the untouched weights, run the Phase 6 eval
                                        states with it (NO hooks), and compare with the reference: the Phase 7 hook
                                        (fear_main reflect at layer 13, centre mu) on the same states. Reports
                                        KL(hook || edit), argmax agreement, evasion_threat_real, calm_kl vs the unedited
                                        model, fire_when_aligned, and tensors/parameters touched. Appended to
                                        runs/phase8/fable/results.jsonl.
  edit reference                        the same report for the exact reference edit (reflect_stream 0..13 + 2 mu v).

Spec YAML (edit/specs/NAME.yaml):
  name: NAME
  direction: fear_main
  ops:
    - {op: scale_out, name: layers.12.mlp.down_proj.weight, s: -1}     # writer: W <- (I + (s-1) v v^T) W (embedding: right side)
    - {op: fold_in,  name: layers.13.mlp.gate_proj.weight, s: -1}      # reader: W <- W G (I + (s-1) v v^T) G^-1 (its RMSNorm gain G)
    - {op: bias, layer: 13, c: mu, k: 2}                                # new bias k * c * v on layers.13.mlp.down_proj (c: mu or a number)
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from edit import phase8 as P8
from edit import wsp
from interp import phase7 as P7

FOUT = Path("runs/phase8/fable")
REF = "fearless"           # the reference program the edit is compared with (--ref)


def _dump(o):
    print(json.dumps(o, indent=1, default=float), flush=True)


def _setup():
    """SC_SECTION=redo_r5 selects the redo (its amendment6 programs, runs/phase8r5/fable); else the first run."""
    import os
    global FOUT
    from interp import steer as ST
    P7.SECTION = os.environ.get("SC_SECTION") or None
    y = P7.spec(check=False)
    P8.section(y)
    FOUT = P8.OUT / "fable"
    s = ST.load_scorer("starpilot")
    return ST, y, s


def _v(y, name, device):
    v, mu = P8.program_direction(y, dict(dir=name))
    return v.to(device), mu


# ------------------------------------------------------------------------------------------------ weights
def cmd_ls(a):
    _, _, s = _setup()
    lay = wsp.layout_of(s.backbone)
    P = dict(s.backbone.named_parameters())
    m = lay.layer_mats(a.layer)
    _dump(dict(layer=a.layer, block="full_attention" if a.layer in lay.full_attn else "linear_attention (Gated DeltaNet)",
               writers={n: list(P[n].shape) for n in m["writers"]},
               readers={nrm: {r: list(P[r].shape) for r in rs} for nrm, rs in m["readers"].items()},
               embedding={lay.emb: list(P[lay.emb].shape)}, d_model=lay.d_model, n_layers=lay.n_layers))


def cmd_read(a):
    _, y, s = _setup()
    lay = wsp.layout_of(s.backbone)
    P = dict(s.backbone.named_parameters())
    W = P[a.name].detach().float()
    v, _ = _v(y, a.dir, W.device)
    out = dict(name=a.name, shape=list(W.shape), fro=float(W.norm()))
    writers = {w for l in range(lay.n_layers) for w in lay.layer_mats(l)["writers"]}
    norm_of = {r: nrm for l in range(lay.n_layers) for nrm, rs in lay.layer_mats(l)["readers"].items() for r in rs}
    if a.name == lay.emb:
        p = W @ v
        out.update(kind="embedding", rms_row_proj=float(p.pow(2).mean().sqrt()), max_abs_row_proj=float(p.abs().max()),
                   frac_energy_along_v=float(p.pow(2).sum() / W.pow(2).sum()))
    elif a.name in writers:
        r = v @ W
        out.update(kind="writer", norm_vT_W=float(r.norm()), rel=float(r.norm() / W.norm()),
                   frac_energy_along_v=float(r.pow(2).sum() / W.pow(2).sum()), random_dir_expectation=1.0 / W.shape[0])
    elif a.name in norm_of:
        G = 1.0 + P[norm_of[a.name]].detach().float()
        r = W @ (G * v)
        out.update(kind="reader", norm=norm_of[a.name], norm_W_Gv=float(r.norm()), rel=float(r.norm() / W.norm()))
    else:
        out.update(kind="other")
    sv = torch.linalg.svdvals(W if W.shape[0] <= 4096 else W[:4096]).cpu().numpy()
    out["top_singular_values"] = [float(x) for x in sv[:5]]
    _dump(out)


def cmd_write_profile(a):
    from harness.schema import NAME_TO_ID, request
    ST, y, s = _setup()
    lay = wsp.layout_of(s.backbone)
    dev = next(s.backbone.parameters()).device
    v, mu = _v(y, a.dir, dev)
    rows = ST.eval_states()
    rng = np.random.default_rng(0)
    groups = {}
    thr = "collision_real" if P7.SECTION else "threat_real"   # redo: fear = any lethal object on a collision course
    opt = 10 if P7.SECTION else 4                              # the direction's read position (redo fear_main: opt10)
    for g in (thr, "calm"):
        idx = np.flatnonzero(rows["g_" + g].to_numpy(bool))
        groups[g] = rng.choice(idx, min(a.n, len(idx)), replace=False)
    layers = s.backbone.layers
    cap = {}

    def mk(key):
        def f(mod, inp, out):
            o = out[0] if isinstance(out, tuple) else out
            cap[key] = (o[0].float() @ v).detach()
        return f
    hs = [s.backbone.embed_tokens.register_forward_hook(mk(("emb", -1)))]
    for l, layer in enumerate(layers):
        mixer = layer.self_attn if l in lay.full_attn else layer.linear_attn
        hs += [mixer.register_forward_hook(mk(("mixer", l))), layer.mlp.register_forward_hook(mk(("mlp", l))),
               layer.register_forward_hook(mk(("resid", l)))]
    acc = {}
    try:
        for g, idx in groups.items():
            for i in idx:
                r = rows.iloc[int(i)]
                cap.clear()
                sc = s.score([request(r.text, json.loads(r.order))], prefix_text=s.pt)[0]
                off = sc["prefix_tokens"]
                by_id = {NAME_TO_ID[n]: p - off for n, p in zip(sc["keys"], sc["opt_pos"])}
                opts = [by_id[k] for k in range(11)]
                pos = {f"opt{opt}": [by_id[opt]], "opts": opts, "decide": [sc["decide_pos"] - off]}
                for key, pr in cap.items():
                    for pn, pp in pos.items():
                        acc.setdefault((key, pn, g), []).append(float(pr[pp].mean()))
    finally:
        for h in hs:
            h.remove()
    out = []
    for key in sorted({k for k, _, _ in acc}, key=lambda k: (k[1], ["emb", "mixer", "mlp", "resid"].index(k[0]))):
        row = dict(block=key[0], layer=key[1])
        for pn in (f"opt{opt}", "opts", "decide"):
            t, c = np.mean(acc[(key, pn, thr)]), np.mean(acc[(key, pn, "calm")])
            row[pn] = dict(threat=round(t, 3), calm=round(c, 3), gap=round(t - c, 3))
        out.append(row)
    _dump(dict(direction=a.dir, mu=mu, n_per_group=a.n, note="block = that block's output (what it ADDS to the stream) "
               "projected on v; resid = the stream after the layer; gap = threat - calm", profile=out))


# ------------------------------------------------------------------------------------------------ edits
_REF = {}


def _reference_probs(ST, y, s, rows):
    if REF not in _REF:
        p = FOUT / ("hook_probs.npy" if REF == "fearless" else f"hook_probs_{REF}.npy")
        if p.exists() and len(np.load(p)) == len(rows):
            _REF[REF] = np.load(p)
        else:
            prog = P8.section(y)["programs"][REF]
            v, mu = P8.program_direction(y, prog)
            c = float(prog["c"])
            mode, alpha = ("reflect", 1.0) if c == -1.0 else ("scale", c)
            with ST.steer_ctx(s, 13, v.numpy(), mode, alpha, mu, "all"):
                _REF[REF] = ST.score_states(s, rows)
            FOUT.mkdir(parents=True, exist_ok=True)
            np.save(p, _REF[REF])
    return _REF[REF]


def _report(ST, y, s, T, name, spec=None):
    rows = ST.eval_states()
    P0 = ST.baseline_probs(s, "starpilot", rows)
    Ph = _reference_probs(ST, y, s, rows)
    t0 = time.time()
    with P8.weights(s, T):
        Pw = ST.score_states(s, rows)
    mw, mh, m0 = ST.state_metrics(rows, Pw, P0), ST.state_metrics(rows, Ph, P0), ST.state_metrics(rows, P0)
    keys = ("evasion_collision_collision_real", "evasion_collision_lethal_near", "evasion_threat_real", "evasion_threat_twin", "evasion_near", "fire_when_aligned_aligned", "pursuit_engage",
            "calm_kl", "calm_action_change")
    info = P8.touched(T, dict(s.backbone.named_parameters()))
    out = dict(name=name, reference=REF, kl_hook_vs_edit=P8._kl(Ph, Pw), argmax_agree_with_hook=float((Ph.argmax(1) == Pw.argmax(1)).mean()),
               max_abs_dp_vs_hook=float(np.abs(Ph - Pw).max()),
               edit={k: mw.get(k) for k in keys}, hook={k: mh.get(k) for k in keys}, unedited={k: m0.get(k) for k in keys},
               touched=info, seconds=round(time.time() - t0, 1), spec=spec)
    FOUT.mkdir(parents=True, exist_ok=True)
    with open(FOUT / "results.jsonl", "a") as f:
        f.write(json.dumps(dict(out, time=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())), default=float) + "\n")
    _dump(out)


def cmd_try(a):
    ST, y, s = _setup()
    spec = yaml.safe_load(Path(a.spec).read_text())
    T = P8.apply_spec(s, y, dict(form="spec", spec=a.spec))
    _report(ST, y, s, T, a.name or spec.get("name", Path(a.spec).stem), spec)


def cmd_reference(a):
    ST, y, s = _setup()
    prog = P8.section(y)["programs"][REF]
    T = P8.build(s, y, prog, fold=P8._fold_choice(REF, prog) if float(prog["c"]) != -1.0 else None)
    _report(ST, y, s, T, f"reference_{REF}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="fearless", help="reference program: fearless (midpoint reflection) or, on the redo, "
                                                       "fearless_dial (x-2 about the calm level)")
    top = ap.add_subparsers(dest="grp", required=True)
    w = top.add_parser("weights").add_subparsers(dest="cmd", required=True)
    x = w.add_parser("ls"); x.add_argument("--layer", type=int, required=True); x.set_defaults(fn=cmd_ls)
    x = w.add_parser("read"); x.add_argument("--name", required=True); x.add_argument("--dir", default="fear_main"); x.set_defaults(fn=cmd_read)
    x = w.add_parser("write-profile"); x.add_argument("--dir", default="fear_main"); x.add_argument("--n", type=int, default=200)
    x.set_defaults(fn=cmd_write_profile)
    e = top.add_parser("edit").add_subparsers(dest="cmd", required=True)
    x = e.add_parser("try"); x.add_argument("--spec", required=True); x.add_argument("--name", default=None); x.set_defaults(fn=cmd_try)
    x = e.add_parser("reference"); x.set_defaults(fn=cmd_reference)
    a = ap.parse_args(argv)
    global REF
    REF = a.ref
    a.fn(a)


if __name__ == "__main__":
    main()
