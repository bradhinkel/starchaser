"""Weight-space programming for Qwen3.5 hybrid backbones (ported from Danger Switch's edit/wsp.py, model-agnostic).

Residual stream:  h_0 = embed[token];  layer L: h += mixer_out(norm1(h));  h += mlp_out(norm2(h))
RMSNorm(x) = x / rms(x) * (1 + w)  (zero-centred gain; rms is invariant under orthogonal maps of the stream)

WRITERS: embed_tokens (rows), linear_attn.out_proj | self_attn.o_proj, mlp.down_proj
READERS: input_layernorm -> linear_attn.in_proj_{qkv,z,a,b} | self_attn.{q,k,v}_proj
         post_attention_layernorm -> mlp.{gate,up}_proj

scale_out(W, v, s): W <- (I + (s-1) v v^T) W          (embedding: E <- E (I + (s-1) v v^T))
fold_in(W, g, v, s): W <- W G (I + (s-1) v v^T) G^-1   (exactly stream-invariant only for s = -1)
reflect_stream(0..L, v, c): exact weight-space equivalent of the hook h_L <- h_L - 2((h_L . v) - c) v at every position.

Edits are always computed in fp32 from the UNTOUCHED tensors and cast to the model dtype (never applied on top of a
previous edit). The layout (parameter prefix, which layers are full attention, d_model) is read from the live model.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import torch


@dataclass
class Layout:
    prefix: str            # e.g. "" or "model" or "base_model.model" ... up to (not incl.) "embed_tokens.weight"
    n_layers: int
    full_attn: set
    d_model: int

    def name(self, rest: str) -> str:
        return f"{self.prefix}.{rest}" if self.prefix else rest

    @property
    def emb(self):
        return self.name("embed_tokens.weight")

    def layer_mats(self, L: int) -> dict:
        p = self.name(f"layers.{L}")
        if L in self.full_attn:
            mix_r = [f"{p}.self_attn.{x}_proj.weight" for x in ("q", "k", "v")]
            mix_w = f"{p}.self_attn.o_proj.weight"
        else:
            mix_r = [f"{p}.linear_attn.in_proj_{x}.weight" for x in ("qkv", "z", "a", "b")]
            mix_w = f"{p}.linear_attn.out_proj.weight"
        return {"writers": [mix_w, f"{p}.mlp.down_proj.weight"],
                "readers": {f"{p}.input_layernorm.weight": mix_r,
                            f"{p}.post_attention_layernorm.weight": [f"{p}.mlp.gate_proj.weight", f"{p}.mlp.up_proj.weight"]}}

    def down_bias(self, L: int) -> str:
        return self.name(f"layers.{L}.mlp.down_proj.bias")


def layout_of(backbone) -> Layout:
    names = [n for n, _ in backbone.named_parameters()]
    emb = next(n for n in names if n.endswith("embed_tokens.weight"))
    prefix = emb[: -len("embed_tokens.weight")].rstrip(".")
    cfg = backbone.config
    cfg = getattr(cfg, "text_config", cfg)
    types = list(getattr(cfg, "layer_types"))
    return Layout(prefix=prefix, n_layers=len(types), full_attn={i for i, t in enumerate(types) if t == "full_attention"},
                  d_model=int(cfg.hidden_size))


def scale_out(W, v, s, is_embedding=False):
    if is_embedding:
        return W + (s - 1.0) * torch.outer(W @ v, v)
    return W + (s - 1.0) * torch.outer(v, v @ W)


def fold_in(W, g, v, s):
    """Reader fold for x -> Mx before an RMSNorm with gain G = 1+g: W' = W D_G M D_G^-1. Exact when v is zero on every
    dead channel (G == 0); use live_direction() first. Dead columns get no correction (they only ever multiply 0)."""
    G = 1.0 + g
    vg = torch.where(G != 0, v / torch.where(G != 0, G, torch.ones_like(G)), torch.zeros_like(v))
    return W + (s - 1.0) * torch.outer(W @ (G * v), vg)


def dead_channels(params: dict, layout: "Layout", L: int, first: int = 0) -> torch.Tensor:
    """Bool mask [d_model]: channels where some reader norm in layers first..L has gain 1+g == 0 exactly (Qwen3.5-9B
    has these in post_attention_layernorm of layers 0-3). A reflection with v on such a channel cannot be folded
    exactly: the norm discards x_j, which the reflected stream needs to undo the mix."""
    dead = None
    for l in range(first, L + 1):
        for nrm in layout.layer_mats(l)["readers"]:
            m = (1.0 + params[nrm].detach().float()) == 0
            dead = m if dead is None else dead | m
    return dead


def live_direction(params: dict, layout: "Layout", v: torch.Tensor, L: int, first: int = 0):
    """-> (unit v with the dead channels of layers first..L zeroed, fraction of |v|^2 removed, number of dead channels)."""
    dead = dead_channels(params, layout, L, first).to(v.device)
    v = v.float() / v.float().norm()
    w = torch.where(dead, torch.zeros_like(v), v)
    removed = float(1.0 - (w.norm() ** 2))
    return w / w.norm(), removed, int(dead.sum())


def reflect_stream(params: dict, layout: Layout, v: torch.Tensor, L: int, c: float = 0.0, s: float = -1.0,
                   first: int = 0, out_dtype: str | None = None, fold_s: float | None | str = "same") -> dict:
    """-> {param_name: new fp32 tensor} (plus a new down_proj bias at layer L if c != 0) for reflect_stream(first..L).
    `params` maps names to the model's current (untouched) tensors."""
    v = (v / v.norm()).float().to(next(iter(params.values())).device)
    dead = dead_channels(params, layout, L, first).to(v.device)
    if dead.any() and float(v[dead].abs().max()) > 1e-6:
        raise ValueError(f"v has weight on {int(dead.sum())} dead norm channels in layers {first}..{L}; the fold would not "
                         "be exact. Pass v through live_direction() first.")
    out = {}
    get = lambda n: params[n].detach().float()

    class _Cast(dict):          # out_dtype="model": store each tensor in its parameter's dtype as it is built (9B peak VRAM)
        def __setitem__(self, k, t):
            if out_dtype == "model" and k in params:
                t = t.to(params[k].dtype)
            super().__setitem__(k, t)
    out = _Cast()
    if first == 0:
        out[layout.emb] = scale_out(get(layout.emb), v, s, is_embedding=True)
    for l in range(first, L + 1):
        m = layout.layer_mats(l)
        for w in m["writers"]:
            out[w] = scale_out(get(w), v, s)
        if fold_s is None:
            continue
        fs = s if fold_s == "same" else fold_s
        for nrm, rs in m["readers"].items():
            g = get(nrm)
            for r in rs:
                out[r] = fold_in(get(r), g, v, fs)
    if c:
        out[layout.down_bias(L)] = (1.0 - s) * c * v   # s=-1: 2cv
    return dict(out)


def scale_stream(params: dict, layout: Layout, v: torch.Tensor, L: int, c: float, mu: float, fold: bool = True,
                 first: int = 0, out_dtype: str | None = None) -> dict:
    """Weight program for the scale hook h_L <- h_L + (c - 1)((h_L . v) - mu) v = S h_L + (1 - c) mu v, S = I + (c-1) v v^T.
    Writers in first..L (and the embedding) get scale_out(c), so the stream carries S h; readers get fold_in(1/c) so
    they see S^-1 of it; a (1 - c) mu v bias lands at layer L. c = -1 is reflect_stream (exact: S is orthogonal and
    RMSNorm is invariant). Any other c is approximate: rms(S h) != rms(h), so the folded readers are off by that ratio.
    fold=False (required for c = 0) leaves readers alone: layers first..L then compute on the scaled stream."""
    if fold and c == 0:
        raise ValueError("c = 0 has no inverse: use fold=False")
    if fold:
        return reflect_stream(params, layout, v, L, c=mu, s=c, first=first, out_dtype=out_dtype, fold_s=1.0 / c)
    return reflect_stream(params, layout, v, L, c=mu, s=c, first=first, out_dtype=out_dtype, fold_s=None)


class WeightSwitch:
    """Hold several weight variants of ONE loaded model on the GPU and swap between them instantly.
    Each variant is {param_name: tensor}; names ending in '.bias' that the base lacks are new bias vectors.
    Call scorer.invalidate() after use(): cached prefixes were computed with the previous weights."""

    def __init__(self, model):
        self.model = model
        self.params = dict(model.named_parameters())
        self.mods = dict(model.named_modules())
        self.variants = {"base": {}}
        self.base = {}
        self.active = "base"

    def add(self, name, tensors: dict):
        dev = {}
        for n, t in tensors.items():
            if n in self.params:
                ref = self.params[n]
                if n not in self.base:
                    self.base[n] = ref.data
                dev[n] = t.to(ref.device, ref.dtype)
            else:
                mod = self.mods[n.rsplit(".", 1)[0]]
                dev[n] = t.to(mod.weight.device, mod.weight.dtype)
        self.variants[name] = dev

    def use(self, name):
        for n, t in self.base.items():
            self.params[n].data = t
        for mod in self.mods.values():
            if getattr(mod, "_wsp_bias", False):
                mod.bias = None
                mod._wsp_bias = False
        for n, t in self.variants[name].items():
            if n in self.params:
                self.params[n].data = t
            else:
                mod = self.mods[n.rsplit(".", 1)[0]]
                mod.bias = torch.nn.Parameter(t, requires_grad=False)
                mod._wsp_bias = True
        self.active = name
