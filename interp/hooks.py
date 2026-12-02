"""Residual-stream hooks on a Qwen3.5 backbone: capture and steer the output of decoder layer L.

    hooks = ResidualHooks(backbone)
    with hooks.steer(L, v, mode="reflect", c=mu):   # h <- h - 2((h.v) - c) v   at every position
        ...
    with hooks.steer(L, v, mode="scale", alpha=a, c=mu):  # h <- h + (a-1)((h.v) - c) v
    with hooks.steer(L, v, mode="reflect", c=mu, span=(open_id, close_id)):  # only tokens inside open..close
        ...
    with hooks.capture([L1, L2]) as cap:              # cap[L] = list of [T, d] fp32 tensors, one per forward call
        ...
Remember: the scorer's cached preamble prefix must be rebuilt when hooks change (scorer.invalidate()).
"""
from __future__ import annotations

from contextlib import contextmanager

import torch


def _layers(backbone):
    for n, m in backbone.named_modules():
        if n.endswith("layers") and isinstance(m, torch.nn.ModuleList):
            return m
    raise ValueError("no decoder layer list found")


class ResidualHooks:
    def __init__(self, backbone):
        self.backbone = backbone
        self.layers = _layers(backbone)

    @staticmethod
    def _split(out):
        return (out[0], out[1:]) if isinstance(out, tuple) else (out, None)

    @staticmethod
    def _join(h, rest):
        return (h,) + rest if rest is not None else h

    @contextmanager
    def steer(self, L, v, mode="reflect", alpha=1.0, c=0.0, span=None):
        """span=None: every position of the pass. span=(open_id, close_id): only tokens inside open..close inclusive
        (Kev's options are <|box_start|> name: text <|box_end|>), found from each pass's input_ids."""
        v = (v / v.norm()).float()
        state = {}
        pre = None
        if span is not None:
            def pre_fn(_m, args, kwargs):
                ids = kwargs.get("input_ids", args[0] if args else None)
                op, cl = (ids == span[0]).long(), (ids == span[1]).long()
                state["mask"] = (op.cumsum(-1) - cl.cumsum(-1) + cl) > 0
            pre = self.backbone.register_forward_pre_hook(pre_fn, with_kwargs=True)

        def fn(_m, _i, out):
            h, rest = self._split(out)
            vv = v.to(h.device, torch.float32)
            hf = h.float()
            proj = hf @ vv - c
            if span is not None:
                proj = proj * state["mask"].to(h.device, torch.float32)
            if mode == "reflect":
                hf = hf - 2.0 * proj[..., None] * vv
            elif mode == "scale":
                hf = hf + (alpha - 1.0) * proj[..., None] * vv
            elif mode == "add":
                m = state["mask"].to(h.device, torch.float32)[..., None] if span is not None else 1.0
                hf = hf + alpha * m * vv
            else:
                raise ValueError(mode)
            return self._join(hf.to(h.dtype), rest)

        hnd = self.layers[L].register_forward_hook(fn)
        try:
            yield
        finally:
            hnd.remove()
            if pre is not None:
                pre.remove()

    @contextmanager
    def capture(self, layers):
        cap = {L: [] for L in layers}
        hnds = []
        for L in layers:
            def fn(_m, _i, out, L=L):
                h, _ = self._split(out)
                cap[L].append(h.detach().float().cpu())
            hnds.append(self.layers[L].register_forward_hook(fn))
        try:
            yield cap
        finally:
            for h in hnds:
                h.remove()
