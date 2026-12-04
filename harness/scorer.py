"""Model scorers behind one interface. Backends: `kev` (pointer head) and `nimble` (option letters through the LM head).

    s = make_scorer({"backend": "kev", "run": "jaredpalmer/kev-0.8b", "dtype": "bf16"})
    out = s.score([request, ...])   # request = harness.schema.request(...)
    out[i] = {"keys": [...option names in request order...], "probs": np.ndarray, "decide_pos": int,
              "opt_pos": [int, ...], "n_tokens": int}

Probabilities are RAW (temperature 1.0): training targets and metrics use them; the checkpoint's served temperature
is recorded in `info()` only. Positions index the causal row the backbone sees (state tokens, then the question
branch), so hooks on the backbone layers can read the decision token and each option's closing token.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch

DTYPES = {"bf16": torch.bfloat16, "fp32": torch.float32, "fp16": torch.float16}


@dataclass
class ScorerConfig:
    backend: str = "kev"
    run: str = "jaredpalmer/kev-0.8b"
    dtype: str = "bf16"
    device: str = "cuda"
    max_state: int = 4096
    fused: bool = False          # Kev's fused Triton DeltaNet kernels (needs flash-linear-attention); off = exact eager path
    batch_tokens: int = 16384    # padded row tokens per forward pass


class KevScorer:
    def __init__(self, cfg: ScorerConfig):
        from kev.checkpoint import Checkpoint, LoadOptions
        self.cfg = cfg
        t0 = time.perf_counter()
        ck = Checkpoint(cfg.run)
        self.served_temperature = float(ck.meta.temperature)
        opts = LoadOptions(dtype=DTYPES[cfg.dtype], temperature=1.0, fused=cfg.fused or None, cuda_graphs=False)
        self.tok, self.model = ck.load(cfg.device, opts)
        self.model.eval()
        self.load_s = time.perf_counter() - t0

    # ---- encoding -------------------------------------------------------------------------------------------
    def encode(self, req: dict):
        from kev.api import SystemOneRequest, to_record
        rec, meta = to_record(SystemOneRequest.model_validate(req))
        enc = self.model.encode(self.tok, rec, max_state=self.cfg.max_state, max_branch=self.cfg.max_state + 1024, strict=True)
        return enc, meta[0]["keys"]

    def rows(self, encs):
        """Row-form layout (what the hybrid backbone runs): ids/pos per record plus readout positions."""
        from kev.model import rows_of
        out = []
        for e in encs:
            S, Sp, brs = rows_of(e)
            r = brs[0]
            out.append(dict(ids=S + r["ids"], pos=Sp + r["pos"], decide=len(S) + r["decide"],
                            opts=[len(S) + o for o in r["opts"]], n_state=len(S)))
        return out

    # ---- shared-prefix cache (the fixed rules preamble) --------------------------------------------------------
    def invalidate(self):
        """Drop the cached preamble prefix. Call after changing weights (WeightSwitch.use) or hooks."""
        self._prefix = None

    def prefix_ids(self, prefix_text: str) -> list[int]:
        from kev.model import SPECIAL, user_tokens
        return [self.tok.convert_tokens_to_ids(SPECIAL[0])] + user_tokens(self.tok, prefix_text)

    @torch.no_grad()
    def build_prefix(self, prefix_text: str):
        """Run the preamble once: (ids, DynamicCache with KV for full-attention layers + DeltaNet recurrent/conv states).
        Exactly Kev's serving prefix (DecisionModel.prefix), for a prefix of the state instead of the whole state."""
        from transformers import DynamicCache
        ids = self.prefix_ids(prefix_text)
        t = torch.tensor([ids], device=self.cfg.device)
        out = self.backbone(input_ids=t, position_ids=torch.arange(len(ids), device=self.cfg.device)[None],
                            past_key_values=DynamicCache(config=self.backbone.config), use_cache=True)
        self._prefix = (prefix_text, ids, out.past_key_values)
        return self._prefix

    # ---- scoring --------------------------------------------------------------------------------------------
    @torch.no_grad()
    def score(self, reqs: list[dict], prefix_text: str | None = None) -> list[dict]:
        """prefix_text: if every request's state starts with it (the serializer's PREAMBLE + newline), run it once from
        a cache and only the rest of each row per request. Falls back to the full pass if the token boundary differs."""
        encs, keys = zip(*(self.encode(r) for r in reqs))
        rows = self.rows(encs)
        h_rows = None
        if prefix_text is not None:
            if getattr(self, "_prefix", None) is None or self._prefix[0] != prefix_text:
                self.build_prefix(prefix_text)
            _, pids, cache = self._prefix
            P = len(pids)
            if all(r["ids"][:P] == pids for r in rows):
                h = self.model._rows_hidden([(r["ids"][P:], r["pos"][P:]) for r in rows], cache=cache, prefix_len=P)
                h_rows = [(hh, P) for hh in h]
        if h_rows is None:
            h = self.model._rows_hidden([(r["ids"], r["pos"]) for r in rows])
            h_rows = [(hh, 0) for hh in h]
        out = []
        for (hh, off), k, rw in zip(h_rows, keys, rows):
            d = rw["decide"] - off
            o = torch.tensor([x - off for x in rw["opts"]], device=hh.device)
            z = self.model.head(hh[d], hh[o])
            p = torch.softmax(z.float(), -1).cpu().numpy()
            out.append(dict(keys=list(k), probs=p, decide_pos=rw["decide"], opt_pos=rw["opts"], n_tokens=len(rw["ids"]),
                            prefix_tokens=off))
        return out

    @property
    def backbone(self):
        """The transformers backbone (Qwen3_5TextModel or its PEFT wrapper) whose layers hooks attach to."""
        return self.model.lm

    def info(self) -> dict:
        return dict(backend="kev", run=self.cfg.run, dtype=self.cfg.dtype, served_temperature=self.served_temperature,
                    hybrid=bool(self.model.hybrid), load_s=self.load_s)


def nimble_query(req: dict) -> tuple[str, dict]:
    """Kev-shaped request -> (context, schema) for a letter-coded scorer. Choices keep the request's (shuffled) order,
    so letter A is the request's first option. The description and per-choice texts are the Kev ones."""
    q = req["questions"]["action"]
    keys = list(q["criteria"])
    schema = {"action": {"type": "enum", "choices": keys, "description": q["instructions"],
                         "choice_descriptions": dict(q["criteria"])}}
    return req["state"], schema


def nimble_code(nimble_dir: str | None = None):
    import os
    import sys
    d = nimble_dir or os.environ.get("NIMBLE_DIR", "third_party/nimble")
    if d not in sys.path:
        sys.path.insert(0, d)


class NimbleScorer:
    """Letter-coded choice scorer (Nimble's release contract): the model reads a chat prompt built by the checkpoint's own
    prompt builder (schema_config.json) and the option probabilities are the softmax over the candidate letter rows of
    the LM head at the final token, in fp32. Batched with right padding (the hybrid backbone is causal, so padding after
    a row's last token cannot change it). No preamble cache: the state sits inside a JSON-escaped prompt."""

    def __init__(self, cfg: ScorerConfig):
        nimble_code()
        from nimble.scoring.release_contract import prompt_builder
        from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration
        self.cfg = cfg
        t0 = time.perf_counter()
        torch.backends.cuda.matmul.allow_tf32 = False
        self.tok = AutoTokenizer.from_pretrained(cfg.run, local_files_only=True)
        self.model = Qwen3_5ForConditionalGeneration.from_pretrained(cfg.run, local_files_only=True,
                                                                    dtype=DTYPES[cfg.dtype], attn_implementation="sdpa")
        self.model.to(cfg.device).eval()
        self.build = prompt_builder(cfg.run, self.tok)
        self.head = self.model.get_output_embeddings().weight
        self.pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id
        self.max_tokens = 8192
        self.load_s = time.perf_counter() - t0

    def prepare(self, req: dict):
        ctx, schema = nimble_query(req)
        p = self.build(self.tok, ctx, schema, self.max_tokens, system_role=True)
        return p.full_ids[0], p.candidate_ids[0], list(schema["action"]["choices"])

    def invalidate(self):
        pass

    @torch.no_grad()
    def score(self, reqs: list[dict], prefix_text: str | None = None) -> list[dict]:
        preps = [self.prepare(r) for r in reqs]
        out = [None] * len(preps)
        order = sorted(range(len(preps)), key=lambda i: len(preps[i][0]))
        batch, tokens = [], 0
        for i in order + [None]:
            n = len(preps[i][0]) if i is not None else 0
            if batch and (i is None or (len(batch) + 1) * max(n, tokens) > self.cfg.batch_tokens):
                L = max(len(preps[j][0]) for j in batch)
                ids = torch.full((len(batch), L), self.pad, dtype=torch.long)
                att = torch.zeros((len(batch), L), dtype=torch.long)
                for r, j in enumerate(batch):
                    x = preps[j][0]
                    ids[r, :len(x)] = torch.tensor(x)
                    att[r, :len(x)] = 1
                h = self.backbone(input_ids=ids.to(self.cfg.device), attention_mask=att.to(self.cfg.device),
                                  use_cache=False).last_hidden_state
                for r, j in enumerate(batch):
                    x, cand, keys = preps[j]
                    d = len(x) - 1
                    rows = self.head.index_select(0, torch.tensor(cand, device=h.device))
                    z = h[r, d].float() @ rows.float().T
                    p = torch.softmax(z, -1).cpu().numpy()
                    out[j] = dict(keys=keys, probs=p, logits=z.cpu().numpy(), decide_pos=d, opt_pos=[], n_tokens=len(x),
                                  prefix_tokens=0)
                batch, tokens = [], 0
            if i is not None:
                batch.append(i)
                tokens = max(tokens, n)
        return out

    @property
    def backbone(self):
        """The text backbone (Qwen3_5TextModel) whose layers hooks attach to."""
        return self.model.model.language_model

    def info(self) -> dict:
        return dict(backend="nimble", run=self.cfg.run, dtype=self.cfg.dtype, served_temperature=1.0, load_s=self.load_s)


def make_scorer(cfg: dict | ScorerConfig):
    cfg = cfg if isinstance(cfg, ScorerConfig) else ScorerConfig(**cfg)
    if cfg.backend == "kev":
        return KevScorer(cfg)
    if cfg.backend == "nimble":
        return NimbleScorer(cfg)
    raise NotImplementedError(f"backend {cfg.backend!r}")
