"""Train a letter-coded choice model (Nimble release contract) on our Kev-shaped BC records with LoRA, then merge.

    python -m train.train_nimble --config configs/run3-nimble9b.yaml [--max-examples N] [--dry]

Steps
  1. prepare: Nimble's README step, pinned. Download the release adapter at `train.init_revision`, merge it onto its
     pinned base (from the release's schema_config.json) and save a full bf16 checkpoint plus the prompt contract to
     `train.init_dir` (skipped if it exists).
  2. train: a fresh LoRA (r = lora, alpha = 2r, dropout 0.05) on every nn.Linear of the language model, as in Nimble's
     released recipe and the pac-man run. Loss: soft cross-entropy between the record's oracle target and the softmax
     over the candidate letter logits at the final prompt token (fp32), exactly the quantity NimbleScorer scores.
     lr linear with 5% warmup, grad-norm 1, gradient checkpointing, micro-batch `batch` (right padding), `accum` steps.
  3. merge: merge_and_unload -> `train.merged` (bf16) + tokenizer + schema_config.json; parity vs the adapter on
     256 held-out records.
Output: `train.out` (adapter + train_log.json), `train.merged`, `train.out`.starchaser.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import time
from pathlib import Path

import torch
import yaml

from harness.scorer import nimble_code, nimble_query


def prepare(t: dict) -> Path:
    out = Path(t["init_dir"])
    if (out / "READY.json").exists():
        return out
    from huggingface_hub import snapshot_download
    from peft import PeftModel
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration
    snap = Path(snapshot_download(t["init_from"], revision=t["init_revision"]))
    contract = json.loads((snap / "schema_config.json").read_text())
    from nimble.training.candidate_schema import validate_contract
    validate_contract(contract, AutoTokenizer.from_pretrained(snap))
    base = Qwen3_5ForConditionalGeneration.from_pretrained(contract["model"], revision=contract["revision"],
                                                           dtype=torch.bfloat16, device_map="cpu")
    merged = PeftModel.from_pretrained(base, snap).merge_and_unload(safe_merge=True)
    out.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(out)
    (out / "schema_config.json").write_text(json.dumps(contract, indent=2))
    AutoTokenizer.from_pretrained(snap).save_pretrained(out)
    (out / "READY.json").write_text(json.dumps(dict(
        model=t["init_from"], revision=t["init_revision"], base=contract["model"], base_revision=contract["revision"],
        adapter_sha256=hashlib.sha256((snap / "adapter_model.safetensors").read_bytes()).hexdigest()), indent=1))
    del merged, base
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--data", default=None)
    ap.add_argument("--max-examples", type=int, default=0)
    ap.add_argument("--val", type=int, default=256)
    ap.add_argument("--val-data", default=None, help="held-out records for before/after agreement (default: config)")
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--dry", action="store_true", help="prepare + 2 optimizer steps, no merge")
    a = ap.parse_args(argv)
    t = yaml.safe_load(open(a.config))["train"]
    nimble_code()
    t_start = time.time()
    random.seed(t["seed"])
    torch.manual_seed(t["seed"])

    init = prepare(t)
    from nimble.scoring.release_contract import prompt_builder
    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

    tok = AutoTokenizer.from_pretrained(init, local_files_only=True)
    build = prompt_builder(init, tok)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    def encode(r):
        ctx, schema = nimble_query(r)
        p = build(tok, ctx, schema, 8192, system_role=True)
        keys = schema["action"]["choices"]
        tgt = r["questions"]["action"].get("target", {})
        y = torch.tensor([float(tgt.get(k, 0.0)) for k in keys])
        return p.full_ids[0], p.candidate_ids[0], y / y.sum(), keys.index(r["questions"]["action"]["label"])

    train = [json.loads(l) for l in open(a.data or t["data"])]
    if a.max_examples:
        train = train[:a.max_examples]
    val = [json.loads(l) for l in open(a.val_data or t["val_data"])][:a.val]

    model = Qwen3_5ForConditionalGeneration.from_pretrained(init, local_files_only=True, dtype=torch.bfloat16).to("cuda")
    targets = [n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and ".language_model." in n]
    model = get_peft_model(model, LoraConfig(r=t["lora"], lora_alpha=2 * t["lora"], lora_dropout=0.05,
                                             target_modules=targets, bias="none", task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    inner = model.base_model.model
    backbone, head = inner.model.language_model, inner.get_output_embeddings().weight

    def logits(batch):
        L = max(len(b[0]) for b in batch)
        ids = torch.full((len(batch), L), pad, dtype=torch.long)
        att = torch.zeros((len(batch), L), dtype=torch.long)
        for i, b in enumerate(batch):
            ids[i, :len(b[0])] = torch.tensor(b[0])
            att[i, :len(b[0])] = 1
        h = backbone(input_ids=ids.cuda(), attention_mask=att.cuda(), use_cache=False).last_hidden_state
        out = []
        for i, b in enumerate(batch):
            rows = head.index_select(0, torch.tensor(b[1], device="cuda"))
            out.append(h[i, len(b[0]) - 1].float() @ rows.float().T)
        return out

    @torch.no_grad()
    def evaluate():
        model.eval()
        agree, ce = 0, 0.0
        for i in range(0, len(val), t["batch"]):
            bs = [encode(r) for r in val[i:i + t["batch"]]]
            for b, z in zip(bs, logits(bs)):
                agree += int(int(z.argmax()) == b[3])
                ce += float(-(b[2].cuda() * torch.log_softmax(z, -1)).sum())
        model.train()
        return dict(val_agree=agree / len(val), val_soft_ce=ce / len(val))

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=t["lr"], weight_decay=0.0)
    per_step = t["batch"] * t["accum"]
    total = (len(train) * t["epochs"]) // per_step
    if a.dry:
        total = 2
    warm = max(1, int(0.05 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (total - s) / max(1, total - warm)))
    out = Path(t["out"])
    out.mkdir(parents=True, exist_ok=True)
    log = dict(config=a.config, train=t, n_train=len(train), n_val=len(val), lora_targets=len(targets),
               before=None if a.dry else evaluate(), steps=[])
    print(json.dumps(dict(before=log["before"])), flush=True)
    model.train()
    rng = random.Random(t["seed"])
    order = [i for _ in range(t["epochs"]) for i in rng.sample(range(len(train)), len(train))]
    t0, run, n_tok = time.time(), 0.0, 0
    for step in range(total):
        for k in range(t["accum"]):
            j = (step * t["accum"] + k) * t["batch"]
            bs = [encode(train[i]) for i in order[j:j + t["batch"]]]
            n_tok += sum(len(b[0]) for b in bs)
            loss = sum(-(b[2].cuda() * torch.log_softmax(z, -1)).sum() for b, z in zip(bs, logits(bs))) / per_step
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at step {step}")
            loss.backward()
            run += loss.item()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        if (step + 1) % a.log_every == 0 or a.dry:
            el = time.time() - t0
            n = a.log_every if not a.dry else 1
            rec = dict(step=step + 1, of=total, loss=round(run / n, 4), lr=sched.get_last_lr()[0],
                       s_per_rec=round(el / ((step + 1) * per_step), 3), mean_tokens=round(n_tok / ((step + 1) * per_step)),
                       eta_h=round(el / (step + 1) * (total - step - 1) / 3600, 2))
            log["steps"].append(rec)
            print(json.dumps(rec), flush=True)
            run = 0.0
        if a.save_every and (step + 1) % a.save_every == 0:
            model.save_pretrained(out / f"step-{step + 1}")
    model.save_pretrained(out / "final")
    if a.dry:
        print("DRY OK", flush=True)
        return
    log["after"] = evaluate()
    print(json.dumps(dict(after=log["after"])), flush=True)

    # merge + parity
    @torch.no_grad()
    def probs_on(rs):
        model.eval()
        P = []
        for i in range(0, len(rs), t["batch"]):
            bs = [encode(r) for r in rs[i:i + t["batch"]]]
            P += [torch.softmax(z, -1).cpu() for z in logits(bs)]
        return P
    Pa = probs_on(val)
    merged = model.merge_and_unload()
    model = merged
    inner = merged
    backbone, head = merged.model.language_model, merged.get_output_embeddings().weight
    Pm = probs_on(val)
    dp = torch.stack([(x - y).abs().max() for x, y in zip(Pa, Pm)])
    log["parity_vs_adapter"] = dict(n=len(val), max_abs_dp=float(dp.max()), mean_abs_dp=float(dp.mean()),
                                    argmax_agreement=float(sum(int(x.argmax() == y.argmax()) for x, y in zip(Pa, Pm)) / len(Pa)))
    mdir = Path(t["merged"])
    mdir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(mdir, safe_serialization=True)
    tok.save_pretrained(mdir)
    shutil.copy(init / "schema_config.json", mdir / "schema_config.json")
    h = hashlib.sha256()
    for f in sorted(mdir.glob("*.safetensors")):
        h.update(f.read_bytes())
    log["weights_sha256"] = h.hexdigest()
    log["wall_s"] = time.time() - t_start
    (out / "train_log.json").write_text(json.dumps(log, indent=1))
    Path(str(out) + ".starchaser.json").write_text(json.dumps(dict(config=a.config, rc=0, wall_s=log["wall_s"]), indent=1))
    print(json.dumps({k: log[k] for k in ("before", "after", "parity_vs_adapter", "weights_sha256")}), flush=True)
    print("saved", mdir, flush=True)


if __name__ == "__main__":
    main()
