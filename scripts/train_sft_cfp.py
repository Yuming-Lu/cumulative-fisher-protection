#!/usr/bin/env python
"""Step 3a (reference trainer): full-parameter SFT with online CFP, single GPU.

This is the setting of the paper's Llama-3.2-1B-Instruct math SFT: AdamW (lr 1e-5, no weight decay), global batch
of 64 sequences, gradient clipping at 1.0, response-token cross-entropy normalized by the number of response
tokens in the batch, fp32 weights with bf16 autocast, one epoch. CFP runs after every AdamW update; the loss and
the optimizer are unchanged.

    python scripts/train_sft_cfp.py --model meta-llama/Llama-3.2-1B-Instruct --data sft.jsonl \
        --fisher fisher.safetensors --method cfp --lam 100 --out runs/sft_cfp100

--method: sft (no protection) | cfp (the method) | stepwise | uniform (controls) | penalty (loss-level form,
          --lam is then the penalty coefficient beta)
Data: JSONL with "prompt"/"response" text (chat template applied) or "prompt_ids"/"response_ids".
"""
import argparse
import json
import os
import random
import time

import torch
import torch.nn.functional as F


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--method", choices=["sft", "cfp", "stepwise", "uniform", "penalty"], default="cfp")
    ap.add_argument("--lam", type=float, default=0.0)
    ap.add_argument("--fisher", help="fisher.safetensors at theta0 (required unless --method sft)")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--batch", type=int, default=64, help="sequences per optimizer update")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    from cfp import DiagonalCFP, add_fisher_penalty_grad_, load_anchors, load_fisher

    torch.manual_seed(args.seed)
    tok = AutoTokenizer.from_pretrained(args.model)
    rows = load_anchors(args.data, tok, max_prompt_tokens=None, max_response_tokens=None)
    rows = [r for r in rows if len(r["input_ids"]) <= args.max_len]
    order = []
    for e in range(args.epochs):
        idx = list(range(len(rows)))
        random.Random(args.seed * 1000 + e).shuffle(idx)
        order += idx[: len(idx) // args.batch * args.batch]
    steps = len(order) // args.batch

    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32).to(args.device)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    params = [p for _, p in named]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)

    cfp = penalty = None
    if args.method != "sft":
        fisher = load_fisher(args.fisher)
        if args.method == "penalty":
            theta0 = {n: p.detach().clone() for n, p in named}
            penalty = (theta0, fisher)
        else:
            mode = {"cfp": "cumulative", "stepwise": "stepwise", "uniform": "uniform"}[args.method]
            cfp = DiagonalCFP(named, fisher, args.lam, mode=mode)  # created before the first update: theta0 = now
            cfp.attach(opt)

    os.makedirs(args.out, exist_ok=True)
    log = open(os.path.join(args.out, "train_log.jsonl"), "w")
    t0 = time.time()
    for step in range(steps):
        batch = [rows[i] for i in order[step * args.batch:(step + 1) * args.batch]]
        n_tok = float(sum(sum(r["response_mask"]) for r in batch))
        opt.zero_grad(set_to_none=True)
        ce = 0.0
        for r in batch:  # micro-batch of one sequence; loss normalized by the batch's response tokens
            ids = torch.tensor([r["input_ids"]], device=args.device)
            mask = torch.tensor([r["response_mask"]], device=args.device)[:, 1:].bool()
            with torch.autocast("cuda" if "cuda" in args.device else "cpu", dtype=torch.bfloat16):
                logits = model(input_ids=ids, use_cache=False).logits
            nll = F.cross_entropy(logits[:, :-1].float().flatten(0, 1), ids[:, 1:].flatten(), reduction="none")
            loss = nll[mask.flatten()].sum() / n_tok
            loss.backward()
            ce += loss.item()
        rec = {"step": step + 1, "steps": steps, "ce": ce}
        if penalty is not None:
            rec["penalty"] = add_fisher_penalty_grad_(named, penalty[0], penalty[1], args.lam)
        rec["grad_norm"] = float(torch.nn.utils.clip_grad_norm_(params, args.clip))
        opt.step()  # CFP (if any) runs here, through the optimizer's post-step hook
        if cfp is not None:
            rec.update(cfp.last_stats)
        rec["sec"] = round(time.time() - t0, 1)
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(json.dumps(rec), flush=True)
    model.save_pretrained(args.out, safe_serialization=True)
    tok.save_pretrained(args.out)
    with open(os.path.join(args.out, "cfp_config.json"), "w") as f:
        json.dump(vars(args), f, indent=1)


if __name__ == "__main__":
    main()
