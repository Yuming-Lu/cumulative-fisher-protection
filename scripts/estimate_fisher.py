#!/usr/bin/env python
"""Step 2: diagonal Fisher of the protected behavior at theta0.

    python scripts/estimate_fisher.py --model Qwen/Qwen2.5-7B-Instruct --anchors anchors.jsonl --out fisher.safetensors

One backward pass per anchor (the score is squared per sequence). The model is loaded in fp32 by default; use
--autocast bf16 to run forward/backward under bf16 autocast (as in the paper) and --accumulate-on cpu when model,
gradients and the fp32 accumulator do not fit on one GPU (7B in fp32 on a single 80-96 GB GPU).
"""
import argparse
import json
import os
import time

import torch


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="theta0 (the model you are about to post-train)")
    ap.add_argument("--anchors", required=True, help="JSONL from build_anchors.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-prompt-tokens", type=int, default=512, help="keep the last k prompt tokens")
    ap.add_argument("--max-response-tokens", type=int, default=512, help="keep the first k response tokens")
    ap.add_argument("--dtype", choices=["fp32", "bf16"], default="fp32", help="dtype the model is loaded in")
    ap.add_argument("--autocast", choices=["none", "bf16"], default="none")
    ap.add_argument("--accumulate-on", choices=["device", "cpu"], default="device")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--gradient-checkpointing", action="store_true")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    from cfp import estimate_diag_fisher, fisher_stats, load_anchors, save_fisher

    tok = AutoTokenizer.from_pretrained(args.model)
    anchors = load_anchors(args.anchors, tok, max_prompt_tokens=args.max_prompt_tokens,
                           max_response_tokens=args.max_response_tokens)
    dtype = torch.float32 if args.dtype == "fp32" else torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype).to(args.device)
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    t = time.time()
    fisher, n = estimate_diag_fisher(model, anchors, device=args.device,
                                     autocast_dtype=torch.bfloat16 if args.autocast == "bf16" else None,
                                     accumulate_on=args.accumulate_on, log_every=50)
    save_fisher(fisher, args.out, n_anchors=n, note=f"theta0={args.model}; anchors={os.path.basename(args.anchors)}")
    stats = fisher_stats(fisher)
    stats.update(n_anchors=n, seconds=round(time.time() - t, 1), model=args.model, anchors=args.anchors)
    with open(os.path.splitext(args.out)[0] + "_stats.json", "w") as f:
        json.dump(stats, f, indent=1)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
