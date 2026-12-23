#!/usr/bin/env python
"""Step 1: build the calibration anchors that represent the capability to protect.

Two kinds of anchors (the paper reports which one each experiment uses):
  * model-sampled:       the response is sampled from the initial model theta0 itself at temperature 1
                         (``sample``, the default). Its Fisher is then an unbiased estimate of the output Fisher of
                         theta0 on these prompts. Greedy decoding (--temperature 0) or filtering the samples
                         afterwards (e.g. keeping only correct solutions) makes the anchor target-conditioned.
  * target-conditioned:  the response is given (references, curated or filtered answers) -> ``tokenize``.

Input: JSONL with a "prompt" field (and "response" for ``tokenize``). Output: JSONL with prompt_ids /
response_ids (exactly the tokens that will be scored), the text, and the finish reason.

    python scripts/build_anchors.py sample   --model Qwen/Qwen2.5-7B-Instruct --prompts cap_prompts.jsonl --out anchors.jsonl
    python scripts/build_anchors.py tokenize --model Qwen/Qwen2.5-7B-Instruct --pairs  cap_pairs.jsonl   --out anchors.jsonl
"""
import argparse
import json
import random


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def prompt_ids(tok, prompt, system=None):
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
    ids = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True)
    return list(ids["input_ids"] if hasattr(ids, "keys") else ids)


def sample(args):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    rows = read_jsonl(args.prompts)
    if args.n and args.n < len(rows):
        rows = random.Random(args.seed).sample(rows, args.n)
    p_ids = [prompt_ids(tok, r["prompt"], args.system) for r in rows]
    if args.backend == "vllm":
        from vllm import LLM, SamplingParams

        llm = LLM(model=args.model, dtype="bfloat16", seed=args.seed, max_model_len=args.max_model_len)
        sp = SamplingParams(temperature=args.temperature, max_tokens=args.max_new_tokens, seed=args.seed)
        outs = llm.generate([{"prompt_token_ids": ids} for ids in p_ids], sp)
        gens = [(list(o.outputs[0].token_ids), o.outputs[0].finish_reason) for o in outs]
    else:
        import torch
        from transformers import AutoModelForCausalLM

        model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16).to(args.device).eval()
        gens = []
        for ids in p_ids:
            x = torch.tensor([ids], device=args.device)
            with torch.no_grad():
                sampling = dict(do_sample=True, temperature=args.temperature, top_p=1.0, top_k=0) \
                    if args.temperature > 0 else dict(do_sample=False)
                out = model.generate(x, max_new_tokens=args.max_new_tokens, **sampling)
            r = out[0, len(ids):].tolist()
            eos = model.generation_config.eos_token_id
            eos = set(eos if isinstance(eos, list) else [eos])
            if any(t in eos for t in r):
                cut = next(i for i, t in enumerate(r) if t in eos)
                r, reason = r[:cut + 1], "stop"
            else:
                reason = "length"
            gens.append((r, reason))
    kept = 0
    with open(args.out, "w") as f:
        for row, ids, (r_ids, reason) in zip(rows, p_ids, gens):
            if not r_ids or (reason != "stop" and not args.keep_unfinished):
                continue  # the score of a truncated response is not the model's behavior on that prompt
            f.write(json.dumps({"prompt": row["prompt"], "response": tok.decode(r_ids, skip_special_tokens=True),
                                "prompt_ids": ids, "response_ids": r_ids, "finish_reason": reason,
                                "anchor_type": "model-sampled"}, ensure_ascii=False) + "\n")
            kept += 1
    print(f"wrote {kept}/{len(rows)} anchors to {args.out}")


def tokenize(args):
    from transformers import AutoTokenizer

    from cfp import tokenize_anchor

    tok = AutoTokenizer.from_pretrained(args.model)
    rows = read_jsonl(args.pairs)
    with open(args.out, "w") as f:
        for row in rows:
            a = tokenize_anchor(tok, row["prompt"], row["response"], system=args.system,
                                max_prompt_tokens=None, max_response_tokens=None)
            n_p = a["response_mask"].index(1)
            f.write(json.dumps({"prompt": row["prompt"], "response": row["response"],
                                "prompt_ids": a["input_ids"][:n_p], "response_ids": a["input_ids"][n_p:],
                                "anchor_type": "target-conditioned"}, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} anchors to {args.out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--model", required=True)
    s.add_argument("--prompts", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--n", type=int, default=0, help="subsample this many prompts (0 = all)")
    s.add_argument("--backend", choices=["vllm", "hf"], default="vllm")
    s.add_argument("--temperature", type=float, default=1.0,
                   help="1.0 = plain sampling from theta0 (paper); 0 = greedy, which no longer estimates theta0's Fisher")
    s.add_argument("--max-new-tokens", type=int, default=1024)
    s.add_argument("--max-model-len", type=int, default=4096)
    s.add_argument("--keep-unfinished", action="store_true")
    s.add_argument("--system", default=None)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--device", default="cuda")
    t = sub.add_parser("tokenize")
    t.add_argument("--model", required=True)
    t.add_argument("--pairs", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--system", default=None)
    args = ap.parse_args()
    sample(args) if args.cmd == "sample" else tokenize(args)


if __name__ == "__main__":
    main()
