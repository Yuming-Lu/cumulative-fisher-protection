#!/usr/bin/env python
"""Online CFP inside a Hugging Face / TRL trainer: one extra line (the callback).

    # 1) anchors for the capability to protect, sampled from the model you start from
    python scripts/build_anchors.py sample --model $MODEL --prompts safety_prompts.jsonl --out anchors.jsonl
    # 2) diagonal Fisher at theta0
    python scripts/estimate_fisher.py --model $MODEL --anchors anchors.jsonl --out fisher.safetensors
    # 3) train as usual, with the callback
    python examples/trl_sft_with_cfp.py --model $MODEL --data train.jsonl --fisher fisher.safetensors --lam 10

The same callback works with DPOTrainer, GRPOTrainer, etc. (they are Trainer subclasses): the correction runs once
per optimizer update, so gradient accumulation and skipped fp16 steps are handled.
"""
import argparse

from cfp.integrations.hf import CFPCallback


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True, help="JSONL with a 'messages' list or 'prompt'/'completion'")
    ap.add_argument("--fisher", required=True)
    ap.add_argument("--lam", type=float, default=10.0)
    ap.add_argument("--out", default="runs/trl_sft_cfp")
    args = ap.parse_args()

    from datasets import load_dataset
    from trl import SFTConfig, SFTTrainer

    cfg = SFTConfig(output_dir=args.out, learning_rate=1e-5, per_device_train_batch_size=8,
                    gradient_accumulation_steps=8, num_train_epochs=1, max_grad_norm=1.0, weight_decay=0.0,
                    bf16=True, logging_steps=1, save_strategy="no")
    trainer = SFTTrainer(model=args.model, args=cfg, train_dataset=load_dataset("json", data_files=args.data)["train"],
                         callbacks=[CFPCallback(args.fisher, lam=args.lam)])
    trainer.train()
    trainer.save_model(args.out)


if __name__ == "__main__":
    main()
