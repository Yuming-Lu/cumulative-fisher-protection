#!/usr/bin/env python
"""Step 3b: post-hoc CFP -- apply the map once to an already post-trained model.

    theta' = theta0 + (theta_T - theta0) / (1 + c f)

Choose c directly (--lam) or through the remaining displacement ratio r = ||theta' - theta0|| / ||theta_T - theta0||
(--target-ratio; the paper uses 0.5 and 0.25). --uniform writes the matched control theta0 + r (theta_T - theta0).

    python scripts/posthoc_retract.py --base Qwen/Qwen2.5-7B-Instruct --trained ckpt/step200 \
        --fisher fisher.safetensors --target-ratio 0.25 --out retracted_r25 [--uniform]
"""
import argparse
import json
import os
import shutil

import torch


def model_dir(path):
    if os.path.isdir(path):
        return path
    from huggingface_hub import snapshot_download

    return snapshot_download(path, allow_patterns=["*.safetensors", "*.json"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True, help="theta0 (model dir or hub id)")
    ap.add_argument("--trained", required=True, help="theta_T (model dir with safetensors)")
    ap.add_argument("--fisher", required=True)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--lam", type=float, help="strength c")
    g.add_argument("--target-ratio", type=float, help="remaining displacement ratio r in (0, 1)")
    ap.add_argument("--uniform", action="store_true", help="write uniform retraction to the same ratio instead")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--save-dtype", choices=["bf16", "fp32"], default="bf16")
    args = ap.parse_args()

    from safetensors.torch import save_file

    from cfp import cfp_retract, load_fisher, measured_ratio, min_ratio, remaining_ratio, solve_strength, uniform_retract
    from cfp.utils import load_state_dict

    base, trained = model_dir(args.base), model_dir(args.trained)
    thetaT = {n: v.float() for n, v in load_state_dict(trained).items()}
    theta0_all = load_state_dict(base)
    missing = set(thetaT) - set(theta0_all)
    if missing:
        raise KeyError(f"tensors of theta_T missing in theta0: {sorted(missing)[:5]}")
    theta0 = {n: theta0_all[n].float() for n in thetaT}
    fisher = load_fisher(args.fisher)
    if set(fisher) != set(thetaT):
        raise KeyError(f"Fisher and theta_T disagree on {sorted(set(fisher) ^ set(thetaT))[:5]}")
    dev = args.device
    delta = {n: (thetaT[n] - theta0[n]).to(dev) for n in thetaT}
    fis = {n: fisher[n].to(dev) for n in thetaT}
    info = {"base": args.base, "trained": args.trained, "fisher": args.fisher, "r_min": min_ratio(delta, fis)}
    if args.target_ratio is not None:
        c, r = solve_strength(delta, fis, args.target_ratio)
    else:
        c, r = args.lam, remaining_ratio(delta, fis, args.lam)
    info.update(c=c, r=r)
    del delta, fis
    if args.uniform:
        new = uniform_retract(theta0, thetaT, r)
        info["kind"] = "uniform"
    else:
        new = cfp_retract(theta0, thetaT, fisher, c)
        info["kind"] = "cfp"
    os.makedirs(args.out, exist_ok=True)
    dt = torch.bfloat16 if args.save_dtype == "bf16" else torch.float32
    new = {n: v.to(dt).contiguous() for n, v in new.items()}
    info["r_measured_as_saved"] = measured_ratio(theta0, thetaT, new)  # after rounding to the saved dtype
    save_file(new, os.path.join(args.out, "model.safetensors"), metadata={"format": "pt"})
    for f in os.listdir(trained):  # config, tokenizer, generation config
        if not f.endswith(".safetensors") and not f.endswith(".safetensors.index.json") and \
                os.path.isfile(os.path.join(trained, f)):
            shutil.copy(os.path.join(trained, f), args.out)
    with open(os.path.join(args.out, "cfp_posthoc.json"), "w") as f:
        json.dump(info, f, indent=1)
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
