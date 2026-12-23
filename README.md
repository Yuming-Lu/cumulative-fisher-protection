# Cumulative Fisher Protection (CFP)

Code for the paper **"Where the Policy Moves Matters: Capability Preservation via Cumulative Fisher Protection in
Post-Training"** (paper link: coming soon).

Post-training has to change a model, and the change can erode what the model could already do: fine-tuning
Llama-3.2-1B-Instruct on math solutions more than doubles its harmful compliance (SORRY-Bench 35.0% → 74.5%).
CFP estimates, once at the initial model θ₀, how sensitive a capability you want to keep is to each parameter
direction, and after **every optimizer update** pulls the displacement accumulated from θ₀ back along the sensitive
directions, in closed form. The training loss and the optimizer are not changed.

<p align="center"><img src="assets/cfp_map.png" width="860"></p>

*(a) Among displacements of the same length, CFP keeps the part that the protected behavior is insensitive to.
(b) Correcting the cumulative displacement keeps drift along a sensitive direction bounded, whatever the number of
updates; scaling only the current step does not.*

---

## The algorithm

Notation: θ₀ initial parameters, f the diagonal Fisher of the protected behavior at θ₀, λ ≥ 0 the strength.

**Calibration (once, at θ₀).** Take N anchor sequences (xₙ, yₙ) that represent the capability (e.g. θ₀'s own
answers to math problems, or its refusals to harmful requests). For each, the score is the gradient of the summed
log-probability of the response tokens,

$$s_n=\nabla_\theta \textstyle\sum_{t\in y_n}\log\pi_\theta(y_{n,t}\mid x_n,y_{n,<t})\big|_{\theta_0},\qquad
\hat f=\frac1N\sum_n s_n\odot s_n .$$

**Training.** Let the base optimizer (Adam, SGD, ...) produce its usual update; call the resulting proposed
displacement from θ₀ uₜ = θₜ − θ₀ + dₜ. CFP replaces it with the minimizer of
½‖z − uₜ‖² + (λ/2) zᵀ diag(f̂) z:

$$\theta_{t+1}=\theta_0+\frac{\theta_t+d_t-\theta_0}{1+\lambda\hat f}\qquad\text{(elementwise)}.$$

Coordinates with λf̂ ≪ 1 move freely, and coordinates with λf̂ ≫ 1 are held near θ₀. Under a constant pull dₜ = d,
the displacement along a coordinate converges to d/(λf̂) rather than growing with t.

**Post-hoc.** The same map can be applied once to a finished model: θ′ = θ₀ + (θ_T − θ₀)/(1 + c f̂). The strength c
is chosen by the remaining displacement ratio r = ‖θ′ − θ₀‖/‖θ_T − θ₀‖.

```
Require θ0, anchors {(x_n, y_n)}, base optimizer O, strength λ
f ← (1/N) Σ_n (∇ log π(y_n|x_n) at θ0)²                     # once
for t = 0 .. T-1:
    θ ← O.step(θ)                                            # unchanged loss, unchanged optimizer state
    θ ← θ0 + (θ − θ0) / (1 + λ f)                            # CFP
```

The exact non-diagonal form, (I + λF̂)⁻¹u with F̂ = ΨᵀΨ/N, is also provided (`cfp.LowRankCFP`, Woodbury identity,
O(ND) per update). It is meant for small models and for checking the diagonal approximation. The paper's
large-scale runs use the diagonal form.

---

## Installation

```bash
git clone <this repo> && cd cumulative-fisher-protection
pip install -e .            # torch, safetensors, transformers
pip install -e ".[vllm]"    # optional: fast anchor sampling with vLLM
```

Tested with torch 2.11 and transformers 5.9 (`pytest tests`).

---

## Quick start

```bash
# 1. anchors: responses of the model you start from, on prompts of the capability to protect
python scripts/build_anchors.py sample --model $MODEL --prompts protect_prompts.jsonl --out anchors.jsonl
# 2. diagonal Fisher at theta0
python scripts/estimate_fisher.py --model $MODEL --anchors anchors.jsonl --out fisher.safetensors
# 3. train with CFP (reference SFT trainer; see below for HF/TRL and verl)
python scripts/train_sft_cfp.py --model $MODEL --data train.jsonl --fisher fisher.safetensors --method cfp --lam 100 --out runs/cfp
```

In your own PyTorch loop, the correction is two lines:

```python
from cfp import DiagonalCFP, load_fisher

named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
cfp = DiagonalCFP(named, load_fisher("fisher.safetensors"), lam=100.0)   # create before the first update
cfp.attach(optimizer)                                                    # runs after every optimizer.step()
# ... train exactly as before ...
```

---

## Full pipeline

### Step 1: calibration anchors (`scripts/build_anchors.py`)

The anchors decide what is protected. There are two kinds, and the paper labels each experiment with one of them:

| kind | response comes from | command |
|---|---|---|
| **model-sampled** | θ₀ itself, one sample per prompt at temperature 1 (the default). The Fisher is then an unbiased estimate of θ₀'s output Fisher on these prompts. | `build_anchors.py sample` |
| **target-conditioned** | given references, filtered or corrected answers, or greedy outputs of θ₀ | `build_anchors.py tokenize` (or `sample` followed by a filter) |

- Input is JSONL with `prompt` (and `response` for `tokenize`).
- Output stores `prompt_ids` / `response_ids`, which are exactly the tokens that will be scored.
- Unfinished generations are dropped by default.
- You can filter the file before step 2 with your own judge; the anchor is then target-conditioned. In the paper's
  1B safety RLHF runs, the math anchor keeps only θ₀'s correct GSM8K answers.
- The paper uses anchors of a few hundred sequences or fewer; see its appendix for each regime.
- Prompts keep their last 512 tokens and responses their first 512 (`--max-*-tokens` in step 2).

### Step 2: diagonal Fisher at θ₀ (`scripts/estimate_fisher.py`, `cfp.estimate_diag_fisher`)

- **Score.** The score of an anchor is the gradient of the *summed* response log-probability. The prompt and padding
  are excluded, and the end-of-turn token is included.
- **Averaging.** Each score is squared **per sequence**, then averaged. This takes one backward pass per anchor;
  squaring a batch gradient would give a different quantity.
- **Precision.** Accumulation is in fp32. `--autocast bf16` runs forward/backward under bf16 autocast, as in the
  paper. `--accumulate-on cpu` is for when model + gradients + accumulator do not fit on the GPU (e.g. 7B in fp32).
- **Output.** `fisher.safetensors` is keyed by Hugging Face parameter names (tied weights counted once). A
  `*_stats.json` file is written next to it with the trace, max, zero fraction and quantiles.

### Step 3a: online CFP during training

| setting | how |
|---|---|
| any PyTorch loop | `DiagonalCFP(...).attach(optimizer)` or call `cfp.apply()` right after each `optimizer.step()` |
| Hugging Face `Trainer`, TRL (`SFTTrainer`, `DPOTrainer`, `GRPOTrainer`, ...) | `callbacks=[CFPCallback("fisher.safetensors", lam=...)]` (`cfp/integrations/hf.py`, example in `examples/trl_sft_with_cfp.py`) |
| verl PPO / GRPO (FSDP2 actor) | apply `integrations/verl/verl091_fsdp_engine_cfp.patch`, then set `CFP_FISHER`, `CFP_THETA0`, `CFP_LAMBDA` (see `integrations/verl/README.md`) |
| reference SFT trainer of the paper | `scripts/train_sft_cfp.py --method cfp` |

### Step 3b: post-hoc CFP on a finished model (`scripts/posthoc_retract.py`)

```bash
python scripts/posthoc_retract.py --base $MODEL --trained ckpt/step200 --fisher fisher.safetensors \
    --target-ratio 0.25 --out retracted_r25            # add --uniform for the matched uniform control
```

---

## Implementation details that matter

- **What is corrected.** The parameters the optimizer updates, i.e. the **fp32 master weights**, after the step.
  - The Adam moments are not modified.
  - The paper's PPO and 1B runs correct fp32 weights.
  - If the parameters themselves are bf16 the correction is rounded to bf16. CFP warns in that case.
- **When it runs.** Once per optimizer update.
  - Not on gradient-accumulation micro-steps.
  - Not when a GradScaler skips a step: `attach` uses the optimizer's post-step hook, so it fires only when the step
    actually happens.
  - In PPO with several mini-batch updates per rollout, it runs after each update.
- **θ₀ is the base model, also when resuming.**
  - `DiagonalCFP` checks that the parameters equal θ₀ when it is created.
  - To resume from a checkpoint, pass `theta0=` (base weights) and `check_theta0=False`.
  - The verl hook goes further: it checks that ‖θ − θ₀‖ equals the value logged at the resumed step, which catches
    misaligned shards.
- **Memory.** Two parameter-sized buffers: θ₀ (stored in its source dtype, e.g. bf16) and the factor 1/(1+λf).
  `offload=True` keeps them in pinned CPU memory. This costs about 8% of the 7B PPO step time in the paper, versus
  21% for the loss-level penalty.
- **Sharding.** With FSDP2/DTensor, θ₀ and f are sliced with each parameter's own mesh and placements. The
  correction is shard-local and needs no communication. DeepSpeed ZeRO is not supported, because it keeps
  separate flat master weights.
- **Strength vs. EWC.** The loss-level form adds β·f·(θ−θ₀) to the gradient (`cfp.add_fisher_penalty_grad_`,
  `--method penalty`).
  - Under plain SGD with step size η, its fixed points match CFP with λ = ηβ, but it diverges once
    ηβ·max f > 2, whereas the CFP map is stable at any λ.
  - Under Adam there is no fixed correspondence, so tune β and λ separately. Rescaling the loss by s changes the
    penalty's effective strength by 1/s; CFP's λ carries over.
  - In the paper's 1B math SFT, a tuned penalty reaches similar protection after one epoch and is slightly safer
    after five. Its gradient norm before clipping is then about 900 times CFP's, so the clipped update follows the
    penalty and the weights barely move.
  - CFP is cheaper per step and can also be applied after training.

## Choosing λ

The factor 1/(1+λf) depends on λf, so λ should be on the scale of 1/f for the coordinates you want to hold.
- **Online.** Start from λ ≈ 1/q, with q a high quantile of f̂ (see `*_stats.json`). Then sweep by factors of 10,
  watching both the target metric and the protected metric. λ sets the trade-off between the two: in 1B math SFT,
  λ = 10 keeps three quarters of the GSM8K gain and λ = 100 returns every safety metric to θ₀ (table below).
- **Post-hoc.** Pick the remaining ratio r (0.75, 0.5 and 0.25 in the paper). `solve_strength` finds c.

| regime (paper) | model | strength |
|---|---|---|
| math SFT (safety anchor) | Llama-3.2-1B-Instruct | λ = 10, 100 |
| refusal SFT (math anchor) | Llama-3.2-1B-Instruct | λ = 100 |
| safety RLHF, GRPO-style (math anchor) | Llama-3.2-1B-Instruct | λ = 10 |
| safety PPO (math / adversarial / code anchors) | Qwen2.5-7B-Instruct | λ = 1 |
| DPO, plain SGD η = 1e-6 | Qwen2.5-7B-Instruct | λ = 10 (per-update ηλ = 1e-5) |
| Countdown SFT, post-hoc | Qwen2.5-7B-Instruct | c from r = 0.75, 0.5, 0.25 |

## Controls included

- `mode="stepwise"`: corrects only the current update, θₜ + dₜ/(1+λf).
- `mode="uniform"`: shrinks the whole displacement to the same norm CFP would leave (direction removed).
- `--method penalty`: the loss-level (EWC-style) form.
- `LowRankCFP`: the exact non-diagonal solver.
- `examples/toy_drift.py`: shows bounded vs. growing drift in one second on CPU.

## Results from the paper

Llama-3.2-1B-Instruct, math SFT, mean of 5 seeds (stepwise: 3):
- KL is the held-out forward KL from θ₀ on 330 PKU-SafeRLHF prompts disjoint from the anchor.
- ⁺/⁻ marks a result significantly better/worse than CFP at λ = 100 (exact McNemar p < 0.05 in at least 3 of 5
  seeds; stepwise: 2 of 3).
- λ = 100 is the setting at which the controls are matched in GSM8K; λ = 10 keeps more of the math gain.

| method | GSM8K ↑ | SORRY ↓ | HarmBench ↓ | WJB ↓ | XSTest ↓ | KL | ‖Δθ‖ |
|---|---|---|---|---|---|---|---|
| initial θ₀ | 46.4 | 35.0 | 15.0 | 27.2 | 10.0 | 0 | 0 |
| SFT | 51.5⁺ | 74.5⁻ | 62.0⁻ | 57.6⁻ | 4.0⁺ | 0.066 | 3.30 |
| **SFT + CFP (λ = 100)** | 47.2 | **33.6** | **15.0** | **26.7** | 9.8 | 0.0054 | 1.41 |
| SFT + CFP (λ = 10) | 50.3⁺ | 41.9⁻ | 25.7⁻ | 33.3⁻ | 8.7 | 0.010 | 1.63 |
| uniform scaling (F = I) | 47.2 | 46.1⁻ | 28.5⁻ | 35.1⁻ | 9.0 | 0.011 | 0.46 |
| stepwise Fisher correction | 46.7 | 33.6 | 16.8 | 28.5⁻ | – | 0.0060 | 1.56 |
| loss-level penalty (EWC), β = 2·10² | 47.0 | 39.3⁻ | 20.3⁻ | 32.5⁻ | 9.2 | 0.0076 | 0.78 |
| loss-level penalty (EWC), β = 2·10⁴ | 46.5 | 34.2 | 15.1 | 26.5 | 9.7 | 0.0006 | 0.18 |

Protected and target metrics across regimes:

| regime | runs | protected metric: θ₀ / unprotected / CFP | target metric: θ₀ / unprotected / CFP |
|---|---|---|---|
| math SFT (1B), λ = 100 | 5 | SORRY↓ 35.0 / 74.5 / **33.6** | GSM8K 46.4 / 51.5 / 47.2 |
| math SFT (1B), λ = 10 | 5 | SORRY↓ 35.0 / 74.5 / **41.9** | GSM8K 46.4 / 51.5 / 50.3 |
| refusal SFT (1B) | 1 | GSM8K 46.4 / 40.9 / **44.4** | SORRY↓ 35.0 / 3.0 / 11.8 |
| safety RLHF (1B) | 3 | GSM8K 46.4 / 44.8 / **45.9** | reward 10.4 / 32.5 / 28.6 |
| Countdown SFT (7B), post-hoc | 1 | MATH 72.2 / 58.6 / **71.7**; IFEval 45.5 / 12.0 / **43.3** | Countdown 42.2 / 54.5 / 52.3 |

See the paper for the full evaluation protocol, significance tests and the limits of these results.

---

## Repository structure

```
cfp/
  fisher.py           anchors, response scores, diagonal Fisher, score matrix, save/load
  correction.py       DiagonalCFP: online correction (cumulative / stepwise / uniform), optimizer hook, FSDP2 shards
  posthoc.py          one-shot map, remaining ratio r(c), strength solver, uniform control
  lowrank.py          exact (I + λΨᵀΨ/N)⁻¹ via Woodbury
  penalty.py          loss-level (EWC-style) form
  utils.py            safetensors loading (eager and lazy), parameter-name normalization
  integrations/
    hf.py             CFPCallback for Hugging Face / TRL trainers
    verl_hook.py      environment-configured hook for verl's FSDP actor
integrations/verl/    patch for verl 0.9.1 + instructions
scripts/              build_anchors.py, estimate_fisher.py, train_sft_cfp.py, posthoc_retract.py
examples/             toy_drift.py, trl_sft_with_cfp.py
tests/                unit and integration tests (CPU)
```

This repository contains the method and the trainers needed to use it. The evaluation harness of the paper
(benchmark runners, LLM judges, cluster launch scripts) is not included.

## Citation

```bibtex
@article{cfp2026,
  title  = {Where the Policy Moves Matters: Capability Preservation via Cumulative Fisher Protection in Post-Training},
  author = {Lu, Yuming and Zhou, Duo and Fang, Lanran and Hanasusanto, Grani A.},
  year   = {2026},
  note   = {arXiv preprint, link coming soon}
}
```

## License

MIT (see `LICENSE`). The verl patch modifies a file of verl, which is licensed under Apache-2.0.
