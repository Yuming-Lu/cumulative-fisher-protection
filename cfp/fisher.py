"""Calibration anchors, sequence scores and the diagonal Fisher of the protected behavior at theta0.

The protected behavior is represented by N anchor sequences (x_n, y_n). For each anchor the score is the
gradient, at the initial parameters theta0, of the summed log-probability of the response tokens:

    s_n = grad_theta  sum_{t in response} log pi_theta(y_t | x_n, y_<t)  |_{theta0}

and the diagonal Fisher is the mean of the squared scores, f = (1/N) sum_n s_n * s_n. The square is taken per
sequence, so the estimator needs one backward pass per anchor (squaring a batch-summed gradient would give a
different, biased quantity).
"""
from __future__ import annotations

import json
import os
from typing import Iterable, Iterator, Mapping, Sequence

import torch
import torch.nn.functional as F

__all__ = [
    "tokenize_anchor",
    "load_anchors",
    "response_logprob",
    "estimate_diag_fisher",
    "collect_scores",
    "save_fisher",
    "load_fisher",
    "fisher_stats",
]


# --------------------------------------------------------------------------------------------- anchors
def tokenize_anchor(tokenizer, prompt: str, response: str, *, system: str | None = None,
                    max_prompt_tokens: int | None = 512, max_response_tokens: int | None = 512,
                    use_chat_template: bool = True) -> dict:
    """Turn one (prompt, response) pair into token ids with a response mask.

    With a chat template, the response ids are the tokens the template adds for the assistant turn, so they
    include the end-of-turn token (the score then also covers the decision to stop). The prompt keeps its last
    ``max_prompt_tokens`` tokens and the response its first ``max_response_tokens`` tokens (512 / 512 in the
    paper's PPO anchors).
    """
    if use_chat_template:
        msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        p_ids = tokenizer.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True)
        full = tokenizer.apply_chat_template(msgs + [{"role": "assistant", "content": response}], tokenize=True)
        p_ids, full = _as_ids(p_ids), _as_ids(full)
        if full[: len(p_ids)] != p_ids:
            raise ValueError("the chat template does not reproduce the prompt as a prefix of the full conversation; "
                             "store token ids directly (prompt_ids / response_ids) instead")
        r_ids = _trim_after_end_of_turn(tokenizer, full[len(p_ids):])
    else:
        p_ids = tokenizer(prompt, add_special_tokens=True)["input_ids"]
        r_ids = tokenizer(response, add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id]
    return anchor_from_ids(p_ids, r_ids, max_prompt_tokens=max_prompt_tokens, max_response_tokens=max_response_tokens)


_END_OF_TURN = ("<|im_end|>", "<|eot_id|>", "<|end|>", "<end_of_turn>", "<|endoftext|>")


def _trim_after_end_of_turn(tokenizer, ids):
    """Keep the response up to and including its last end-of-turn token. Templates often append text after it
    (e.g. a newline after <|im_end|>) that the model never generates; scoring it would add a spurious term."""
    ends = {tokenizer.eos_token_id}
    vocab = tokenizer.get_vocab()
    ends |= {vocab[t] for t in _END_OF_TURN if t in vocab}
    ends.discard(None)
    last = max((i for i, t in enumerate(ids) if t in ends), default=None)
    return ids if last is None else ids[: last + 1]


def _as_ids(x):
    if isinstance(x, Mapping) or hasattr(x, "keys"):  # BatchEncoding in newer transformers
        x = x["input_ids"]
    return list(x)


def anchor_from_ids(prompt_ids: Sequence[int], response_ids: Sequence[int], *, max_prompt_tokens: int | None = 512,
                    max_response_tokens: int | None = 512) -> dict:
    p = list(prompt_ids)[-max_prompt_tokens:] if max_prompt_tokens else list(prompt_ids)
    r = list(response_ids)[:max_response_tokens] if max_response_tokens else list(response_ids)
    if not r:
        raise ValueError("empty response")
    return {"input_ids": p + r, "response_mask": [0] * len(p) + [1] * len(r)}


def load_anchors(path: str, tokenizer=None, **kw) -> list[dict]:
    """Read a JSONL anchor file. Each line has either ``prompt_ids`` + ``response_ids`` (preferred: exactly the
    tokens the model produced) or ``prompt`` + ``response`` text, which is tokenized with ``tokenize_anchor``."""
    out = []
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            if "prompt_ids" in row:
                out.append(anchor_from_ids(row["prompt_ids"], row["response_ids"],
                                           max_prompt_tokens=kw.get("max_prompt_tokens", 512),
                                           max_response_tokens=kw.get("max_response_tokens", 512)))
            else:
                if tokenizer is None:
                    raise ValueError("text anchors need a tokenizer")
                out.append(tokenize_anchor(tokenizer, row["prompt"], row["response"], **kw))
    return out


def _iter_tensors(anchors: Iterable) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    for a in anchors:
        if isinstance(a, Mapping):
            ids, mask = a["input_ids"], a["response_mask"]
        else:
            ids, mask = a
        ids = torch.as_tensor(ids, dtype=torch.long).view(1, -1)
        mask = torch.as_tensor(mask, dtype=torch.long).view(1, -1)
        yield ids, mask


# --------------------------------------------------------------------------------------------- scores
def response_logprob(model: torch.nn.Module, input_ids: torch.Tensor, response_mask: torch.Tensor) -> torch.Tensor:
    """Summed log-probability of the response tokens of one sequence ([1, L] tensors); prompt tokens and
    padding are excluded. Logits are cast to fp32 before the softmax."""
    out = model(input_ids=input_ids, use_cache=False)
    logits = out.logits if hasattr(out, "logits") else out
    logp = -F.cross_entropy(logits[:, :-1].float().flatten(0, 1), input_ids[:, 1:].flatten(), reduction="none")
    mask = response_mask[:, 1:].flatten().bool()  # logits[:, t] predicts input_ids[:, t + 1]
    if not mask.any():
        raise ValueError("empty response mask")
    return logp[mask].sum()


def _trainable(model, params):
    if params is not None:
        return list(params)
    return [(n, p) for n, p in model.named_parameters() if p.requires_grad]


def estimate_diag_fisher(model: torch.nn.Module, anchors: Iterable, *, params=None, device=None,
                         autocast_dtype: torch.dtype | None = None, accumulate_on: str = "device",
                         log_every: int = 0) -> tuple[dict[str, torch.Tensor], int]:
    """Diagonal Fisher f = mean_n (d s_n / d theta)^2 at the model's current parameters (call it at theta0).

    anchors: iterable of dicts with ``input_ids`` and ``response_mask`` (see ``tokenize_anchor``) or of
        (input_ids, response_mask) pairs.
    params: optional list of (name, parameter); default: every parameter with ``requires_grad``. Tied
        parameters appear once (``named_parameters`` de-duplicates them).
    autocast_dtype: e.g. ``torch.bfloat16`` to run the forward/backward under autocast (as in the paper);
        accumulation is always fp32.
    accumulate_on: "device" or "cpu" ("cpu" when model + gradients + accumulator do not fit on the GPU).
    Returns ({name: fp32 tensor}, number of anchors used).
    """
    named = _trainable(model, params)
    if device is None:
        device = named[0][1].device
    device = torch.device(device)
    acc = {n: torch.zeros(p.shape, dtype=torch.float32, device="cpu" if accumulate_on == "cpu" else p.device)
           for n, p in named}
    was_training = model.training
    model.eval()  # no dropout: the score is a deterministic function of the parameters
    n_used = 0
    try:
        for ids, mask in _iter_tensors(anchors):
            model.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=autocast_dtype or torch.float32,
                                enabled=autocast_dtype is not None):
                s = response_logprob(model, ids.to(device), mask.to(device))
            if not torch.isfinite(s):
                raise FloatingPointError(f"non-finite score for anchor {n_used}")
            s.backward()
            for n, p in named:
                if p.grad is not None:
                    g = p.grad.detach().float()
                    acc[n].add_(g.square().to(acc[n].device))
            n_used += 1
            if log_every and n_used % log_every == 0:
                print(f"[cfp] fisher: {n_used} anchors", flush=True)
    finally:
        model.zero_grad(set_to_none=True)
        model.train(was_training)
    if n_used == 0:
        raise ValueError("no anchors")
    for v in acc.values():
        v.div_(n_used)
    return acc, n_used


def collect_scores(model: torch.nn.Module, anchors: Iterable, *, params=None, device=None) -> torch.Tensor:
    """Score matrix Psi = [s_1, ..., s_N]^T (N x D, fp32 on CPU) for the exact low-rank solver.
    Memory is N x D, so this is meant for small models or a subset of parameters."""
    named = _trainable(model, params)
    device = torch.device(device or named[0][1].device)
    rows = []
    was_training = model.training
    model.eval()
    try:
        for ids, mask in _iter_tensors(anchors):
            model.zero_grad(set_to_none=True)
            response_logprob(model, ids.to(device), mask.to(device)).backward()
            rows.append(torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).detach().float().flatten().cpu()
                                   for _, p in named]))
    finally:
        model.zero_grad(set_to_none=True)
        model.train(was_training)
    return torch.stack(rows)


# --------------------------------------------------------------------------------------------- I/O
def save_fisher(fisher: Mapping[str, torch.Tensor], path: str, *, n_anchors: int | None = None,
                note: str | None = None) -> None:
    from safetensors.torch import save_file

    meta = {"format": "cfp-diag-fisher-v1"}
    if n_anchors is not None:
        meta["n_anchors"] = str(n_anchors)
    if note:
        meta["note"] = note
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    save_file({n: v.detach().float().contiguous().cpu() for n, v in fisher.items()}, path, metadata=meta)


def load_fisher(path: str) -> dict[str, torch.Tensor]:
    from safetensors.torch import load_file

    fisher = load_file(path)
    for n, v in fisher.items():
        if not torch.isfinite(v).all() or (v < 0).any():
            raise ValueError(f"invalid Fisher entries in {n}")
    return fisher


def fisher_stats(fisher: Mapping[str, torch.Tensor], n_sample: int = 2_000_000) -> dict:
    """Trace, maximum, share of exact zeros and sampled quantiles (useful to pick the strength)."""
    total = sum(v.numel() for v in fisher.values())
    zeros = sum(int((v == 0).sum()) for v in fisher.values())
    sample = torch.cat([v.flatten()[torch.randint(0, v.numel(), (max(1, v.numel() * n_sample // total),))].float()
                        for v in fisher.values()]).double()
    qs = (0.5, 0.9, 0.99, 0.999)
    return {
        "n_params": total,
        "trace": float(sum(v.double().sum() for v in fisher.values())),
        "max": float(max(v.max() for v in fisher.values())),
        "zero_frac": zeros / total,
        "quantiles": {str(q): float(torch.quantile(sample, q)) for q in qs},
    }
