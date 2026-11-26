"""Loss-level (EWC-style) form of the same quadratic, for comparison.

Adding  beta/2 * sum_i f_i (theta_i - theta0_i)^2  to the loss adds  beta * f * (theta - theta0)  to the gradient,
before clipping and the optimizer. Under plain gradient descent with step size eta the fixed points coincide with
CFP at lam = eta * beta; under Adam the penalty gradient is rescaled by the preconditioner, so there is no fixed
correspondence between beta and lam, and the two must be tuned separately.
"""
from __future__ import annotations

from typing import Iterable, Mapping

import torch

__all__ = ["add_fisher_penalty_grad_"]


@torch.no_grad()
def add_fisher_penalty_grad_(named_params: Iterable, theta0: Mapping[str, torch.Tensor],
                             fisher: Mapping[str, torch.Tensor], beta: float) -> float:
    """Add beta * f * (theta - theta0) to each parameter's .grad. Call after backward(), before clipping and
    optimizer.step(). Returns the penalty value beta/2 * sum f (theta - theta0)^2."""
    pen = 0.0
    for n, p in named_params:
        if p.grad is None:
            continue
        x = p.detach().float() - theta0[n].to(p.device).float()
        f = fisher[n].to(p.device).float()
        p.grad.add_((beta * f * x).to(p.grad.dtype))
        pen += float((f * x.square()).sum(dtype=torch.float64))
    return 0.5 * beta * pen
