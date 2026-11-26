"""Post-hoc CFP: apply the same map once to a finished model.

    theta' = theta0 + (theta_T - theta0) / (1 + c * f)

The strength c is chosen through the remaining displacement ratio

    r(c) = || (theta_T - theta0) / (1 + c f) || / || theta_T - theta0 ||,

which is monotone non-increasing in c, so a target ratio (r = 0.5 or 0.25 in the paper) fixes c by bisection.
The matched control is uniform retraction to the same distance, theta0 + r (theta_T - theta0).
All tensors are dicts {name: tensor}; norms are accumulated in fp64.
"""
from __future__ import annotations

import math
from typing import Mapping

import torch

__all__ = ["remaining_ratio", "min_ratio", "solve_strength", "cfp_retract", "uniform_retract", "measured_ratio"]

Tensors = Mapping[str, torch.Tensor]


def _sumsq(t: torch.Tensor) -> float:
    return float(torch.sum(t.float().square(), dtype=torch.float64))


def remaining_ratio(delta: Tensors, fisher: Tensors, c: float) -> float:
    num = den = 0.0
    for n, d in delta.items():
        den += _sumsq(d)
        num += _sumsq(d / (1.0 + c * fisher[n].to(d.device)))
    if den == 0:
        raise ValueError("theta_T equals theta0")
    return math.sqrt(num / den)


def min_ratio(delta: Tensors, fisher: Tensors) -> float:
    """Limit of r(c) as c -> infinity: the displacement on coordinates with f = 0 cannot be retracted."""
    num = den = 0.0
    for n, d in delta.items():
        den += _sumsq(d)
        num += _sumsq(d[fisher[n].to(d.device) == 0])
    return math.sqrt(num / den)


def solve_strength(delta: Tensors, fisher: Tensors, target: float, *, tol: float = 1e-4,
                   max_iter: int = 200) -> tuple[float, float]:
    """Strength c with r(c) = target: exponential bracketing, then bisection on log c. Returns (c, r(c))."""
    if not 0 < target < 1:
        raise ValueError("target ratio must be in (0, 1)")
    floor = min_ratio(delta, fisher)
    if target <= floor:
        raise ValueError(f"target {target} is unreachable: r(c) >= {floor:.4f} for every c")
    lo, hi = 0.0, 1.0
    while remaining_ratio(delta, fisher, hi) > target:
        lo, hi = hi, hi * 10.0
        if hi > 1e30:
            raise RuntimeError("bracketing failed")
    mid, r = hi, remaining_ratio(delta, fisher, hi)
    for _ in range(max_iter):
        mid = math.sqrt(lo * hi) if lo > 0 else hi / 2.0
        r = remaining_ratio(delta, fisher, mid)
        if abs(r - target) < tol:
            break
        if r > target:
            lo = mid
        else:
            hi = mid
    return mid, r


def cfp_retract(theta0: Tensors, thetaT: Tensors, fisher: Tensors, c: float) -> dict[str, torch.Tensor]:
    return {n: theta0[n].float() + (thetaT[n].float() - theta0[n].float()) / (1.0 + c * fisher[n].float())
            for n in thetaT}


def uniform_retract(theta0: Tensors, thetaT: Tensors, alpha: float) -> dict[str, torch.Tensor]:
    return {n: theta0[n].float() + alpha * (thetaT[n].float() - theta0[n].float()) for n in thetaT}


def measured_ratio(theta0: Tensors, thetaT: Tensors, theta_new: Tensors) -> float:
    num = den = 0.0
    for n in thetaT:
        den += _sumsq(thetaT[n].float() - theta0[n].float())
        num += _sumsq(theta_new[n].float() - theta0[n].float())
    return math.sqrt(num / den)
