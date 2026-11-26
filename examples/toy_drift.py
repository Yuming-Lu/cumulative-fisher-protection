#!/usr/bin/env python
"""Why the correction is applied to the accumulated displacement (runs on CPU in a second).

Two coordinates: coordinate 0 is irrelevant to the protected behavior (f = 0), coordinate 1 is sensitive
(f = 1). Every update proposes the same step d = (0.05, 0.05), as a target loss that keeps pulling would.

  * no protection: both coordinates drift linearly, d * t.
  * stepwise:      theta_{t+1} = theta_t + d / (1 + lam f): the sensitive drift is slowed but still grows ~ t.
  * CFP:           theta_{t+1} = theta0 + (theta_t - theta0 + d) / (1 + lam f): the sensitive drift converges to
                   d / (lam f) whatever the horizon, while the insensitive coordinate moves freely.
"""
import torch

from cfp import DiagonalCFP


def run(mode, lam, T):
    w = torch.nn.Parameter(torch.zeros(2))
    opt = torch.optim.SGD([w], lr=1.0)
    fisher = {"w": torch.tensor([0.0, 1.0])}
    cfp = None
    if mode != "none":
        cfp = DiagonalCFP([("w", w)], fisher, lam, mode=mode, track_norms=False)
        cfp.attach(opt)
    for _ in range(T):
        opt.zero_grad()
        w.grad = -torch.tensor([0.05, 0.05])  # SGD step d = +0.05 on both coordinates
        opt.step()
    return w.detach()


if __name__ == "__main__":
    lam = 1.0
    print(f"lambda = {lam}; sensitive coordinate f = 1, limit d/(lam f) = {0.05 / lam:.3f}")
    print(f"{'T':>6} | {'none':>15} | {'stepwise':>15} | {'cfp (cumulative)':>18}")
    for T in (1, 10, 100, 1000):
        a, b, c = (run(m, lam, T) for m in ("none", "stepwise", "cumulative"))
        fmt = lambda v: f"({v[0]:6.2f}, {v[1]:6.3f})"
        print(f"{T:>6} | {fmt(a):>15} | {fmt(b):>15} | {fmt(c):>18}")
