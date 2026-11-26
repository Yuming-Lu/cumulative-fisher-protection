"""Exact (non-diagonal) CFP through the Woodbury identity.

With the sample Fisher F = Psi^T Psi / N built from N anchor scores (Psi is N x D),

    (I + lam F)^{-1} u = u - alpha Psi^T (I_N + alpha Psi Psi^T)^{-1} Psi u,     alpha = lam / N,

so one N x N Cholesky factor, computed once, gives the exact correction at O(N D + N^2) per update and N D memory.
This is the reference solver used to check the diagonal approximation on small models; the paper's large-scale
runs use the diagonal form (``DiagonalCFP``).
"""
from __future__ import annotations

import torch

__all__ = ["LowRankCFP"]


class LowRankCFP:
    def __init__(self, scores: torch.Tensor, lam: float, *, dtype: torch.dtype = torch.float64):
        if scores.dim() != 2:
            raise ValueError("scores must be N x D")
        self.psi = scores.to(dtype)
        self.n = self.psi.shape[0]
        self.alpha = float(lam) / self.n
        gram = self.psi @ self.psi.T
        k = torch.eye(self.n, dtype=dtype, device=self.psi.device) + self.alpha * gram
        self.chol = torch.linalg.cholesky(k)

    def solve(self, u: torch.Tensor) -> torch.Tensor:
        """(I + lam F)^{-1} u for a flat displacement u (length D)."""
        u64 = u.to(self.psi.dtype).flatten()
        q = torch.cholesky_solve((self.psi @ u64).unsqueeze(1), self.chol).squeeze(1)
        return (u64 - self.alpha * (self.psi.T @ q)).to(u.dtype).view_as(u)

    def dense_fisher(self) -> torch.Tensor:
        return self.psi.T @ self.psi / self.n

    @torch.no_grad()
    def apply_(self, params: list[torch.Tensor], theta0_flat: torch.Tensor) -> None:
        """theta <- theta0 + (I + lam F)^{-1} (theta - theta0) for a list of parameters (flattened in order)."""
        flat = torch.cat([p.detach().flatten().to(theta0_flat.dtype) for p in params])
        z = self.solve(flat - theta0_flat)
        new = theta0_flat + z
        i = 0
        for p in params:
            k = p.numel()
            p.copy_(new[i:i + k].view_as(p).to(p.dtype))
            i += k
