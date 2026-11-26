"""Online diagonal CFP: a closed-form correction applied after every update of the base optimizer.

After the optimizer has produced theta (= theta_t + d_t), CFP replaces it by

    theta_{t+1} = theta0 + (theta - theta0) / (1 + lam * f)            (mode="cumulative", the method)

which is the minimizer of  1/2 ||z - u||^2 + lam/2 * z^T diag(f) z  over the displacement z, with
u = theta_t - theta0 + d_t the displacement the optimizer proposes. The loss, the gradients and the optimizer
state (e.g. Adam's moments) are not touched. Two controls from the paper are included:

    mode="stepwise":  theta_{t+1} = theta_t + d_t / (1 + lam * f)      (corrects only the current update)
    mode="uniform":   theta_{t+1} = theta0 + a_t (theta - theta0),  a_t = ||(theta - theta0) / (1 + lam f)|| / ||theta - theta0||
                      (same displacement norm as CFP, no direction)

Supported parameter layouts: ordinary tensors (single device, DDP) and FSDP2 / DTensor shards, for which theta0
and f are sliced with the parameter's own device mesh and placements, so the correction is shard-local and needs
no communication (only the optional norm statistics are all-reduced).
"""
from __future__ import annotations

import math
import warnings
from typing import Iterable, Mapping

import torch
import torch.distributed as dist

__all__ = ["DiagonalCFP"]

_MODES = ("cumulative", "stepwise", "uniform")


def _local(p: torch.Tensor) -> torch.Tensor:
    return p.to_local() if hasattr(p, "to_local") else p


def _is_dtensor(p) -> bool:
    return hasattr(p, "device_mesh") and hasattr(p, "placements")


def _slice_like(full: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    """The part of a full (unsharded) tensor that lives on this rank for parameter p."""
    if _is_dtensor(p):
        from torch.distributed.tensor import distribute_tensor

        # src_data_rank=None: every rank holds the full tensor and slices it locally (no communication)
        return distribute_tensor(full.to(_local(p).device), p.device_mesh, p.placements, src_data_rank=None).to_local()
    return full


class DiagonalCFP:
    """Diagonal Cumulative Fisher Protection.

    Args:
        named_params: iterable of (name, parameter) -- the tensors the optimizer updates. With mixed precision
            these must be the fp32 master weights (as in plain PyTorch AMP or FSDP with fp32 sharded params).
        fisher: {name: diagonal Fisher (full shape)} estimated at theta0 (``cfp.estimate_diag_fisher``).
        lam: strength lambda >= 0 (constant over training).
        theta0: {name: full tensor} with the initial parameters. If None, the current parameters are taken as
            theta0, so the object must be created before the first optimizer update. Pass it explicitly when
            resuming a run (theta0 is the base model, not the checkpoint).
        mode: "cumulative" (CFP), "stepwise" or "uniform" (controls, see module docstring).
        offload: keep theta0 and the per-coordinate factor on CPU (pinned) instead of the parameter's device.
        theta0_dtype: storage dtype of theta0. Default: the dtype of the source (the given theta0 tensors, or the
            parameters), which is exact; e.g. a bf16 base checkpoint is kept in bf16 (half the memory of fp32).
            An explicit dtype is only accepted if it represents theta0 exactly.
        check_theta0: verify that the parameters equal theta0 when the object is created (skip when resuming).
        track_norms: compute ||theta - theta0|| before/after each correction (one extra pass, all-reduced for
            sharded parameters); available in ``last_stats``.
    """

    def __init__(self, named_params: Iterable, fisher: Mapping[str, torch.Tensor], lam: float, *,
                 theta0: Mapping[str, torch.Tensor] | None = None, mode: str = "cumulative", offload: bool = False,
                 theta0_dtype: torch.dtype | None = None, check_theta0: bool = True, track_norms: bool = True,
                 name_fn=None):
        if mode not in _MODES:
            raise ValueError(f"mode must be one of {_MODES}")
        if lam < 0:
            raise ValueError("lam must be >= 0")
        self.lam, self.mode, self.offload, self.track_norms = float(lam), mode, offload, track_norms
        self.steps = 0
        self.last_stats: dict = {}
        self._sharded = False
        self._entries = []  # (param, theta0 local, scale local)
        self._prev = None   # stepwise: snapshot of theta_t taken before the optimizer step
        name_fn = name_fn or (lambda n: n)
        for name, p in named_params:
            key = name_fn(name)
            if key not in fisher:
                raise KeyError(f"no Fisher entry for parameter {key}")
            f_full = fisher[key].float()
            if f_full.shape != p.shape:
                raise ValueError(f"Fisher shape {tuple(f_full.shape)} != parameter shape {tuple(p.shape)} for {key}")
            if not torch.isfinite(f_full).all() or (f_full < 0).any():
                raise ValueError(f"invalid Fisher entries for {key}")
            self._sharded |= _is_dtensor(p)
            loc = _local(p)
            with torch.no_grad():
                scale = _slice_like(1.0 / (1.0 + self.lam * f_full), p).to(loc.device)
                if theta0 is None:
                    src_dtype = loc.dtype
                    t0 = loc.detach().float().clone()
                else:
                    src = theta0[key]
                    if tuple(src.shape) != tuple(p.shape):
                        raise ValueError(f"theta0 shape {tuple(src.shape)} != parameter shape {tuple(p.shape)} for {key}")
                    src_dtype = src.dtype
                    t0 = _slice_like(src.float(), p).to(loc.device)
                    if check_theta0 and loc.numel() and not torch.equal(loc.detach().float(), t0):
                        raise ValueError(f"parameter {key} does not equal theta0 (pass check_theta0=False when resuming)")
                if t0.shape != loc.shape or scale.shape != loc.shape:
                    raise ValueError(f"local shard shape mismatch for {key}")
                store = theta0_dtype or (src_dtype if src_dtype.is_floating_point else torch.float32)
                if store != torch.float32:
                    t0_low = t0.to(store)
                    if not torch.equal(t0_low.float(), t0):
                        raise ValueError(f"theta0 of {key} is not exactly representable in {store}")
                    t0 = t0_low
            if offload:
                pin = torch.cuda.is_available()
                t0, scale = t0.cpu(), scale.cpu()
                if pin:
                    t0, scale = t0.pin_memory(), scale.pin_memory()
            self._entries.append((p, t0, scale))
        if not self._entries:
            raise ValueError("no parameters")
        dtypes = {_local(p).dtype for p, _, _ in self._entries}
        if dtypes - {torch.float32, torch.float64}:
            warnings.warn("CFP is applied to low-precision parameters; the correction is rounded to their dtype "
                          "(the paper applies it to fp32 master weights except in one bf16 trainer)", stacklevel=2)

    # ------------------------------------------------------------------ helpers
    def _dev(self, t, like):
        return t.to(like.device, non_blocking=True) if t.device != like.device else t

    def _allreduce(self, *xs):
        if self._sharded and dist.is_available() and dist.is_initialized():
            for x in xs:
                dist.all_reduce(x)

    def _zero(self):
        return torch.zeros((), dtype=torch.float64, device=_local(self._entries[0][0]).device)

    # ------------------------------------------------------------------ the correction
    @torch.no_grad()
    def snapshot(self) -> None:
        """stepwise mode: record theta_t right before the optimizer step (done by ``attach``)."""
        if self.mode == "stepwise":
            self._prev = [_local(p).detach().float().clone() for p, _, _ in self._entries]

    @torch.no_grad()
    def apply(self) -> dict:
        """Correct the parameters in place. Call exactly once after every optimizer update that changed them."""
        if self.mode == "uniform":
            stats = self._apply_uniform()
        else:
            if self.mode == "stepwise" and self._prev is None:
                raise RuntimeError("stepwise mode needs snapshot() before the optimizer step (use attach())")
            pre, post = self._zero(), self._zero()
            for i, (p, t0, s) in enumerate(self._entries):
                loc = _local(p)
                if not loc.numel():
                    continue
                t0d, sd = self._dev(t0, loc).float(), self._dev(s, loc)
                if self.mode == "cumulative":
                    d = loc.float() - t0d                       # u_t = theta_t - theta0 + d_t
                    if self.track_norms:
                        pre += torch.sum(d.square(), dtype=torch.float64)
                    d.mul_(sd)                                  # (I + lam F)^-1 u_t, F diagonal
                    loc.copy_((t0d + d).to(loc.dtype))
                    if self.track_norms:
                        post += torch.sum(d.square(), dtype=torch.float64)
                else:                                           # stepwise: only d_t is corrected
                    prev = self._prev[i]
                    if self.track_norms:
                        pre += torch.sum((loc.float() - t0d).square(), dtype=torch.float64)
                    new = prev + (loc.float() - prev).mul_(sd)
                    loc.copy_(new.to(loc.dtype))
                    if self.track_norms:
                        post += torch.sum((new - t0d).square(), dtype=torch.float64)
            self._prev = None
            stats = {}
            if self.track_norms:
                self._allreduce(pre, post)
                stats = {"disp_before": math.sqrt(pre.item()), "disp_after": math.sqrt(post.item())}
        self.steps += 1
        stats["step"] = self.steps
        self.last_stats = stats
        return stats

    def _apply_uniform(self) -> dict:
        pre, cfp = self._zero(), self._zero()
        for p, t0, s in self._entries:  # pass 1: ||D|| and ||D s||, no writes
            loc = _local(p)
            if not loc.numel():
                continue
            d = loc.float() - self._dev(t0, loc).float()
            pre += torch.sum(d.square(), dtype=torch.float64)
            cfp += torch.sum((d * self._dev(s, loc)).square(), dtype=torch.float64)
        self._allreduce(pre, cfp)
        a = math.sqrt(cfp.item() / pre.item()) if pre.item() > 0 else 1.0
        for p, t0, _ in self._entries:  # pass 2: theta0 + a * D
            loc = _local(p)
            if not loc.numel():
                continue
            t0d = self._dev(t0, loc).float()
            loc.copy_((t0d + (loc.float() - t0d).mul_(a)).to(loc.dtype))
        return {"disp_before": math.sqrt(pre.item()), "disp_after": a * math.sqrt(pre.item()), "alpha": a}

    # ------------------------------------------------------------------ optimizer integration
    def attach(self, optimizer: torch.optim.Optimizer):
        """Run the correction after every ``optimizer.step()``.

        Uses ``Optimizer.register_step_post_hook`` on the underlying torch optimizer (wrappers such as
        accelerate's ``AcceleratedOptimizer`` are unwrapped), so it fires once per real update: not on
        gradient-accumulation micro-steps, and not when a GradScaler skips a step with inf/nan gradients.
        Returns the hook handles (call ``.remove()`` to detach).
        """
        opt = optimizer
        while isinstance(getattr(opt, "optimizer", None), torch.optim.Optimizer):
            opt = opt.optimizer
        if not isinstance(opt, torch.optim.Optimizer):
            raise TypeError(f"cannot attach to {type(optimizer).__name__}; call cfp.apply() after each step instead")
        # The optimizer must update these very tensors. Engines that keep separate flat master copies
        # (e.g. DeepSpeed ZeRO) would overwrite the correction, so they are rejected here.
        opt_ids = {id(q) for g in opt.param_groups for q in g["params"]}
        if not any(id(p) in opt_ids for p, _, _ in self._entries):
            raise ValueError("none of the protected parameters is updated by this optimizer "
                             "(separate master weights?); apply the correction to the master weights instead")
        handles = [opt.register_step_post_hook(lambda *_a, **_k: self.apply())]
        if self.mode == "stepwise":
            handles.append(opt.register_step_pre_hook(lambda *_a, **_k: self.snapshot()))
        return handles

    # ------------------------------------------------------------------ diagnostics
    @torch.no_grad()
    def displacement_norm(self) -> float:
        acc = self._zero()
        for p, t0, _ in self._entries:
            loc = _local(p)
            if loc.numel():
                acc += torch.sum((loc.float() - self._dev(t0, loc).float()).square(), dtype=torch.float64)
        self._allreduce(acc)
        return math.sqrt(acc.item())

    @torch.no_grad()
    def fisher_drift(self, fisher_local: Mapping | None = None) -> float:
        """Quadratic drift sum_i f_i (theta_i - theta0_i)^2 under the protection Fisher (recovered from the
        stored factor: f = (1/s - 1) / lam); a proxy for the change of the protected behavior."""
        if self.lam == 0:
            raise ValueError("needs lam > 0")
        acc = self._zero()
        for p, t0, s in self._entries:
            loc = _local(p)
            if loc.numel():
                sd = self._dev(s, loc)
                f = (1.0 / sd - 1.0) / self.lam
                acc += torch.sum(f * (loc.float() - self._dev(t0, loc).float()).square(), dtype=torch.float64)
        self._allreduce(acc)
        return acc.item()
