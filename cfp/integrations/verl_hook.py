"""Online CFP inside verl's FSDP actor (PPO, GRPO, ...), configured through environment variables.

Patch (see integrations/verl/): in the actor engine's ``optimizer_step``

    _cfp = verl_hook.module_if_enabled()
    if _cfp is not None: _cfp.before_step(self.module)      # before clipping / optimizer.step()
    ...
    self.optimizer.step()
    if _cfp is not None: _cfp.after_step()                  # only when the step was actually taken

Environment:
    CFP_FISHER       path to fisher.safetensors (estimated at theta0); CFP is off when unset
    CFP_THETA0       base model directory (safetensors) = theta0
    CFP_LAMBDA       strength lambda (CFP_C is accepted as an alias)
    CFP_MODE         cumulative (default) | uniform (equal-norm control) | stepwise (ablation)
    CFP_LOG          optional CSV of displacement norms per optimizer update (written by rank 0)
    CFP_RESUME_STEP  k > 0 when the actor resumes from the step-k checkpoint (needs the existing CFP_LOG)

Each FSDP2 parameter is a DTensor; theta0 and the factor 1/(1+lam f) are sliced with the parameter's own mesh and
placements, kept on CPU (pinned), and applied shard-locally. theta0 is stored in the base checkpoint's dtype
(bf16 for most released models) after checking that this is exact. Before the first update every shard must equal
theta0; on resume, ||theta - theta0|| must instead equal the logged value of step k (relative 1e-4), which a
misaligned theta0 cannot pass.
"""
from __future__ import annotations

import os

import torch
import torch.distributed as dist

from ..correction import DiagonalCFP
from ..utils import LazyTensors, strip_wrapper_prefixes

_STATE = None


def enabled() -> bool:
    return bool(os.environ.get("CFP_FISHER"))


def module_if_enabled():
    import sys

    return sys.modules[__name__] if enabled() else None


class _Hook:
    def __init__(self, module: torch.nn.Module):
        lam = os.environ.get("CFP_LAMBDA", os.environ.get("CFP_C"))
        if lam is None:
            raise ValueError("set CFP_LAMBDA")
        self.mode = os.environ.get("CFP_MODE", "cumulative")
        self.log = os.environ.get("CFP_LOG")
        self.resume = int(os.environ.get("CFP_RESUME_STEP", "0") or 0)
        self.rank = dist.get_rank() if dist.is_initialized() else 0
        # lazy views: each rank reads one full tensor at a time and keeps only its own shard
        fisher = LazyTensors(os.environ["CFP_FISHER"])
        theta0 = LazyTensors(os.environ["CFP_THETA0"])
        named = [(n, p) for n, p in module.named_parameters() if p.requires_grad]
        self.cfp = DiagonalCFP(named, fisher, float(lam), theta0=theta0, mode=self.mode, offload=True,
                               check_theta0=self.resume == 0, name_fn=strip_wrapper_prefixes)
        self.cfp.steps = self.resume
        if self.resume:
            self._check_resume()
        elif self.rank == 0 and self.log:
            with open(self.log, "w") as f:
                f.write("step,disp_before,disp_after,ratio\n")
        if self.rank == 0:
            print(f"[CFP] armed: mode={self.mode} lambda={lam} params={len(named)} step={self.resume}", flush=True)

    def _check_resume(self):
        norm = self.cfp.displacement_norm()
        if not (self.log and os.path.exists(self.log)):
            raise RuntimeError("CFP_RESUME_STEP needs the existing CFP_LOG")
        with open(self.log) as f:
            lines = f.read().splitlines()
        rows = {int(line.split(",")[0]): line for line in lines[1:] if line.strip()}
        if self.resume not in rows:
            raise RuntimeError(f"no CFP_LOG row for step {self.resume}")
        logged = float(rows[self.resume].split(",")[2])
        if abs(norm - logged) > 1e-4 * max(logged, 1e-12):
            raise RuntimeError(f"resume check failed: ||theta-theta0|| = {norm:.6e}, log says {logged:.6e}")
        if dist.is_initialized():
            dist.barrier()
        if self.rank == 0:  # drop rows of the abandoned steps after k
            with open(self.log, "w") as f:
                f.write("\n".join([lines[0]] + [rows[k] for k in sorted(rows) if k <= self.resume]) + "\n")

    def after(self):
        st = self.cfp.apply()
        if self.rank == 0 and self.log and "disp_after" in st:
            a, b = st["disp_before"], st["disp_after"]
            with open(self.log, "a") as f:
                f.write(f"{st['step']},{a:.6e},{b:.6e},{(b / a if a else 1.0):.6f}\n")


def before_step(module: torch.nn.Module) -> None:
    """Arm on the first call (parameters still equal theta0); in stepwise mode also snapshot theta_t."""
    global _STATE
    if _STATE is None and enabled():
        _STATE = _Hook(module)
    if _STATE is not None:
        _STATE.cfp.snapshot()


def after_step() -> None:
    if _STATE is not None:
        _STATE.after()
