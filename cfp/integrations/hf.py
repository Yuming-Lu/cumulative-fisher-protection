"""Hugging Face ``Trainer`` integration (also works for TRL trainers: SFTTrainer, DPOTrainer, GRPOTrainer, ...).

    from cfp.integrations.hf import CFPCallback
    trainer = SFTTrainer(..., callbacks=[CFPCallback("fisher.safetensors", lam=10.0)])

The callback builds ``DiagonalCFP`` at ``on_train_begin`` (the optimizer exists by then) and hooks it to the
optimizer, so the correction runs once per optimizer update, after the step and before the gradients are
cleared. Supported: single device, DDP, FSDP2. Not supported: DeepSpeed ZeRO (it keeps separate flat fp32 master
weights; the correction would be overwritten).
"""
from __future__ import annotations

from typing import Mapping

import torch
from transformers import TrainerCallback

from ..correction import DiagonalCFP
from ..fisher import load_fisher
from ..utils import load_state_dict, strip_wrapper_prefixes

__all__ = ["CFPCallback"]


class CFPCallback(TrainerCallback):
    """Args:
        fisher: path to a ``fisher.safetensors`` file or a {name: tensor} dict, estimated at theta0.
        lam: CFP strength.
        theta0: None (use the parameters at the start of training; not allowed when resuming), a path to the
            base model directory / safetensors file, or a {name: tensor} dict.
        mode, offload, theta0_dtype: see ``DiagonalCFP``.
        name_fn: maps the trainer model's parameter names to the names in the Fisher / theta0 files.
    """

    def __init__(self, fisher: str | Mapping, lam: float, *, theta0: str | Mapping | None = None,
                 mode: str = "cumulative", offload: bool = False, theta0_dtype: torch.dtype | None = None,
                 name_fn=strip_wrapper_prefixes):
        self.fisher_src, self.theta0_src = fisher, theta0
        self.kw = dict(lam=lam, mode=mode, offload=offload, theta0_dtype=theta0_dtype, name_fn=name_fn)
        self.cfp: DiagonalCFP | None = None
        self._handles = []

    def on_train_begin(self, args, state, control, model=None, optimizer=None, **kwargs):
        if getattr(args, "deepspeed", None):
            raise NotImplementedError("CFPCallback does not support DeepSpeed (separate master weights)")
        if model is None or optimizer is None:
            raise RuntimeError("CFPCallback needs the model and the optimizer at on_train_begin")
        for h in self._handles:
            h.remove()
        fisher = load_fisher(self.fisher_src) if isinstance(self.fisher_src, str) else self.fisher_src
        theta0 = load_state_dict(self.theta0_src) if isinstance(self.theta0_src, str) else self.theta0_src
        resumed = state.global_step > 0
        if resumed and theta0 is None:
            raise ValueError("resuming from a checkpoint: pass theta0= (the base model), not the checkpoint")
        named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        self.cfp = DiagonalCFP(named, fisher, theta0=theta0, check_theta0=not resumed, **self.kw)
        self._handles = self.cfp.attach(optimizer)

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is not None and self.cfp is not None and self.cfp.last_stats:
            st = self.cfp.last_stats
            if "disp_after" in st:
                logs["cfp/disp_before"] = st["disp_before"]
                logs["cfp/disp_after"] = st["disp_after"]

    def on_train_end(self, args, state, control, **kwargs):
        for h in self._handles:
            h.remove()
        self._handles = []
