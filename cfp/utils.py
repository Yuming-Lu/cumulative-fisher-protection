"""Small I/O helpers."""
from __future__ import annotations

import os

import torch

__all__ = ["load_state_dict", "LazyTensors", "strip_wrapper_prefixes"]


class LazyTensors:
    """Read-only {name: tensor} view of a safetensors file or model directory that loads one tensor at a time.
    Lets every rank of a sharded run slice theta0 / f without holding the full model in host memory."""

    def __init__(self, path: str):
        from safetensors import safe_open

        files = [path] if os.path.isfile(path) else sorted(
            os.path.join(path, f) for f in os.listdir(path) if f.endswith(".safetensors"))
        if not files:
            raise FileNotFoundError(f"no .safetensors files in {path}")
        self._where = {}
        for f in files:
            with safe_open(f, "pt") as h:
                for k in h.keys():
                    self._where[k] = f

    def __getitem__(self, key: str) -> torch.Tensor:
        from safetensors import safe_open

        with safe_open(self._where[key], "pt") as h:
            return h.get_tensor(key)

    def __contains__(self, key) -> bool:
        return key in self._where

    def __iter__(self):
        return iter(self._where)

    def __len__(self) -> int:
        return len(self._where)

    def keys(self):
        return self._where.keys()

_WRAPPER_PREFIXES = ("_fsdp_wrapped_module.", "_checkpoint_wrapped_module.", "_orig_mod.", "module.")


def load_state_dict(path: str) -> dict[str, torch.Tensor]:
    """Load a safetensors file or every ``*.safetensors`` shard of a Hugging Face model directory (CPU)."""
    from safetensors.torch import load_file

    if os.path.isfile(path):
        return load_file(path)
    files = sorted(f for f in os.listdir(path) if f.endswith(".safetensors"))
    if not files:
        raise FileNotFoundError(f"no .safetensors files in {path}")
    out = {}
    for f in files:
        out.update(load_file(os.path.join(path, f)))
    return out


def strip_wrapper_prefixes(name: str) -> str:
    """Parameter name without FSDP / activation-checkpoint / torch.compile / DDP wrapper prefixes."""
    for p in _WRAPPER_PREFIXES:
        name = name.replace(p, "")
    return name
