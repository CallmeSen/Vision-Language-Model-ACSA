from contextlib import contextmanager
from typing import Dict

import torch
import torch.nn as nn


class ModelEMA:
    """Exponential Moving Average over trainable model parameters with warmup decay.

    Zero extra backward compute/VRAM during training; swap shadow weights in cleanly
    during evaluation and persist inside checkpoints for exact resume.
    """

    def __init__(self, model: nn.Module, decay: float = 0.995):
        self.decay = float(decay)
        self.num_updates = 0
        self.shadow: Dict[str, torch.Tensor] = {}
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.detach().clone().float().cpu()

    def _effective_decay(self) -> float:
        # Warmup decay so early steps aren't anchored to random init.
        return min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.num_updates += 1
        d = self._effective_decay()
        one_minus_d = 1.0 - d
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            p_fp32 = param.detach().float().cpu()
            if name not in self.shadow:
                self.shadow[name] = p_fp32.clone()
            else:
                self.shadow[name].mul_(d).add_(p_fp32, alpha=one_minus_d)

    @contextmanager
    def apply_shadow(self, model: nn.Module):
        """Temporarily swap EMA weights onto `model` for evaluation/saving, then restore."""
        backups: Dict[str, torch.Tensor] = {}
        with torch.no_grad():
            for name, param in model.named_parameters():
                if name in self.shadow:
                    backups[name] = param.detach().clone()
                    param.copy_(self.shadow[name].to(device=param.device, dtype=param.dtype))
        try:
            yield
        finally:
            with torch.no_grad():
                for name, param in model.named_parameters():
                    if name in backups:
                        param.copy_(backups[name])

    def state_dict(self) -> dict:
        return {
            "decay": self.decay,
            "num_updates": self.num_updates,
            "shadow": self.shadow,
        }

    def load_state_dict(self, state: dict) -> None:
        if not state:
            return
        self.decay = float(state.get("decay", self.decay))
        self.num_updates = int(state.get("num_updates", 0))
        loaded_shadow = state.get("shadow", {})
        for name, tensor in loaded_shadow.items():
            if name in self.shadow:
                self.shadow[name] = tensor.detach().clone().float().cpu()
