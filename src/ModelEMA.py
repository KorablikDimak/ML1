from __future__ import annotations

import torch
from torch import nn


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float | int = 0.99) -> None:
        self.decay: float | int = decay
        self.shadow: dict[str, torch.Tensor] = {
            name: value.detach().clone()
            for name, value in model.state_dict().items()
        }

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        for name, value in model.state_dict().items():
            if torch.is_floating_point(value):
                self.shadow[name].mul_(self.decay).add_(value.detach(), alpha=1.0 - self.decay)
            else:
                self.shadow[name].copy_(value)

    @torch.no_grad()
    def apply(self, model: nn.Module) -> dict[str, torch.Tensor]:
        original: dict[str, torch.Tensor] = {
            name: value.detach().clone()
            for name, value in model.state_dict().items()
        }

        model.load_state_dict(self.shadow)
        return original

    @torch.no_grad()
    def restore(self, model: nn.Module, original: dict[str, torch.Tensor]) -> None:
        model.load_state_dict(original)
