from __future__ import annotations

from abc import ABC, abstractmethod

import torch
import torch.nn.functional as F


class Stylizer(ABC):
    @abstractmethod
    def stylize(self, logo: torch.Tensor, style: torch.Tensor, output_size: tuple[int, int]) -> torch.Tensor:
        raise NotImplementedError


class MomentMatchingStylizer(Stylizer):
    """
    Lightweight stylizer that transfers first- and second-order color statistics.
    """

    def stylize(self, logo: torch.Tensor, style: torch.Tensor, output_size: tuple[int, int]) -> torch.Tensor:
        style_resized = F.interpolate(style.unsqueeze(0), size=output_size, mode="bilinear", align_corners=False).squeeze(0)
        logo_resized = F.interpolate(logo.unsqueeze(0), size=output_size, mode="bilinear", align_corners=False).squeeze(0)
        logo_mean = logo_resized.mean(dim=(1, 2), keepdim=True)
        logo_std = logo_resized.std(dim=(1, 2), keepdim=True).clamp_min(1e-6)
        style_mean = style_resized.mean(dim=(1, 2), keepdim=True)
        style_std = style_resized.std(dim=(1, 2), keepdim=True).clamp_min(1e-6)
        normalized = (logo_resized - logo_mean) / logo_std
        return (normalized * style_std + style_mean).clamp(0.0, 1.0)
