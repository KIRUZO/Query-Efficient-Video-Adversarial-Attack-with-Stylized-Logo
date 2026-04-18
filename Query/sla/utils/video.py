from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def load_video_npy(path: str | Path, device: str = "cpu") -> torch.Tensor:
    array = np.load(path)
    if array.ndim != 4:
        raise ValueError("Expected a 4D video array")
    if array.shape[-1] in (1, 3):
        tensor = torch.from_numpy(array).permute(0, 3, 1, 2)
    else:
        tensor = torch.from_numpy(array)
    tensor = tensor.float()
    if tensor.max() > 1.0:
        tensor = tensor / 255.0
    return tensor.to(device)


def save_video_npy(path: str | Path, video: torch.Tensor) -> None:
    array = video.detach().cpu().permute(0, 2, 3, 1).numpy()
    np.save(path, array)


def make_style_video(style_image: torch.Tensor, frames: int, size: tuple[int, int]) -> torch.Tensor:
    resized = F.interpolate(style_image.unsqueeze(0), size=size, mode="bilinear", align_corners=False).squeeze(0)
    return resized.unsqueeze(0).repeat(frames, 1, 1, 1)


def overlay_patch(video: torch.Tensor, patch: torch.Tensor, top: int, left: int, alpha: torch.Tensor | None = None) -> torch.Tensor:
    result = video.clone()
    _, _, patch_h, patch_w = patch.shape
    region = result[:, :, top : top + patch_h, left : left + patch_w]
    if alpha is None:
        result[:, :, top : top + patch_h, left : left + patch_w] = patch
    else:
        a = alpha.unsqueeze(0)
        result[:, :, top : top + patch_h, left : left + patch_w] = region * (1.0 - a) + patch * a
    return result.clamp(0.0, 1.0)
