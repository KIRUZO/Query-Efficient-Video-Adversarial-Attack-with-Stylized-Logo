from __future__ import annotations

import numpy as np
import torch


def c3d_preprocess(video: torch.Tensor) -> torch.Tensor:
    if video.ndim != 5:
        raise ValueError("expected shape [B, T, C, H, W]")
    images = video.clone()
    inputs = torch.zeros((images.shape[0], 3, images.shape[1], 112, 112), device=images.device)
    for batch_idx in range(images.shape[0]):
        sample = images[batch_idx].detach().cpu().numpy()
        transformed = torch.zeros(images.shape[1], 3, 112, 112)
        for frame_idx in range(images.shape[1]):
            frame = np.transpose(sample[frame_idx], (1, 2, 0)) * 255.0
            frame = np.clip(frame, 0.0, 255.0)
            frame = frame - np.array([[[90.0, 98.0, 102.0]]])
            transformed[frame_idx] = torch.from_numpy(np.transpose(frame, (2, 0, 1)))
        inputs[batch_idx] = transformed.permute(1, 0, 2, 3)
    return inputs


def i3d_preprocess(video: torch.Tensor) -> torch.Tensor:
    if video.ndim != 5:
        raise ValueError("expected shape [B, T, C, H, W]")
    tensor = video
    if tensor.shape[1] != 3 and tensor.shape[2] == 3:
        tensor = tensor.permute(0, 2, 1, 3, 4)
    return tensor.clamp(0.0, 1.0)
