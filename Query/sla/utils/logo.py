from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
from PIL import Image


class LogoBank:
    def __init__(self, logo_dir: str | Path, limit: int | None = None) -> None:
        root = Path(logo_dir)
        paths = sorted(root.glob("*.png"))
        if limit is not None:
            paths = paths[:limit]
        if not paths:
            raise FileNotFoundError(f"no logo files found under {root}")
        self._logos: List[Tuple[torch.Tensor, torch.Tensor | None]] = [self._load_logo(path) for path in paths]

    def _load_logo(self, path: Path) -> Tuple[torch.Tensor, torch.Tensor | None]:
        image = Image.open(path).convert("RGBA")
        array = np.asarray(image).astype("float32") / 255.0
        rgb = torch.from_numpy(array[..., :3]).permute(2, 0, 1)
        alpha = torch.from_numpy(array[..., 3])
        if float(alpha.max().item()) == 0.0:
            return rgb, None
        return rgb, alpha

    def __len__(self) -> int:
        return len(self._logos)

    def get(self, index: int) -> Tuple[torch.Tensor, torch.Tensor | None]:
        return self._logos[index]
