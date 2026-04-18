from __future__ import annotations

import torch

from .base import BlackBoxVideoModel, ModelQuery


class MockBlackBoxVideoModel(BlackBoxVideoModel):
    """
    Deterministic score-only model for smoke-testing the pipeline.
    """

    def __init__(self, num_classes: int = 101) -> None:
        super().__init__()
        self.num_classes = num_classes

    def query(self, video: torch.Tensor) -> ModelQuery:
        self.query_count += 1
        channel_stats = video.float().mean(dim=(0, 2, 3))
        seed = torch.linspace(0.1, 1.0, steps=self.num_classes)
        logits = torch.sin(seed * channel_stats.mean()) + torch.cos(seed * video.float().std())
        probs = torch.softmax(logits, dim=0)
        prediction = int(torch.argmax(probs).item())
        return ModelQuery(probabilities=probs, prediction=prediction)
