from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Callable, Optional

import torch


@dataclass
class ModelQuery:
    probabilities: torch.Tensor
    prediction: int


class BlackBoxVideoModel(ABC):
    def __init__(self) -> None:
        self.query_count = 0

    def reset_queries(self) -> None:
        self.query_count = 0

    @abstractmethod
    def query(self, video: torch.Tensor) -> ModelQuery:
        raise NotImplementedError

    def predict(self, video: torch.Tensor) -> int:
        return self.query(video).prediction

    def confidence(self, video: torch.Tensor, label: int) -> float:
        result = self.query(video)
        return float(result.probabilities[label].item())

    def objective(
        self,
        video: torch.Tensor,
        source_label: int,
        target_label: Optional[int],
        targeted: bool,
    ) -> float:
        result = self.query(video)
        if targeted:
            if target_label is None:
                raise ValueError("target_label is required for targeted attacks")
            return float(result.probabilities[target_label].item())
        return float(1.0 - result.probabilities[source_label].item())


class TorchVideoClassifier(BlackBoxVideoModel):
    def __init__(
        self,
        model: torch.nn.Module,
        preprocess: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
        device: str = "cuda",
    ) -> None:
        super().__init__()
        self.model = model.eval()
        self.preprocess = preprocess
        self.device = device

    def query(self, video: torch.Tensor) -> ModelQuery:
        self.query_count += 1
        tensor = video.unsqueeze(0) if video.ndim == 4 else video
        tensor = tensor.to(self.device)
        if self.preprocess is not None:
            tensor = self.preprocess(tensor)
        with torch.no_grad():
            logits = self.model(tensor)
            if logits.ndim == 3:
                logits = logits.mean(dim=-1)
            probs = torch.softmax(logits, dim=1).squeeze(0).detach().cpu()
        prediction = int(torch.argmax(probs).item())
        return ModelQuery(probabilities=probs, prediction=prediction)
