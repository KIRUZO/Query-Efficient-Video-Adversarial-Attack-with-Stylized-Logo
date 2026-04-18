from __future__ import annotations

import torch

from ..config import Stage1Settings
from ..models.base import BlackBoxVideoModel
from ..types import AttackGoal, Stage1Result
from ..utils.video import make_style_video


class StyleReferenceSelector:
    def __init__(self, model: BlackBoxVideoModel, settings: Stage1Settings, device: str = "cpu") -> None:
        self.model = model
        self.settings = settings
        self.device = device

    def _square_size(self, iteration: int) -> int:
        start = self.settings.square_init
        end = self.settings.square_final
        ratio = 1.0 - (iteration / max(1, self.settings.iterations - 1))
        edge = end + (start - end) * ratio
        return max(1, int(round(edge * self.settings.canvas_size[0])))

    def _objective(self, canvas: torch.Tensor, goal: AttackGoal, frames: int, size: tuple[int, int]) -> float:
        video = make_style_video(canvas, frames, size)
        return self.model.objective(video, goal.source_label, goal.target_label, goal.targeted)

    def select(self, source_video: torch.Tensor, goal: AttackGoal) -> Stage1Result:
        frames, _, height, width = source_video.shape
        size = (height, width)
        selected: list[torch.Tensor] = []
        best_scores: list[float] = []
        initial_queries = self.model.query_count
        while len(selected) < self.settings.num_style_refs:
            canvas = torch.rand(3, *self.settings.canvas_size, device=self.device)
            best_score = self._objective(canvas, goal, frames, size)
            for iteration in range(self.settings.iterations):
                edge = self._square_size(iteration)
                max_top = self.settings.canvas_size[0] - edge
                max_left = self.settings.canvas_size[1] - edge
                top = torch.randint(0, max_top + 1, (1,), device=self.device).item()
                left = torch.randint(0, max_left + 1, (1,), device=self.device).item()
                mask = torch.zeros_like(canvas)
                mask[:, top : top + edge, left : left + edge] = self.settings.step_size
                pos = (canvas + mask).clamp(0.0, 1.0)
                neg = (canvas - mask).clamp(0.0, 1.0)
                pos_score = self._objective(pos, goal, frames, size)
                neg_score = self._objective(neg, goal, frames, size)
                if pos_score > best_score or neg_score > best_score:
                    if pos_score >= neg_score:
                        canvas = pos
                        best_score = pos_score
                    else:
                        canvas = neg
                        best_score = neg_score
                prediction = self.model.predict(make_style_video(canvas, frames, size))
                if goal.targeted and prediction == goal.target_label:
                    break
                if not goal.targeted and prediction != goal.source_label:
                    break
            selected.append(canvas.detach().cpu())
            best_scores.append(best_score)
        return Stage1Result(styles=selected, queries=self.model.query_count - initial_queries, best_scores=best_scores)
