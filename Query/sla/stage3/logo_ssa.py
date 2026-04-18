from __future__ import annotations

import torch

from ..config import Stage3Settings
from ..models.base import BlackBoxVideoModel
from ..types import AttackGoal, PatchPlacement, Stage3Result


class LocalizedSquareAttack:
    def __init__(self, model: BlackBoxVideoModel, settings: Stage3Settings, device: str = "cpu") -> None:
        self.model = model
        self.settings = settings
        self.device = device

    def _square_size(self, iteration: int, patch_h: int, patch_w: int) -> tuple[int, int]:
        ratio = 1.0 - (iteration / max(1, self.settings.max_iters - 1))
        p = self.settings.p_final + (self.settings.p_init - self.settings.p_final) * ratio
        side_h = max(1, int(round((patch_h * p) ** 0.5)))
        side_w = max(1, int(round((patch_w * p) ** 0.5)))
        return min(side_h, patch_h), min(side_w, patch_w)

    def optimize(self, stage2_video: torch.Tensor, goal: AttackGoal, placement: PatchPlacement) -> Stage3Result:
        base = stage2_video.to(self.device)
        adv = base.clone()
        delta = torch.zeros_like(
            base[:, :, placement.top : placement.top + placement.height, placement.left : placement.left + placement.width]
        )
        initial_queries = self.model.query_count
        score_trace: list[float] = []
        best_score = self.model.objective(adv, goal.source_label, goal.target_label, goal.targeted)
        success = False

        for iteration in range(self.settings.max_iters):
            side_h, side_w = self._square_size(iteration, placement.height, placement.width)
            max_top = max(0, placement.height - side_h)
            max_left = max(0, placement.width - side_w)
            local_top = torch.randint(0, max_top + 1, (1,), device=self.device).item()
            local_left = torch.randint(0, max_left + 1, (1,), device=self.device).item()
            square = torch.zeros_like(delta)
            sign = 1.0 if torch.rand(1, device=self.device).item() > 0.5 else -1.0
            square[:, :, local_top : local_top + side_h, local_left : local_left + side_w] = sign * self.settings.step_size

            for candidate_delta in (delta + square, delta - square):
                clipped_delta = candidate_delta.clamp(-self.settings.epsilon, self.settings.epsilon)
                candidate = base.clone()
                region = candidate[:, :, placement.top : placement.top + placement.height, placement.left : placement.left + placement.width]
                region = (region + clipped_delta).clamp(0.0, 1.0)
                candidate[:, :, placement.top : placement.top + placement.height, placement.left : placement.left + placement.width] = region
                score = self.model.objective(candidate, goal.source_label, goal.target_label, goal.targeted)
                prediction = self.model.predict(candidate)
                if score > best_score:
                    best_score = score
                    delta = clipped_delta
                    adv = candidate
                if goal.targeted and prediction == goal.target_label:
                    success = True
                    adv = candidate
                    best_score = score
                    break
                if not goal.targeted and prediction != goal.source_label:
                    success = True
                    adv = candidate
                    best_score = score
                    break
            score_trace.append(best_score)
            if success:
                break

        return Stage3Result(
            adversarial_video=adv.detach().cpu(),
            queries=self.model.query_count - initial_queries,
            success=success,
            score_trace=score_trace,
        )
