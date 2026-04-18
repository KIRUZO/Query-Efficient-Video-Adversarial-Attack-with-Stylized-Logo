from __future__ import annotations

from dataclasses import dataclass
from typing import List

import torch

from ..config import Stage2Settings
from ..models.base import BlackBoxVideoModel
from ..stylization.engine import Stylizer
from ..types import AttackGoal, PatchPlacement, Stage2Result
from ..utils.logo import LogoBank
from ..utils.video import overlay_patch


@dataclass
class _ChoiceGrid:
    tops: List[int]
    lefts: List[int]


class RLLogoSearch:
    def __init__(
        self,
        model: BlackBoxVideoModel,
        stylizer: Stylizer,
        logo_bank: LogoBank,
        settings: Stage2Settings,
        device: str = "cpu",
    ) -> None:
        self.model = model
        self.stylizer = stylizer
        self.logo_bank = logo_bank
        self.settings = settings
        self.device = device

    def _build_grid(self, video: torch.Tensor) -> _ChoiceGrid:
        _, _, height, width = video.shape
        stride = self.settings.position_stride
        return _ChoiceGrid(
            tops=list(range(0, max(1, height - 8), stride)),
            lefts=list(range(0, max(1, width - 8), stride)),
        )

    def _distance_penalty(self, top: int, left: int, height: int, width: int, video_h: int, video_w: int) -> float:
        corners = [(0, 0), (0, video_w), (video_h, 0), (video_h, video_w)]
        distances = []
        for cy, cx in corners:
            dy = min(abs(top - cy), abs(top + height - cy))
            dx = min(abs(left - cx), abs(left + width - cx))
            distances.append((dx * dx + dy * dy) ** 0.5)
        return min(distances) / max(video_h, video_w)

    def search(self, source_video: torch.Tensor, styles: list[torch.Tensor], goal: AttackGoal) -> Stage2Result:
        grid = self._build_grid(source_video)
        _, _, video_h, video_w = source_video.shape
        num_logos = min(len(self.logo_bank), self.settings.logo_limit)
        logits = torch.nn.ParameterDict(
            {
                "top": torch.nn.Parameter(torch.zeros(len(grid.tops), device=self.device)),
                "left": torch.nn.Parameter(torch.zeros(len(grid.lefts), device=self.device)),
                "scale": torch.nn.Parameter(torch.zeros(len(self.settings.scale_candidates), device=self.device)),
                "logo": torch.nn.Parameter(torch.zeros(num_logos, device=self.device)),
                "style": torch.nn.Parameter(torch.zeros(len(styles), device=self.device)),
            }
        )
        optimizer = torch.optim.Adam(logits.parameters(), lr=self.settings.learning_rate)
        initial_queries = self.model.query_count
        best_reward = float("-inf")
        best_video = source_video
        best_placement: PatchPlacement | None = None
        reward_trace: list[float] = []

        for _ in range(self.settings.steps):
            batch_rewards = []
            batch_log_probs = []
            batch_candidates = []
            for _batch_idx in range(self.settings.batch_size):
                sampled = {}
                log_prob = torch.tensor(0.0, device=self.device)
                for name, parameter in logits.items():
                    dist = torch.distributions.Categorical(logits=parameter)
                    action = dist.sample()
                    sampled[name] = int(action.item())
                    log_prob = log_prob + dist.log_prob(action)

                logo_rgb, logo_alpha = self.logo_bank.get(sampled["logo"])
                scale = self.settings.scale_candidates[sampled["scale"]]
                patch_h = max(4, int(round(scale * logo_rgb.shape[1])))
                patch_w = max(4, int(round(scale * logo_rgb.shape[2])))
                top = min(grid.tops[sampled["top"]], max(0, video_h - patch_h))
                left = min(grid.lefts[sampled["left"]], max(0, video_w - patch_w))
                stylized_logo = self.stylizer.stylize(
                    logo_rgb.to(self.device),
                    styles[sampled["style"]].to(self.device),
                    (patch_h, patch_w),
                )
                patch = stylized_logo.unsqueeze(0).repeat(source_video.shape[0], 1, 1, 1)
                alpha = None
                if logo_alpha is not None:
                    alpha = torch.nn.functional.interpolate(
                        logo_alpha.unsqueeze(0).unsqueeze(0),
                        size=(patch_h, patch_w),
                        mode="bilinear",
                        align_corners=False,
                    ).squeeze(0).squeeze(0).to(self.device)
                candidate = overlay_patch(source_video, patch, top, left, alpha=alpha)
                objective = self.model.objective(candidate, goal.source_label, goal.target_label, goal.targeted)
                area_penalty = (patch_h * patch_w) / float(video_h * video_w)
                distance_penalty = self._distance_penalty(top, left, patch_h, patch_w, video_h, video_w)
                reward = objective - self.settings.sigma_area * area_penalty - self.settings.tau_distance * distance_penalty
                batch_rewards.append(torch.tensor(reward, device=self.device))
                batch_log_probs.append(log_prob)
                batch_candidates.append((candidate, sampled, reward, patch_h, patch_w, top, left))

                prediction = self.model.predict(candidate)
                success = prediction == goal.target_label if goal.targeted else prediction != goal.source_label
                if success and reward > best_reward:
                    best_reward = reward
                    best_video = candidate.detach().cpu()
                    best_placement = PatchPlacement(
                        top=top,
                        left=left,
                        height=patch_h,
                        width=patch_w,
                        scale=scale,
                        logo_index=sampled["logo"],
                        style_index=sampled["style"],
                        reward=reward,
                    )

            rewards = torch.stack(batch_rewards)
            reward_trace.append(float(rewards.mean().item()))
            rewards = (rewards - rewards.mean()) / rewards.std().clamp_min(1e-6)
            loss = torch.stack([-lp * r for lp, r in zip(batch_log_probs, rewards)]).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if best_placement is None:
                candidate, sampled, reward, patch_h, patch_w, top, left = max(batch_candidates, key=lambda item: item[2])
                best_reward = reward
                best_video = candidate.detach().cpu()
                best_placement = PatchPlacement(
                    top=top,
                    left=left,
                    height=patch_h,
                    width=patch_w,
                    scale=self.settings.scale_candidates[sampled["scale"]],
                    logo_index=sampled["logo"],
                    style_index=sampled["style"],
                    reward=reward,
                )

        if best_placement is None:
            raise RuntimeError("stage 2 failed to produce any candidate placement")
        return Stage2Result(
            adversarial_video=best_video,
            placement=best_placement,
            queries=self.model.query_count - initial_queries,
            reward_trace=reward_trace,
        )
