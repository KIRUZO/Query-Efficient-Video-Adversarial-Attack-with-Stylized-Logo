from __future__ import annotations

from pathlib import Path

import torch

from .config import ExperimentConfig
from .models.base import BlackBoxVideoModel
from .stage1.style_reference import StyleReferenceSelector
from .stage2.logo_policy import RLLogoSearch
from .stage3.logo_ssa import LocalizedSquareAttack
from .stylization.engine import MomentMatchingStylizer
from .types import AttackGoal, AttackOutput
from .utils.logo import LogoBank
from .utils.random import seed_everything


class SLAAttack:
    def __init__(self, model: BlackBoxVideoModel, config: ExperimentConfig, repo_root: str | Path) -> None:
        self.model = model
        self.config = config
        self.repo_root = Path(repo_root)
        logo_dir = self.repo_root / self.config.assets.logo_dir
        self.logo_bank = LogoBank(logo_dir, limit=self.config.stage2.logo_limit)
        self.stylizer = MomentMatchingStylizer()

    def run(self, video: torch.Tensor, source_label: int, target_label: int | None = None) -> AttackOutput:
        seed_everything(self.config.experiment.seed)
        device = self.config.experiment.device
        work_video = video.to(device)
        goal = AttackGoal(
            targeted=self.config.attack.targeted,
            source_label=source_label,
            target_label=target_label if self.config.attack.targeted else None,
        )

        stage1 = StyleReferenceSelector(self.model, self.config.stage1, device=device)
        stage1_result = stage1.select(work_video, goal)

        stage2 = RLLogoSearch(self.model, self.stylizer, self.logo_bank, self.config.stage2, device=device)
        stage2_result = stage2.search(work_video, stage1_result.styles, goal)

        stage3_result = None
        final_video = stage2_result.adversarial_video
        if self.config.stage3.enabled:
            stage3 = LocalizedSquareAttack(self.model, self.config.stage3, device=device)
            stage3_result = stage3.optimize(stage2_result.adversarial_video.to(device), goal, stage2_result.placement)
            final_video = stage3_result.adversarial_video

        final_prediction = self.model.predict(final_video.to(device))
        return AttackOutput(
            stage1=stage1_result,
            stage2=stage2_result,
            stage3=stage3_result,
            final_video=final_video,
            final_prediction=final_prediction,
            total_queries=self.model.query_count,
        )
