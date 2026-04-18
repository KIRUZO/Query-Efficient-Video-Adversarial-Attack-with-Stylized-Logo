from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import torch


@dataclass
class AttackGoal:
    targeted: bool = False
    source_label: Optional[int] = None
    target_label: Optional[int] = None


@dataclass
class PatchPlacement:
    top: int
    left: int
    height: int
    width: int
    scale: float
    logo_index: int
    style_index: int
    reward: float


@dataclass
class Stage1Result:
    styles: List[torch.Tensor]
    queries: int
    best_scores: List[float] = field(default_factory=list)


@dataclass
class Stage2Result:
    adversarial_video: torch.Tensor
    placement: PatchPlacement
    queries: int
    reward_trace: List[float] = field(default_factory=list)


@dataclass
class Stage3Result:
    adversarial_video: torch.Tensor
    queries: int
    success: bool
    score_trace: List[float] = field(default_factory=list)


@dataclass
class AttackOutput:
    stage1: Stage1Result
    stage2: Stage2Result
    stage3: Optional[Stage3Result]
    final_video: torch.Tensor
    final_prediction: int
    total_queries: int
