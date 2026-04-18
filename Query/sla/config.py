from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


@dataclass
class ExperimentSettings:
    seed: int = 7
    device: str = "cuda"
    output_dir: str = "outputs"


@dataclass
class AttackSettings:
    targeted: bool = False
    target_label: Optional[int] = None
    query_budget: int = 30000


@dataclass
class Stage1Settings:
    num_style_refs: int = 5
    canvas_size: List[int] = field(default_factory=lambda: [16, 16])
    step_size: float = 0.1
    iterations: int = 1500
    square_init: float = 0.8
    square_final: float = 0.15


@dataclass
class Stage2Settings:
    steps: int = 60
    batch_size: int = 48
    learning_rate: float = 0.05
    sigma_area: float = 0.004
    tau_distance: float = 0.2
    position_stride: int = 4
    scale_candidates: List[float] = field(
        default_factory=lambda: [0.75, 0.8125, 0.875, 0.9375, 1.0]
    )
    logo_limit: int = 80


@dataclass
class Stage3Settings:
    enabled: bool = True
    max_iters: int = 6000
    step_size: float = 0.2
    epsilon: float = 0.2
    p_init: float = 0.8
    p_final: float = 0.1


@dataclass
class AssetSettings:
    logo_dir: str = "assets/logos"


@dataclass
class StylizerSettings:
    name: str = "moment_matching"


@dataclass
class ExperimentConfig:
    experiment: ExperimentSettings = field(default_factory=ExperimentSettings)
    attack: AttackSettings = field(default_factory=AttackSettings)
    stage1: Stage1Settings = field(default_factory=Stage1Settings)
    stage2: Stage2Settings = field(default_factory=Stage2Settings)
    stage3: Stage3Settings = field(default_factory=Stage3Settings)
    assets: AssetSettings = field(default_factory=AssetSettings)
    stylizer: StylizerSettings = field(default_factory=StylizerSettings)


def _merge_dataclass(instance: Any, values: Dict[str, Any]) -> Any:
    for key, value in values.items():
        if hasattr(instance, key):
            setattr(instance, key, value)
    return instance


def load_config(path: str | Path) -> ExperimentConfig:
    cfg_path = Path(path)
    data = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    config = ExperimentConfig()
    for field_name in ("experiment", "attack", "stage1", "stage2", "stage3", "assets", "stylizer"):
        if field_name in data:
            _merge_dataclass(getattr(config, field_name), data[field_name])
    return config
