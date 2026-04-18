from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
from typing import Callable

from sla import SLAAttack, load_config
from sla.models.base import BlackBoxVideoModel
from sla.models.mock import MockBlackBoxVideoModel
from sla.utils.video import load_video_npy, save_video_npy


def _load_external_builder(spec: str) -> Callable[..., BlackBoxVideoModel]:
    path_part, fn_name = spec.split("::", maxsplit=1)
    module_path = Path(path_part)
    spec_obj = importlib.util.spec_from_file_location("sla_user_adapter", module_path)
    if spec_obj is None or spec_obj.loader is None:
        raise RuntimeError(f"unable to import adapter from {module_path}")
    module = importlib.util.module_from_spec(spec_obj)
    spec_obj.loader.exec_module(module)
    return getattr(module, fn_name)


def build_model(adapter: str, device: str) -> BlackBoxVideoModel:
    if adapter == "mock":
        return MockBlackBoxVideoModel()
    builder = _load_external_builder(adapter)
    return builder(device=device)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the refactored SLA attack pipeline")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--video", required=True, help="Path to the input .npy video")
    parser.add_argument("--label", required=True, type=int, help="Source label")
    parser.add_argument("--target-label", type=int, default=None)
    parser.add_argument("--adapter", default="mock", help='Either "mock" or "path/to/file.py::build_model"')
    parser.add_argument("--output-dir", default="outputs/demo")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    config = load_config(repo_root / args.config)
    if config.attack.targeted and args.target_label is None:
        raise ValueError("--target-label is required when config.attack.targeted=true")

    model = build_model(args.adapter, config.experiment.device)
    attack = SLAAttack(model=model, config=config, repo_root=repo_root)
    video = load_video_npy(args.video, device=config.experiment.device)
    result = attack.run(video, source_label=args.label, target_label=args.target_label)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_video_npy(output_dir / "adv_video.npy", result.final_video)
    summary = {
        "final_prediction": result.final_prediction,
        "total_queries": result.total_queries,
        "stage1_queries": result.stage1.queries,
        "stage2_queries": result.stage2.queries,
        "stage3_queries": 0 if result.stage3 is None else result.stage3.queries,
        "stage2_reward": result.stage2.placement.reward,
        "placement": {
            "top": result.stage2.placement.top,
            "left": result.stage2.placement.left,
            "height": result.stage2.placement.height,
            "width": result.stage2.placement.width,
            "scale": result.stage2.placement.scale,
            "logo_index": result.stage2.placement.logo_index,
            "style_index": result.stage2.placement.style_index,
        },
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
