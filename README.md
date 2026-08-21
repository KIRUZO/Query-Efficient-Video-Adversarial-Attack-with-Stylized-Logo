# Query-Efficient Video Adversarial Attack with Stylized Logo on Service Computing

![SLA overview](assets/figures/SLA_Overview.png)
*Figure 1. Architecture of SLA, including Style Reference Selection, RL-based Logo Style Transfer, and Perturbation Optimization.*

## Overview

SLA is a black-box video adversarial attack with three stages:

1. **Style Reference Selection**: generate target-aware style references with square-based random search.
2. **RL-based Logo Style Transfer**: search the logo identity, style reference, scale, and position under a naturalness-aware reward.
3. **Perturbation Optimization**: refine the selected logo region with localized square search to improve fooling rate under a limited query budget.

This repository is organized around those three stages:

- `sla/stage1`: style reference search
- `sla/stage2`: RL logo placement and style search
- `sla/stage3`: localized square-search refinement
- `sla/models`: black-box model interfaces and wrappers
- `sla/stylization`: stylization backends
- `sla/utils`: video, logo, and reproducibility utilities
- `scripts/run_attack.py`: command-line entry point

## Repository Layout

```text
Query/
|- assets/
|  |- figures/
|  |- logos/
|- configs/
|  |- default.yaml
|- docs/
|  |- references.bib
|  |- results.md
|- scripts/
|  |- run_attack.py
|- sla/
|  |- attack.py
|  |- config.py
|  |- types.py
|  |- models/
|  |- stage1/
|  |- stage2/
|  |- stage3/
|  |- stylization/
|  |- utils/
|- CITATION.cff
|- README.md
|- requirements.txt
```

## Quick Start

Install dependencies:

```bash
pip install -r requirements.txt
```

Run a smoke test with the bundled mock black-box model:

```bash
python scripts/run_attack.py --config configs/default.yaml --video path/to/video.npy --label 9 --output-dir outputs/demo --adapter mock
```

To connect a real classifier, pass a Python adapter in the form `path/to/file.py::build_model`. The builder should return a `BlackBoxVideoModel`.

## Main Results

The following tables transcribe the main quantitative results reported in the SLA manuscript. Full notes are in [docs/results.md](docs/results.md).

### UCF-101

| Model | Attack | Targeted FR (2-stage FR) | Targeted AQ (2-stage AQ) | AOA | TI | Untargeted FR (2-stage FR) | Untargeted AQ (2-stage AQ) | AOA | TI |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C3D | Sparse-RS | 57% | 14,013.2 | 4.98% | 4.98 | 98% | 213.8 | 4.98% | 6.11 |
| C3D | Adv-watermark | 2% | 1,259.2 | 6.06% | 4.66 | 69% | 670.6 | 5.37% | 3.73 |
| C3D | PatchAttack | 5% | 33,020.7 | 5.11% | 75.62 | 80% | 7,844.8 | 6.94% | 102.06 |
| C3D | BSC | 8% | 27,608.4 | 7.15% | 3.80 | 94% | 2,228.1 | 7.26% | 3.89 |
| C3D | SLA | 65% (11%) | 9,288.2 (3,446.7) | 4.88% | 4.38 | 96% (80%) | 3,313.6 (782.7) | 5.24% | 3.66 |
| I3D | Sparse-RS | 53% | 13,961.3 | 4.98% | 5.10 | 88% | 933.8 | 4.98% | 6.88 |
| I3D | Adv-watermark | 4% | 1,417.5 | 4.56% | 4.59 | 56% | 932.7 | 4.67% | 3.46 |
| I3D | PatchAttack | 7% | 32,604.8 | 4.67% | 51.49 | 89% | 4,082.1 | 5.97% | 11.93 |
| I3D | BSC | 9% | 27,672.2 | 7.02% | 3.68 | 81% | 2,087.5 | 6.18% | 3.87 |
| I3D | SLA | 55% (8%) | 10,443.7 (2,732.1) | 5.34% | 4.28 | 97% (88%) | 3,089.6 (794.1) | 5.39% | 3.97 |

### HMDB-51

| Model | Attack | Targeted FR (2-stage FR) | Targeted AQ (2-stage AQ) | AOA | TI | Untargeted FR (2-stage FR) | Untargeted AQ (2-stage AQ) | AOA | TI |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C3D | Sparse-RS | 71% | 11,044.9 | 4.98% | 4.78 | 97% | 764.1 | 4.98% | 5.31 |
| C3D | Adv-watermark | 3% | 1,038.1 | 4.24% | 5.14 | 73% | 610.2 | 4.35% | 2.69 |
| C3D | PatchAttack | 4% | 28,829.1 | 5.17% | 42.03 | 88% | 1,934.3 | 6.01% | 66.33 |
| C3D | BSC | 25% | 22,684.7 | 6.12% | 4.95 | 97% | 1,739.4 | 7.85% | 3.50 |
| C3D | SLA | 76% (14%) | 7,124.1 (2,854.6) | 5.01% | 3.67 | 98% (88%) | 1,624.3 (693.7) | 5.59% | 3.14 |
| I3D | Sparse-RS | 74% | 8,217.0 | 4.98% | 5.44 | 92% | 2,010.5 | 4.98% | 5.56 |
| I3D | Adv-watermark | 4% | 1,539.3 | 5.44% | 4.01 | 78% | 515.2 | 5.16% | 3.65 |
| I3D | PatchAttack | 12% | 26,431.6 | 4.72% | 303.34 | 89% | 3,436.4 | 5.42% | 15.79 |
| I3D | BSC | 13% | 26,311.3 | 6.19% | 4.85 | 90% | 3,137.5 | 6.89% | 4.57 |
| I3D | SLA | 66% (13%) | 11,509.6 (3,368.1) | 6.08% | 3.46 | 100% (96%) | 624.9 (614.9) | 5.17% | 3.40 |

### Kinetics-400

| Model | Attack | Targeted FR (2-stage FR) | Targeted AQ (2-stage AQ) | AOA | TI | Untargeted FR (2-stage FR) | Untargeted AQ (2-stage AQ) | AOA | TI |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C3D | Sparse-RS | 59% | 14,971.2 | 4.98% | 7.75 | 64% | 197.5 | 4.98% | 11.56 |
| C3D | Adv-watermark | 2% | 2,062.1 | 6.41% | 5.94 | 75% | 604.4 | 4.90% | 5.02 |
| C3D | PatchAttack | 3% | 25,121.1 | 4.64% | 25.57 | 86% | 4,334.4 | 6.78% | 19.71 |
| C3D | BSC | 3% | 29,124.8 | 6.58% | 5.08 | 84% | 2,217.6 | 6.70% | 5.61 |
| C3D | SLA | 39% (5%) | 17,641.3 (5,601.4) | 4.42% | 5.01 | 97% (87%) | 1,552.4 (900.8) | 6.18% | 4.33 |
| I3D | Sparse-RS | 31% | 22,723.9 | 4.98% | 6.93 | 79% | 4,531.0 | 4.98% | 9.63 |
| I3D | Adv-watermark | 3% | 1,866.9 | 4.79% | 5.29 | 66% | 780.5 | 4.45% | 5.54 |
| I3D | PatchAttack | 5% | 21,585.4 | 4.77% | 12.47 | 81% | 5,839.9 | 7.31% | 141.81 |
| I3D | BSC | 6% | 29,409.4 | 7.12% | 5.58 | 76% | 2,874.0 | 7.70% | 5.65 |
| I3D | SLA | 33% (7%) | 10,921.8 (5,283.5) | 3.77% | 5.21 | 95% (83%) | 3,679.9 (1,224.3) | 5.82% | 5.49 |

### Kinetics-700

| Model | Attack | Targeted FR (2-stage FR) | Targeted AQ (2-stage AQ) | AOA | TI | Untargeted FR (2-stage FR) | Untargeted AQ (2-stage AQ) | AOA | TI |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C3D | Sparse-RS | 54% | 13,421.7 | 4.98% | 6.11 | 69% | 192.3 | 4.98% | 9.87 |
| C3D | Adv-watermark | 3% | 1,563.9 | 5.78% | 4.89 | 79% | 548.5 | 4.12% | 4.33 |
| C3D | PatchAttack | 5% | 23,469.8 | 4.08% | 21.05 | 89% | 4,131.4 | 5.99% | 16.92 |
| C3D | BSC | 2% | 28,303.9 | 5.87% | 4.52 | 87% | 2,082.1 | 6.18% | 4.97 |
| C3D | SLA | 54% (6%) | 18,053.8 (5,735.5) | 3.89% | 4.63 | 98% (89%) | 1,615.9 (931.8) | 5.87% | 4.05 |
| I3D | Sparse-RS | 34% | 23,556.7 | 4.98% | 6.55 | 81% | 5,117.1 | 4.98% | 9.11 |
| I3D | Adv-watermark | 4% | 1,930.8 | 4.55% | 5.01 | 68% | 804.3 | 4.21% | 5.28 |
| I3D | PatchAttack | 6% | 22,491.8 | 4.53% | 11.73 | 83% | 6,147.6 | 7.05% | 134.55 |
| I3D | BSC | 5% | 31,927.3 | 6.88% | 5.30 | 78% | 3,031.5 | 7.44% | 5.41 |
| I3D | SLA | 35% (10%) | 11,390.7 (5,499.0) | 3.61% | 4.95 | 96% (85%) | 3,862.5 (1,271.3) | 5.67% | 5.31 |

### Defense Robustness

| Model | Attack | UCF-101 LGS | UCF-101 PC | HMDB-51 LGS | HMDB-51 PC | Kinetics-400 LGS | Kinetics-400 PC |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| C3D | Sparse-RS | 33.0% | 48.5% | 28.0% | 34.0% | 31.0% | 39.5% |
| C3D | Adv-watermark | 34.0% | 41.0% | 32.0% | 37.0% | 41.0% | 36.5% |
| C3D | PatchAttack | 27.0% | 39.0% | 49.5% | 41.5% | 56.0% | 44.0% |
| C3D | BSC | 30.0% | 42.5% | 52.0% | 41.5% | 44.5% | 42.0% |
| C3D | SLA | 52.5% | 55.5% | 56.0% | 45.0% | 52.5% | 46.5% |
| I3D | Sparse-RS | 32.0% | 36.5% | 26.0% | 39.5% | 22.0% | 50.5% |
| I3D | Adv-watermark | 36.0% | 34.0% | 37.0% | 58.0% | 32.0% | 39.0% |
| I3D | PatchAttack | 36.5% | 35.0% | 47.5% | 48.5% | 43.0% | 40.0% |
| I3D | BSC | 40.5% | 47.5% | 49.0% | 55.5% | 44.0% | 42.5% |
| I3D | SLA | 42.5% | 42.0% | 52.5% | 59.5% | 45.0% | 41.0% |

## Ablation Study

The manuscript reports six ablations on UCF-101.

| Variant | Targeted FR (2-stage FR) | AQ1 | AQ2 | AQ3 | Targeted AQ (2-stage AQ) | Untargeted FR (2-stage FR) | AQ1 | AQ2 | AQ3 | Untargeted AQ (2-stage AQ) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Random style image | 31% (6%) | 0 | 2,185.4 | 13,786.8 | 15,972.2 (2,185.4) | 92% (74%) | 0 | 682.3 | 2,055.7 | 2,738.0 (682.3) |
| Solid color initialization | 36% (6%) | 2,109.9 | 2,056.6 | 9,802.1 | 13,968.6 (4,166.5) | 87% (72%) | 1.1 | 1,062.6 | 4,587.9 | 5,651.6 (1,063.7) |
| Vertical strips initialization | 49% (9%) | 2,317.0 | 2,074.6 | 9,019.2 | 13,410.8 (4,391.6) | 94% (86%) | 1.1 | 784.1 | 2,218.2 | 3,003.4 (785.2) |
| `mu_a = 0` | 58% (9%) | 2,079.4 | 1,839.0 | 8,017.5 | 11,935.9 (3,918.4) | 90% (82%) | 1.0 | 916.3 | 3,305.4 | 4,222.7 (917.3) |
| `mu_d = 0` | 62% (11%) | 2,061.6 | 1,715.7 | 7,030.7 | 10,808.0 (3,777.3) | 90% (80%) | 1.0 | 800.1 | 3,315.1 | 4,116.2 (801.1) |
| Random step direction | 57% (7%) | 1,821.7 | 2,022.3 | 9,025.9 | 12,869.9 (3,844.0) | 91% (82%) | 1.2 | 1,020.9 | 3,299.8 | 4,321.9 (1,022.1) |

The appendix sets the final hyperparameters to `N_s = 5`, `N_l = 80`, and `eta_p = 0.2`.

## User Study

SLA includes both naturalness and semanticity studies:

- 100 AMT participants, split evenly across the two studies
- 30 videos per study: 10 from UCF-101, 10 from HMDB-51, 10 from Kinetics-400
- More than 50% of adversarial videos were judged "very unaffected" in semanticity across datasets
- On UCF-101 this exceeds 60%
- Corner-logo placement scored 4.2 on anomaly noticeability-hardness and 2.1 on disturbance, versus 2.7 and 3.8 for center placement

![User study](assets/figures/D_user.png)
*Figure 2. Statistical distributions of naturalness and semanticity scores from the user study.*

## Visualizations

![Attack examples](assets/figures/example_different_attacks.png)
*Figure 3. Visual comparison of different attack methods.*

![Grad-CAM visualization](assets/figures/SLA_attack_visual.png)
*Figure 4. Grad-CAM visualizations of SLA. The top rows correspond to targeted attacks and the bottom rows correspond to untargeted attacks.*

![Optimization comparison](assets/figures/Comparison_optimization.png)
*Figure 5. Comparison of optimization behaviors from the appendix, illustrating the effect of perturbation optimization choices.*

## Implementation Status

What is implemented in this refactor:

- A complete three-stage SLA pipeline with typed outputs
- A reusable black-box model interface
- RL-based logo placement search
- A localized square-search optimizer for Stage 3
- A lightweight moment-matching stylizer so the repo runs without shipping large proprietary weights

What remains model-specific:

- Real C3D / I3D checkpoints
- Dataset preprocessing pipelines for UCF-101, HMDB-51, Kinetics-400, and Kinetics-700
- Optional replacement of the lightweight stylizer with the original style-transfer backbone

## Citation

If you use this repository, cite both the SLA manuscript and the cited reference repository and paper below.

```bibtex
@ARTICLE{11571000,
  author={Tang, Duoxun and Cao, Yuxin and Xiao, Xi and Wang, Derui and Wen, Sheng and Zhu, Tianqing},
  journal={IEEE Transactions on Dependable and Secure Computing}, 
  title={Query-Efficient Video Adversarial Attack with Stylized Logo on Service Computing}, 
  year={2026},
  volume={},
  number={},
  pages={1-14},
  keywords={Videos;Modeling;Service level agreements;Optimization;Watermarking;Conferences;Cleaning;Computers;Kinetic theory;Computer vision;Video adversarial attacks;style transfer;video classification systems},
  doi={10.1109/TDSC.2026.3705579}}


@inproceedings{cao2024logostylefool,
  title={Logostylefool: Vitiating video recognition systems via logo style transfer},
  author={Cao, Yuxin and Zhao, Ziyu and Xiao, Xi and Wang, Derui and Xue, Minhui and Lu, Jin},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  volume={38},
  number={2},
  pages={945--953},
  year={2024}
}
```

Reference repository:
- `https://github.com/ziyuzhao-zzy/LogoStyleFool`
Structured references are also provided in `docs/references.bib` and `CITATION.cff`.
