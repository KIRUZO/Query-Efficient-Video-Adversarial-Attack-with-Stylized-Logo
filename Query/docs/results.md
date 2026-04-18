# SLA Results Digest

This document condenses the quantitative material from the SLA manuscript source bundled in the parent directory. The README keeps the high-level story; this file keeps more of the paper-level tables.

## Attack Performance

### UCF-101

| Model | Method | Targeted FR (2-stage FR) | Targeted AQ (2-stage AQ) | Untargeted FR (2-stage FR) | Untargeted AQ (2-stage AQ) |
| --- | --- | ---: | ---: | ---: | ---: |
| C3D | LogoStyleFool | 44% (8%) | 22,993.9 (4,124.4) | 94% (79%) | 4,661.5 (978.4) |
| C3D | SLA | 65% (11%) | 9,288.2 (3,446.7) | 96% (80%) | 3,313.6 (782.7) |
| I3D | LogoStyleFool | 37% (6%) | 20,315.5 (2,999.2) | 95% (83%) | 3,955.3 (889.7) |
| I3D | SLA | 55% (8%) | 10,443.7 (2,732.1) | 97% (88%) | 3,089.6 (794.1) |

### HMDB-51

| Model | Method | Targeted FR (2-stage FR) | Targeted AQ (2-stage AQ) | Untargeted FR (2-stage FR) | Untargeted AQ (2-stage AQ) |
| --- | --- | ---: | ---: | ---: | ---: |
| C3D | LogoStyleFool | 46% (12%) | 18,200.9 (3,161.9) | 96% (86%) | 3,396.6 (901.6) |
| C3D | SLA | 76% (14%) | 7,124.1 (2,854.6) | 98% (88%) | 1,624.3 (693.7) |
| I3D | LogoStyleFool | 43% (11%) | 20,612.8 (4,723.9) | 94% (88%) | 849.5 (774.6) |
| I3D | SLA | 66% (13%) | 11,509.6 (3,368.1) | 100% (96%) | 624.9 (614.9) |

### Kinetics-400

| Model | Method | Targeted FR (2-stage FR) | Targeted AQ (2-stage AQ) | Untargeted FR (2-stage FR) | Untargeted AQ (2-stage AQ) |
| --- | --- | ---: | ---: | ---: | ---: |
| C3D | LogoStyleFool | 22% (4%) | 21,093.3 (7,559.1) | 91% (82%) | 1,824.9 (930.1) |
| C3D | SLA | 39% (5%) | 17,641.3 (5,601.4) | 97% (87%) | 1,552.4 (900.8) |
| I3D | LogoStyleFool | 20% (6%) | 23,602.7 (6,221.6) | 83% (82%) | 4,422.4 (1,471.4) |
| I3D | SLA | 33% (7%) | 10,921.8 (5,283.5) | 95% (83%) | 3,679.9 (1,224.3) |

### Kinetics-700

| Model | Method | Targeted FR (2-stage FR) | Targeted AQ (2-stage AQ) | Untargeted FR (2-stage FR) | Untargeted AQ (2-stage AQ) |
| --- | --- | ---: | ---: | ---: | ---: |
| C3D | LogoStyleFool | 24% (5%) | 21,733.1 (7,605.9) | 92% (84%) | 1,887.2 (943.7) |
| C3D | SLA | 54% (6%) | 18,053.8 (5,735.5) | 98% (89%) | 1,615.9 (931.8) |
| I3D | LogoStyleFool | 22% (7%) | 24,652.4 (6,488.2) | 85% (83%) | 4,618.5 (1,527.0) |
| I3D | SLA | 35% (10%) | 11,390.7 (5,499.0) | 96% (85%) | 3,862.5 (1,271.3) |

## Defense Robustness

| Victim | Attack | UCF-101 LGS | UCF-101 PC | HMDB-51 LGS | HMDB-51 PC | Kinetics-400 LGS | Kinetics-400 PC |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| C3D | SLA | 52.5% | 55.5% | 56.0% | 45.0% | 52.5% | 46.5% |
| I3D | SLA | 42.5% | 42.0% | 52.5% | 59.5% | 45.0% | 41.0% |

## Ablation on UCF-101

| Variant | Targeted FR (2-stage FR) | Targeted AQ | Untargeted FR (2-stage FR) | Untargeted AQ |
| --- | ---: | ---: | ---: | ---: |
| Random style image | 31% (6%) | 15,972.2 (2,185.4) | 92% (74%) | 2,738.0 (682.3) |
| Solid color initialization | 36% (6%) | 13,968.6 (4,166.5) | 87% (72%) | 5,651.6 (1,063.7) |
| Vertical strips initialization | 49% (9%) | 13,410.8 (4,391.6) | 94% (86%) | 3,003.4 (785.2) |
| `mu_a = 0` | 58% (9%) | 11,935.9 (3,918.4) | 90% (82%) | 4,222.7 (917.3) |
| `mu_d = 0` | 62% (11%) | 10,808.0 (3,777.3) | 90% (80%) | 4,116.2 (801.1) |
| Random step direction | 57% (7%) | 12,869.9 (3,844.0) | 91% (82%) | 4,321.9 (1,022.1) |

The manuscript reports the full SLA configuration at `AQ_3 = 5,841.5` for targeted attacks and `AQ_3 = 2,530.9` for untargeted attacks when discussing Stage 3 gains over the random-step ablation.

## Hyperparameters

The appendix selects the following final values:

- `N_s = 5`
- `N_l = 80`
- `eta_p = 0.2`

## User Study

- 100 Amazon Mechanical Turk participants were split evenly between naturalness and semanticity studies.
- Each study used 30 videos: 10 from UCF-101, 10 from HMDB-51, and 10 from Kinetics-400.
- More than 50% of adversarial videos were rated "very unaffected" in semanticity, exceeding 60% on UCF-101.
- Corner-logo videos scored 4.2 on noticeability-hardness and 2.1 on disturbance, versus 2.7 and 3.8 for center-logo videos.
