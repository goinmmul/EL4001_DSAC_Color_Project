# DSAC* RGB Color Projection Study

**Project status: EXPERIMENTS CLOSED.** This repository contains the project code, locked evaluation configurations, selected machine-readable results, and the [final evidence report](FINAL_PROJECT_REPORT.md). Training and inference are complete.

## Research motivation

DSAC* camera relocalization uses a one-channel image. We studied whether a learned RGB-to-gray input projection changes localization accuracy or synthetic photometric robustness, and whether training that same projection from a reprojection objective (Method C) or a pose objective (Method D) produces different outcomes. The [original A–E design](protocol/EXPERIMENT_PROTOCOL_KO.md) treated C versus D as the primary controlled comparison.

## Completed methods

| Name | Input and training | Completed scope |
|---|---|---|
| Initial | Continuous float RGB luma projection with weights (0.299, 0.587, 0.114) and the shared 15k CNN | Reference for final comparisons |
| C | Learned softmax RGB mixing, GT-pose reprojection objective | Frozen-CNN pilots at LR 1e-3 and 1e-2 |
| D | Same learned mixing, DSAC* pose objective | Frozen-CNN pilots at LR 1e-3 and 1e-2 |

**Initial is not official Method A.** A uses PIL grayscale conversion, including 8-bit quantization. The planned single-channel B-R/B-G/B-B methods and log-linear E do not have completed matched final evaluations. E's formula was never finalized. See the [final report](FINAL_PROJECT_REPORT.md) and [projection code](src/color_projection.py).

## Dataset and evaluation protocol

The study uses the official Microsoft 7-Scenes **Chess** sequence split: training-side sequences 01, 02, 04, 06 and independent Test sequences 03, 05. The [locked training manifest](outputs/chess_phase5_1/split_manifest.json) defines 3,400 training, 200 validation, and 400 embargo frames. Validation evaluation uses 50 frames from each training sequence, 200 total.

The independent Test evaluation uses the [pre-inference Test manifest](outputs/step31_final_test/test_manifest.json): **50 frames from each Test sequence, 100 total**. It is a held-out pilot, **not** a full 2,000-frame Test benchmark. Train/Validation/Test image-ID overlap was zero. Model selection used validation only; C and D LR 1e-3 were chosen after comparing the six-condition mean validation 25cm/10° accuracy. No Test result was used to select a model. The selection rule and checkpoint digests are in the [Test configuration](outputs/step31_final_test/evaluation_config.json).

The six synthetic conditions were fixed before their evaluation: brightness factors 0.7/1.3, contrast factors 0.7/1.3, and warm/cool RGB channel gains. They are applied to float RGB before projection, independently and with clipping to [0,1]. The exact formulas and seed policy are in the [validation configuration](outputs/step30_photometric_robustness/evaluation_config.json). Its brightness operation is multiplicative; the older general [ae_eval.py](scripts/ae_eval.py) helper uses an additive brightness argument.

## Installation and reproduction

The published code requires an NVIDIA CUDA environment and a separate upstream DSAC* checkout. **Dataset images and model checkpoints are not published** here; source manifests, [checkpoint metadata and hashes](outputs/checkpoint_provenance.json), and results are published. Without the exact checkpoints and 7-Scenes Chess data, the recorded pose results cannot be reproduced byte for byte.

1. Clone this repository and inspect [upstream compatibility notes](docs/UPSTREAM_COMPATIBILITY.md). The included [environment.yml](environment.yml) is an earlier candidate environment, **not** the exact experiment environment. Recorded runs used Conda dsac-abi1, Python 3.10, PyTorch 2.7.1+cu126, and upstream DSAC* commit 308775fa2210c29a3f3e6beab418ed48c8fdc30a; see the [LR audit](outputs/cd_pilot_15k_lr1e2_100/audit_metrics.json).
2. Obtain the official DSAC* source and Chess dataset under the ignored external/ tree, following [scripts/prepare_upstream.sh](scripts/prepare_upstream.sh) and the official upstream setup instructions. Build and verify the DSAC* C++ extension for the local compiler/OpenCV ABI. The upstream source is BSD-3-Clause licensed; check the original 7-Scenes terms before downloading or using the dataset. Neither upstream source nor dataset bytes are redistributed here.
3. Place the exact initialization and C/D checkpoints at the paths recorded in the [Test configuration](outputs/step31_final_test/evaluation_config.json), and verify their SHA256 sidecars. Review the [Test manifest](outputs/step31_final_test/test_manifest.json), [validation photometric configuration](outputs/step30_photometric_robustness/evaluation_config.json), and historical execution scripts under outputs/step29_final_lr_analysis/, outputs/step30_photometric_robustness/, and outputs/step31_final_test/ before independent reproduction.

The repository's [source](src/), [scripts](scripts/), [protocol](protocol/), [evidence index](EVIDENCE_INDEX.md), and [experiment summary CSV](EXPERIMENT_SUMMARY.csv) can be inspected without local data and weights.

## Main results

The table reports **25cm/10° accuracy** for validation-selected C/D LR 1e-3. Values come from [validation robustness results](outputs/step30_photometric_robustness/robustness_comparison.json) and the [100-frame Test pilot](outputs/step31_final_test/final_test_results.json). These splits are not pooled.

| Condition | Validation Initial / C / D | Test Initial / C / D |
|---|---:|---:|
| Clean | 68.0% / 70.0% / 68.5% | 89% / 90% / 90% |
| Brightness 0.7 | 57.0% / 57.5% / 56.0% | 69% / 70% / 70% |
| Brightness 1.3 | 49.5% / 49.0% / 50.0% | 55% / 54% / 53% |
| Contrast 0.7 | 59.5% / 59.0% / 60.0% | 66% / 65% / 68% |
| Contrast 1.3 | 56.0% / 56.5% / 58.0% | 79% / 79% / 76% |
| Warm gain | 65.5% / 66.5% / 66.5% | 82% / 82% / 82% |
| Cool gain | 70.5% / 71.5% / 70.0% | 93% / 95% / 93% |

Larger LR changed RGB weights and scene-coordinate predictions more, but did not consistently improve pose accuracy. The Test pilot showed mixed gains and regressions. Clean Test 25cm/10° was 89% Initial versus 90% C and D; the primary 5cm/5° measure was 14% Initial, 11% C, and 13% D. See the [final report](FINAL_PROJECT_REPORT.md) for definitions, paired results, and provenance.

## Limitations

The final study covers one scene and one training seed. C/D pilots froze the CNN, and the initial CNN stage used a different augmentation policy. Photometric changes are synthetic. The Test evaluation includes 100 selected frames rather than the complete 2,000-frame benchmark. Initial does not represent official PIL Method A. Missing A/B/E comparisons, multi-seed uncertainty, and full-benchmark results are outside the completed evidence. Observed associations between scene-coordinate metrics and pose error are not causal claims. [Final report](FINAL_PROJECT_REPORT.md).

**EXPERIMENTS CLOSED.**
