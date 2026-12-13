# DSAC* Color Representation Study

**Project status: EXPERIMENTS CLOSED.** The [final report](FINAL_PROJECT_REPORT.md), [source-linked summary](EXPERIMENT_SUMMARY.csv), and [evidence index](EVIDENCE_INDEX.md) cover the completed experiments. STEP 34 and STEP 35.1 are post-Test validation supplements; they do not change the independent Test record.

## Motivation and research questions

DSAC* relocalizes a camera from a one-channel image. We examined fixed RGB representations and learned RGB-to-gray projections on 7-Scenes Chess. The midterm questions concern single-channel sufficiency (RQ1-1), linear versus log-linear projection (RQ1-2), the effect of two supervision choices on grayscale conversion under matched initialization and budget (RQ2-1), how to define reprojection loss (RQ2-2), and whether the newly learned grayscale transformations adapt to color-tone changes caused by illumination changes (RQ3). **C versus D remains the central controlled comparison.** RQ2-2 led to a specified and implemented loss; its relative optimality was not tested. See [PROJECT_STATUS.md](PROJECT_STATUS.md) and the [original protocol](protocol/EXPERIMENT_PROTOCOL_KO.md).

## Methods and scope

All final validation comparisons use the same 15,000-update scene-coordinate CNN checkpoint. A, B, and Initial use it without further training. C, D, and E train projection logits for 100 updates with the CNN frozen, seed 17 and Adam LR 1e-3 for the final matched comparison. C uses the chosen GT-pose reprojection objective; D and E use native DSAC* pose supervision. C/D also have a separate LR 1e-2 validation ablation.

| Method | Input representation | Completed evaluation |
|---|---|---|
| A | Official upstream PIL grayscale, including 8-bit conversion | Clean validation only |
| B-R / B-G / B-B | One resized float RGB channel with DSAC* normalization | Clean validation only; no channel-specific CNN training |
| Initial | Continuous float luma `(0.299 R + 0.587 G + 0.114 B)` | Validation and 100-frame Test pilot |
| C | Learned softmax linear RGB mix, reprojection supervision | Validation and 100-frame Test pilot |
| D | Learned softmax linear RGB mix, pose supervision | Validation and 100-frame Test pilot |
| E0 / E | Initial / learned log-linear RGB mix, fixed training-split calibration | Clean E0 and clean plus six photometric validation conditions for E |

**Initial and official A are different inputs.** A follows the upstream resize → PIL grayscale → tensor → normalization path; Initial mixes resized float RGB before normalization. The [STEP 34 result](outputs/step34_fixed_color_ablation/fixed_color_comparison.json) measures their input and pose differences.

E uses `F = Σ softmax(θ)_c log(I_c + 1/255)` and `gray_E = clip(μ_D + (F − μ_E) σ_D/σ_E, 0, 1)`, then `(gray_E − 0.4)/0.25`. The four moments are fixed from all pixels in **3,400 training images**, without validation or Test input. This single-image adaptation differs from the pairwise rescaling and matchability objective in [Clement et al., Section III-B](https://arxiv.org/html/1904.01080v5); it is not a full reproduction. See [the E source](outputs/step35_loglinear_ablation/loglinear_projection.py), [calibration](outputs/step35_loglinear_ablation/calibration_stats.json), and [STEP 35.1 report](outputs/step35_loglinear_ablation/STEP35_1_REPORT.md).

## Dataset and evaluation

The official Chess training sequences are 01, 02, 04, 06; the official Test sequences are 03 and 05. The [locked manifest](outputs/chess_phase5_1/split_manifest.json) assigns 3,400 train, 200 validation, and 400 embargo frames. Validation uses 50 frames from each training sequence. STEP 34/35.1 use these same 200 clean frames. E0 is clean-only; E uses Clean and the [six fixed STEP 30 perturbations](outputs/step30_photometric_robustness/evaluation_config.json): brightness 0.7/1.3, contrast 0.7/1.3, and warm/cool channel gain on float RGB before projection.

The independent [Test manifest](outputs/step31_final_test/test_manifest.json) contains **50 frames per Test sequence, 100 total**. It is a held-out pilot, not the full 2,000-frame Test benchmark. Only Initial, C LR 1e-3 and D LR 1e-3 were tested. Their LR choice used the six-condition mean validation 25cm/10° accuracy after STEP 30; Test results were not used for selection. **A, B, and E have no Test results.**

## Main validation results

Clean 200-frame pose accuracy below is from [STEP 34](outputs/step34_fixed_color_ablation/fixed_color_comparison.json) and [STEP 35.1](outputs/step35_loglinear_ablation/step35_1/loglinear_comparison.json). All methods generated 200/200 valid poses on Clean, but validity alone does not imply accurate localization.

| Method | 5cm/5° | 25cm/10° |
|---|---:|---:|
| A | 3.0% | 71.0% |
| B-R | 7.5% | 59.0% |
| B-G | 0.5% | 66.0% |
| B-B | 2.0% | 56.0% |
| Initial | 3.5% | 68.0% |
| C LR 1e-3 | 3.0% | 70.0% |
| D LR 1e-3 | 2.5% | 68.5% |
| E0 | 1.0% | 55.0% |
| E | 0.5% | 54.5% |

E's six-perturbation mean 25cm/10° validation accuracy was **41.58%**, versus **60.08%** for D. These are absolute perturbed accuracies. Clean-relative drops are reported separately in the [STEP 35.1 result](outputs/step35_loglinear_ablation/step35_1/loglinear_comparison.json). E0 was not evaluated under perturbations, so the D/E robustness gap cannot be attributed solely to E weight training. The independent 100-frame Test pilot remains mixed: Clean 25cm/10° was 89% Initial and 90% for C/D, while Clean 5cm/5° was 14% Initial, 11% C and 13% D ([Test result](outputs/step31_final_test/final_test_results.json)).

## Installation and reproduction

The code requires an NVIDIA CUDA environment, a separate upstream DSAC* checkout and the licensed 7-Scenes Chess images. The published [environment.yml](environment.yml) is an earlier candidate; recorded experiments used Conda `dsac-abi1`, Python 3.10 and PyTorch 2.7.1+cu126. Follow the [upstream compatibility notes](docs/UPSTREAM_COMPATIBILITY.md) and [setup script](scripts/prepare_upstream.sh). The upstream DSAC* source is BSD-3-Clause licensed; check the original 7-Scenes data terms separately. Dataset bytes, upstream source, model checkpoints and local build artifacts are excluded from this repository. [Checkpoint metadata](outputs/checkpoint_provenance.json) and SHA256 sidecars document local weights without redistributing them.

The [STEP 34 scripts](outputs/step34_fixed_color_ablation/) and [STEP 35.1 scripts](outputs/step35_loglinear_ablation/) document the locked validation procedure. The initial STEP 35 attempt stopped at a CPU/GPU audit comparison before any update; its [HOLD audit](outputs/step35_loglinear_ablation/training_audit.json) is retained separately from the [passing STEP 35.1 audit](outputs/step35_loglinear_ablation/step35_1/training_audit.json). Reproducing numerical poses requires the exact checkpoint files, data, native DSAC* build and recorded environment.


## RQ3 conclusion

Under the six fixed synthetic photometric perturbations, learned projections did not establish a consistent robustness improvement. E had lower absolute 25cm/10° accuracy than D in all six conditions, although its clean-relative degradation was smaller in some conditions. E0 was not evaluated under perturbations, and generalization to real illumination or day/night changes was not tested. See [STEP 30](outputs/step30_photometric_robustness/STEP30_REPORT.md), [STEP 31](outputs/step31_final_test/STEP31_REPORT.md), and [STEP 35.1](outputs/step35_loglinear_ablation/STEP35_1_REPORT.md).

## Limitations

The experiments cover one scene, one projection-training seed, 100-update projection pilots and a frozen CNN. B uses channel substitution without channel-specific CNN retraining. E's calibration changes the initial representation even with D's starting RGB weights. The six illumination changes are synthetic. Validation frames are temporally related; the independent Test pilot covers 100 selected images and excludes A/B/E. The chosen reprojection loss was defined and implemented, but no relative optimality claim was tested. Multiple seeds and the full Test benchmark are not completed. The results do not establish a general optimum color representation or causal mechanism.

**EXPERIMENTS CLOSED.**
