# DSAC* RGB Projection — Final Project Report

**Final status: EXPERIMENTS CLOSED.** This report consolidates completed experiments through STEP 35.1 without additional training or inference. STEP 34 and STEP 35.1 are post-Test validation supplements. The numerical record is also available in [EXPERIMENT_SUMMARY.csv](EXPERIMENT_SUMMARY.csv), with source paths for every row; [EVIDENCE_INDEX.md](EVIDENCE_INDEX.md) identifies the underlying files.

## 1. Original Research Motivation and Research Questions

DSAC* camera relocalization normally receives a grayscale image. The midterm questions were: **RQ1-1**, whether a single R, G, or B channel is sufficient as input; **RQ1-2**, how linear versus log-linear projection behaves; **RQ2-1**, how two supervision choices affect grayscale conversion under the same initialization and training budget; **RQ2-2**, how to define the reprojection loss; and **RQ3**, whether the newly learned grayscale transformations adapt to color-tone changes caused by illumination changes. The slide identified **C versus D as the central comparison**. RQ2-2 asked for loss selection and definition; it did not require a performance sweep over candidate losses. The project selected and implemented the upstream robust reprojection term with invalid-point fallback, without testing its relative optimality. The original hypothesis did **not** assume an improvement. [Original protocol](protocol/EXPERIMENT_PROTOCOL_KO.md), [research gates](docs/EXPERIMENT_GATES.md), [loss implementation](scripts/rgb_init_objective.py).

## 2. Original A–E Method Design

| Planned method | Input projection | Projection objective | Final status |
|---|---|---|---|
| A | Official PIL grayscale path | None | Completed clean validation with shared 15k CNN; no Test |
| B-R / B-G / B-B | Fixed single RGB channel | None | Completed clean validation with shared 15k CNN; no channel-specific training or Test |
| C | Softmax-constrained linear RGB mix | GT-pose reprojection objective | Implemented and evaluated |
| D | Same learned linear RGB mix | DSAC* pose objective | Implemented and evaluated |
| E | Learned log-linear RGB mix with fixed training-split calibration | Pose objective | Completed 100-update pilot and clean/six-condition validation in STEP 35.1; no Test |

The [original protocol](protocol/EXPERIMENT_PROTOCOL_KO.md) left E's formula and normalization unresolved. The later fixed E adaptation is documented in the [STEP 35.1 report](outputs/step35_loglinear_ablation/STEP35_1_REPORT.md). A/B were evaluated only as input substitutions under the already trained CNN; they are not separately trained baselines.

## 3. Actual Implemented Methods and Scope Changes

The central controlled experiments are projection-only C and D pilots starting from one verified 15k scene-coordinate CNN checkpoint. The CNN was frozen during each pilot. Both LR 1e-3 and LR 1e-2 were trained for C and D on the training split; validation was used to assess and select LR. The independent Test pilot used validation-selected LR 1e-3 C and D. After Test completion, STEP 34 added fixed A/B clean validation, and STEP 35.1 completed one E LR 1e-3 pose-supervised run and validation. Joint CNN–projection fine-tuning and channel-specific B training remain untested. [C/D audit](outputs/cd_pilot_15k_lr1e2_100/STEP28_AUDIT.md), [STEP 34 report](outputs/step34_fixed_color_ablation/STEP34_REPORT.md), [STEP 35.1 report](outputs/step35_loglinear_ablation/STEP35_1_REPORT.md), [final Test configuration](outputs/step31_final_test/evaluation_config.json).

**“Initial” is not official Method A.** Initial in the final validation and Test comparisons uses the 15k CNN with continuous float RGB luma weights `(0.299, 0.587, 0.114)` and DSAC normalization. Official A uses PIL's grayscale conversion and 8-bit quantization. The two paths are measurably different, so Initial is identified as a float-luma reference throughout this report. [Projection code](src/color_projection.py), [grayscale parity audit](outputs/chess_phase3/VALIDATION_REPORT.md), [Test report](outputs/step31_final_test/STEP31_REPORT.md).

## 4. Dataset and Train/Validation/Test Protocol

The project used the official Chess train/test sequence assignment. Train sequences are 01, 02, 04, 06; held-out Test sequences are 03, 05. The locked training-side manifest contains 3,400 training, 200 validation, and 400 embargo frames: validation uses frames 400–449 in each train sequence, and the embargo uses 350–399 and 450–499. Thus validation evaluation has 50 frames × 4 sequences = 200 frames. [Train/validation manifest](outputs/chess_phase5_1/split_manifest.json), [manifest verification code](scripts/chess_rgb_init.py), official split files (local-only paths: `external/dsacstar/datasets/7scenes_source/chess/TrainSplit.txt` and `external/dsacstar/datasets/7scenes_source/chess/TestSplit.txt`; their hashes are recorded in the [Test manifest](outputs/step31_final_test/test_manifest.json)).

The official Chess Test directory holds 2,000 frames, 1,000 per Test sequence. No pre-existing fixed Test manifest was found. Before final inference, the project selected filename-sorted zero-based indices `10 + 20k`, for `k = 0…49`, in each Test sequence. This yielded **50 frames per sequence, 100 Test frames total**, with zero Train/Validation/Test image-ID overlap. It is a **held-out pilot**, **not** a result on the full 2,000-frame benchmark. The selected IDs, full split-ID hashes, split-file hashes, and verification rule are in the [Test manifest](outputs/step31_final_test/test_manifest.json); its SHA256 is `6419ae1ac7c89d05f04a00547eb81b566da7def2511359ac30ee62a6cd875684` ([manifest sidecar](outputs/step31_final_test/test_manifest.json.sha256)).

## 5. RGB Projection and Loss Formulations

For float RGB input `x ∈ [0,1]`, C/D use `w = softmax(θ)`, `Y = Σᵢ wᵢ xᵢ`, and normalized CNN input `(Y − 0.4)/0.25`; initial `w = (0.299, 0.587, 0.114)`. The CNN still accepts one channel. [Projection implementation](src/color_projection.py), [original protocol](protocol/EXPERIMENT_PROTOCOL_KO.md).

C trains `θ` with the GT camera-pose objective `L = [Σvalid ρ(e_px) + Σinvalid ||camera_point − proxy||₁] / N`, where `ρ(e)=e` up to 100 px and `ρ(e)=√(100e)` above that point. Valid predictions satisfy camera depth 0.1–1,000 m and reprojection error ≤1,000 px. D obtains a pose-level gradient from `dsacstar.backward_rgb`, then backpropagates through the frozen CNN to `θ`. These are different training losses. [Loss code](scripts/rgb_init_objective.py), [C/D runner](scripts/ae_runner.py).

The reported **validation loss** for **both** C and D is the arithmetic mean of this GT-pose `rgb_init_loss` over the 200 validation images at update 100. It is not D's pose training loss and is not reprojection error under an estimated pose. [Runner validation loop](scripts/ae_runner.py), [mechanism report](outputs/step29_final_lr_analysis/STEP29_REPORT.md).

RQ2-2 was resolved by defining and adopting this existing DSAC* robust reprojection objective, including the invalid-point fallback. The source [rgb_init_objective.py](scripts/rgb_init_objective.py) implements the term used for C training and for GT-pose validation diagnostics. The project did **not** compare multiple loss definitions empirically, so the selected loss is not claimed to be optimal.

For E, `w=softmax(θ)` and `F=Σᶜ wᶜ log(Iᶜ+1/255)` on float RGB `[0,1]`. With whole-pixel training-split statistics from 3,400 frames, `gray_E=clip(μ_D+(F−μ_E)σ_D/σ_E,0,1)`, then normalized input `(gray_E−0.4)/0.25`. The four calibration moments are fixed before training; validation and Test pixels were excluded. The initial D and E weights match, but their input images do not. This single-image, training-split calibration and DSAC* pose objective differ from the image-pair rescaling and matchability objective of [Clement et al., Section III-B](https://arxiv.org/html/1904.01080v5); the E run is not a full reproduction of that paper. [E projection source](outputs/step35_loglinear_ablation/loglinear_projection.py), [calibration statistics](outputs/step35_loglinear_ablation/calibration_stats.json), [STEP 35.1 report](outputs/step35_loglinear_ablation/STEP35_1_REPORT.md).

## 6. Training Configuration and Integrity Verification

The shared initialization is the full-network 15,000-update checkpoint: seed 17, initial-stage LR 1e-4, batch size 1, with upstream mode-0 augmentation and the locked training-side manifest. Its SHA256 is `4c5ea7362ccf554a50a5e81cf8a8bd349a5b2ee67de342c980f9d3063ddaa23c`. Checkpoint (local-only artifact: `outputs/chess_initialization_20000/step15000/checkpoint_00015000.pt`), [published checkpoint metadata](outputs/checkpoint_provenance.json), [sidecar](outputs/chess_initialization_20000/step15000/checkpoint_00015000.pt.sha256), [initialization report](outputs/chess_initialization_20000/VALIDATION_REPORT.md).

Each subsequent C/D pilot used seed 17, 100 Adam updates, batch size 1, constant LR, the same image order and starting projection, and a frozen CNN. The first LR was 1e-3; STEP 28 changed only the experimental LR to 1e-2 while adding gradient-norm logging. All C/D checkpoint SHA256 sidecars matched, the initial checkpoint and manifest fingerprints matched provenance, all pilot losses were finite, and zero CNN state entries changed. STEP 26 did not log gradient norms, so its gradient-norm column is **NOT AVAILABLE**; STEP 28 logged finite norms. [Machine-readable training audit](outputs/cd_pilot_15k_lr1e2_100/audit_metrics.json), [STEP 28 report](outputs/cd_pilot_15k_lr1e2_100/STEP28_AUDIT.md), [STEP 26 C log](outputs/cd_pilot_15k_lr1e3_100/C/events.jsonl), [STEP 26 D log](outputs/cd_pilot_15k_lr1e3_100/D/events.jsonl).

The initial CNN stage used upstream mode-0 augmentation, whereas the C/D RGB adapter pilots used deterministic unaugmented inputs. D also samples native DSAC* hypotheses for its pose objective, whereas C computes the deterministic GT-pose reprojection objective. These stage and objective differences limit attribution outside the matched C–D pilot. Initial checkpoint config (local-only artifact: `outputs/chess_initialization_20000/step15000/checkpoint_00015000.pt`), [RGB adapter](src/rgb_dataset.py), [C/D runner](scripts/ae_runner.py).

The first E attempt, [STEP 35 HOLD audit](outputs/step35_loglinear_ablation/training_audit.json), stopped **before any update** because its CNN integrity assertion compared CUDA and CPU tensors. The corrected STEP 35.1 preflight required matching dtype and exact tensor equality on the reference device, and reran the projection and full-CNN gradient checks. The separate E run completed 100 Adam pose-loss updates at LR 1e-3 and seed 17 in the **same training-image order as D**; the CNN changed in zero state entries, all logged losses and gradients were finite, and the local checkpoint SHA256 is `4dce375c312664caa00ce1b7292bfaa7152c43602f36374b2e37208de530a142`. Its final RGB weights were `(0.292110,0.590682,0.117208)`, weight L1 change `0.013780`, and GT-pose validation loss `87.4294`. Checkpoint (local-only artifact: `outputs/step35_loglinear_ablation/step35_1/checkpoint_00000100.pt`), [sidecar](outputs/step35_loglinear_ablation/step35_1/checkpoint_00000100.pt.sha256), [preflight audit](outputs/step35_loglinear_ablation/step35_1/preflight_audit.json), [training audit](outputs/step35_loglinear_ablation/step35_1/training_audit.json), [STEP 35.1 report](outputs/step35_loglinear_ablation/STEP35_1_REPORT.md).

## 7. Learning Rate Ablation

The following table is transcribed from the [training audit](outputs/cd_pilot_15k_lr1e2_100/audit_metrics.json). Weight L1 is the sum of absolute RGB-weight changes from the common initialization. “Validation loss” is the GT-pose objective defined above.

| Method | LR | Final RGB weights | Weight L1 change | Input mean / max abs change | Validation loss |
|---|---:|---|---:|---:|---:|
| C | 1e-3 | 0.301421, 0.580144, 0.118436 | 0.013713 | 0.001221 / 0.017490 | 70.1119 |
| C | 1e-2 | 0.315955, 0.533911, 0.150135 | 0.106178 | 0.009493 / 0.140705 | 70.0947 |
| D | 1e-3 | 0.303972, 0.581625, 0.114403 | 0.010749 | 0.001696 / 0.016155 | 70.1045 |
| D | 1e-2 | 0.293508, 0.578916, 0.127577 | 0.027153 | 0.003662 / 0.045237 | 70.1571 |

The larger LR produced larger Projection changes but not a consistent validation-pose gain. The table below uses the **same 200 validation images** and is sourced from [STEP 29 pose comparison](outputs/step29_final_lr_analysis/pose_comparison.json); medians are valid-pose medians and accuracies include all frames.

| Model | Median translation (cm) | Median rotation (°) | 5cm/5° | 25cm/10° |
|---|---:|---:|---:|---:|
| Initial float luma | 13.532 | 3.596 | 3.5% | 68.0% |
| C LR 1e-3 | 13.493 | 3.578 | 3.0% | 70.0% |
| C LR 1e-2 | 13.394 | 3.507 | 3.5% | 67.0% |
| D LR 1e-3 | 13.576 | 3.566 | 2.5% | 68.5% |
| D LR 1e-2 | 13.913 | 3.748 | 2.5% | 69.5% |

The original priority metric was 5cm/5°. The eventual Test LR choice used the **mean 25cm/10° accuracy over the six synthetic validation perturbations**, not the priority metric; this was a validation-based post hoc choice. C LR 1e-3 averaged 60.000% versus 58.917% for 1e-2; D LR 1e-3 averaged 60.083% versus 58.833% for 1e-2. The independent Test set did not enter that choice. [STEP 30 machine-readable result](outputs/step30_photometric_robustness/robustness_comparison.json), [Test configuration and selection record](outputs/step31_final_test/evaluation_config.json).

## 8. Scene Coordinate and Mechanism Analysis

The [STEP 29 mechanism analysis](outputs/step29_final_lr_analysis/mechanism_analysis.json) compares prediction-grid scene coordinates to the Initial model on identical validation images. It also reports a **GT-pose** robust reprojection term and the full GT-pose validation objective. These do not measure error under an estimated pose.

| Model | Mean scene-coordinate L2 change vs Initial (m) | GT-pose full objective | GT-pose valid-only robust reprojection |
|---|---:|---:|---:|
| Initial float luma | reference | 70.1272 | 70.0100 |
| C LR 1e-3 | 0.00191 | 70.1119 | 69.9946 |
| C LR 1e-2 | 0.01443 | 70.0947 | 69.9772 |
| D LR 1e-3 | 0.00256 | 70.1045 | 69.9873 |
| D LR 1e-2 | 0.00534 | 70.1571 | 70.0397 |

The valid-only robust reprojection value sums valid-point robust pixel errors and divides by **all** grid points; it is not raw mean valid-pixel error. Estimated-pose inlier count/ratio was captured only for the new LR 1e-2 inference; the older pose files did not retain estimated poses or scene coordinates. GT scene-coordinate error is **NOT AVAILABLE** because the validation RGB data has no corresponding GT-coordinate/depth directory. Across paired validation images, the reported Spearman associations between change in scene-coordinate distance and translation-error change were 0.014 for C and 0.021 for D; they do not establish causation. [Mechanism definitions and rows](outputs/step29_final_lr_analysis/mechanism_analysis.json), [STEP 29 report](outputs/step29_final_lr_analysis/STEP29_REPORT.md).

## 9. Validation Photometric Robustness Results

The original protocol named brightness, contrast, and channel gain but did not fix severity values. Before STEP 30 inference, six settings were newly fixed: brightness factors 0.7/1.3, contrast factors 0.7/1.3 around 0.5, and channel gains warm `(1.2,1.0,0.8)` / cool `(0.8,1.0,1.2)`. Each acts independently on float RGB before Projection, then clips to `[0,1]`; the clean pose results were reused. **Brightness here is multiplicative**, as specified in the fixed STEP 30 configuration. [Precommitted configuration](outputs/step30_photometric_robustness/evaluation_config.json), [robustness report](outputs/step30_photometric_robustness/STEP30_REPORT.md).

The following entries are **25cm/10° validation accuracies (%)**, all sourced from [STEP 30 results](outputs/step30_photometric_robustness/robustness_comparison.json). Each condition uses 200 validation images; full translation/rotation summaries, 5cm/5° results, clean-relative drops, and paired sequence rows are in the source and [summary CSV](EXPERIMENT_SUMMARY.csv).

| Condition | Initial | C 1e-3 | C 1e-2 | D 1e-3 | D 1e-2 |
|---|---:|---:|---:|---:|---:|
| Brightness 0.7 | 57.0 | 57.5 | 53.0 | 56.0 | 53.0 |
| Brightness 1.3 | 49.5 | 49.0 | 49.0 | 50.0 | 48.0 |
| Contrast 0.7 | 59.5 | 59.0 | 56.5 | 60.0 | 60.5 |
| Contrast 1.3 | 56.0 | 56.5 | 58.0 | 58.0 | 56.0 |
| Warm gain | 65.5 | 66.5 | 65.5 | 66.5 | 66.0 |
| Cool gain | 70.5 | 71.5 | 71.5 | 70.0 | 69.5 |

Absolute perturbed accuracy and **drop from each model's own clean accuracy** are separate quantities. No learned Projection improved both consistently across all six settings; some local gains were accompanied by losses elsewhere. All 6,000 new validation perturbation pose outputs were valid. [STEP 30 result and clean-relative fields](outputs/step30_photometric_robustness/robustness_comparison.json), [STEP 30 report](outputs/step30_photometric_robustness/STEP30_REPORT.md).

### Post-Test validation supplements: STEP 34 and STEP 35.1

STEP 34 used the same 15k CNN and 200 clean validation images for official PIL A and the three fixed single-channel B inputs, without B-specific CNN training. It reused verified Initial/C/D rows; A was separately verified against the older 15k official grayscale evaluation. STEP 35.1 completed E after preserving the original zero-update STEP 35 HOLD. The next table reports **absolute Clean performance**; all seven A/B/Initial/C/D/E0/E pose sets had 200/200 valid estimates. Median/mean errors and sequence/paired data are in the [STEP 34 result](outputs/step34_fixed_color_ablation/fixed_color_comparison.json) and [STEP 35.1 result](outputs/step35_loglinear_ablation/step35_1/loglinear_comparison.json). A valid pose need not be accurate.

| Method | Median / mean translation (cm) | Median / mean rotation (°) | 5cm/5° | 25cm/10° |
|---|---:|---:|---:|---:|
| A official PIL | 13.28 / 22.23 | 3.54 / 8.29 | 3.0% | 71.0% |
| B-R | 14.80 / 27.99 | 3.72 / 10.48 | 7.5% | 59.0% |
| B-G | 15.56 / 25.61 | 4.24 / 9.15 | 0.5% | 66.0% |
| B-B | 18.63 / 41.06 | 4.48 / 12.15 | 2.0% | 56.0% |
| Initial float luma | 13.53 / 22.44 | 3.60 / 8.27 | 3.5% | 68.0% |
| C LR 1e-3 | 13.49 / 22.44 | 3.58 / 8.33 | 3.0% | 70.0% |
| D LR 1e-3 | 13.58 / 23.04 | 3.57 / 8.41 | 2.5% | 68.5% |
| E0 untrained log-linear | 20.87 / 39.25 | 4.61 / 13.31 | 1.0% | 55.0% |
| E trained log-linear | 21.93 / 37.72 | 4.67 / 12.73 | 0.5% | 54.5% |

The normalized A-versus-Initial input mean/max absolute difference was `0.003887 / 0.007843` on the same frames. Among B substitutions, B-G had the highest 25cm/10° rate while B-R had the highest 5cm/5° rate; this does not identify a general best channel. E0→E Clean 25cm/10° changed `55.0% → 54.5%`. D→E Clean changed `68.5% → 54.5%` (−14.0 percentage points for E), while E's different calibrated initial input limits attribution to the log operation alone. [STEP 34 report](outputs/step34_fixed_color_ablation/STEP34_REPORT.md), [STEP 35.1 paired results](outputs/step35_loglinear_ablation/step35_1/loglinear_comparison.json).

The table below separates **absolute perturbed 25cm/10° accuracy** from the **drop relative to each model's own Clean result**. D's six rows are verified STEP 30 results; E's 1,200 new rows use the identical fixed conditions. Full 5cm/5°, errors, failures, per-sequence rows and paired comparisons are in the [STEP 35.1 result](outputs/step35_loglinear_ablation/step35_1/loglinear_comparison.json).

| Condition | D absolute | E absolute | D Clean-relative drop | E Clean-relative drop |
|---|---:|---:|---:|---:|
| Brightness 0.7 | 56.0% | 25.0% | +12.5 pp | +29.5 pp |
| Brightness 1.3 | 50.0% | 44.5% | +18.5 pp | +10.0 pp |
| Contrast 0.7 | 60.0% | 25.0% | +8.5 pp | +29.5 pp |
| Contrast 1.3 | 58.0% | 37.0% | +10.5 pp | +17.5 pp |
| Warm gain | 66.5% | 55.5% | +2.0 pp | −1.0 pp |
| Cool gain | 70.0% | 62.5% | −1.5 pp | −8.0 pp |

The six-condition mean absolute 25cm/10° accuracy was **60.083% D** and **41.583% E**. E was lower in every condition's absolute accuracy, while its Clean-relative drops were smaller than D's in some settings. This is not a uniform robustness gain. E0 was Clean-only, so D/E perturbation differences cannot be attributed solely to E weight learning. These post-Test validation supplements do not change the earlier Test model selection or results. [STEP 35.1 report](outputs/step35_loglinear_ablation/STEP35_1_REPORT.md).

## 10. Independent Test Results

After validation-only LR selection, Initial float luma, C LR 1e-3 and D LR 1e-3 were evaluated on the fixed **100-frame held-out Test pilot**. The same clean and six perturbation conditions were applied; 2,100 Test pose inferences were completed with zero failed poses. The table reports **25cm/10° accuracy (%)**, sourced from [final Test results](outputs/step31_final_test/final_test_results.json), with the frame set defined in the [Test manifest](outputs/step31_final_test/test_manifest.json). Full median/mean errors, 5cm/5° accuracies, clean-relative degradation, and per-sequence paired data are in those results and the [summary CSV](EXPERIMENT_SUMMARY.csv).

**A, B-R/B-G/B-B, E0 and E were not evaluated on Test.** STEP 34/35.1 never accessed the Test split, and their validation outcomes were not used to change STEP 31's selected models.

| Condition | Initial | C 1e-3 | D 1e-3 |
|---|---:|---:|---:|
| Clean | 89 | 90 | 90 |
| Brightness 0.7 | 69 | 70 | 70 |
| Brightness 1.3 | 55 | 54 | 53 |
| Contrast 0.7 | 66 | 65 | 68 |
| Contrast 1.3 | 79 | 79 | 76 |
| Warm gain | 82 | 82 | 82 |
| Cool gain | 93 | 95 | 93 |

On clean Test, C and D are each 1 percentage point above Initial at 25cm/10°, while their 5cm/5° accuracies are **11% and 13%**, below Initial's **14%**. Neither learned Projection improves 25cm/10° under every Test perturbation. Test brightness 1.3 shows C/D below Initial; other conditions are mixed. These figures describe only the 100 selected Test frames, not the 2,000-frame benchmark. [Test summaries](outputs/step31_final_test/final_test_results.json), [Test report](outputs/step31_final_test/STEP31_REPORT.md).

## 11. Discussion

The central C/D frozen-CNN pilots show that pose and reprojection objectives can move RGB weights differently, but do not establish a consistent final-pose advantage for either objective. Larger LR changed the projection more without a consistent accuracy gain; scene-coordinate change magnitude was not a reliable proxy for final pose improvement. STEP 34's fixed-channel substitutions all produced valid poses, while threshold accuracy varied strongly by channel and sequence. STEP 35.1 E underperformed D in Clean and all six absolute perturbed 25cm/10° rates, but E's initial calibrated image already differed materially from D's and E0 was not perturbed. The independent Test pilot showed small clean 25cm/10° gains for C/D alongside lower clean 5cm/5° rates and no uniform perturbation advantage. These are descriptive outcomes under one split and seed, not proof of a general causal ranking. [C/D audit](outputs/cd_pilot_15k_lr1e2_100/audit_metrics.json), [mechanism analysis](outputs/step29_final_lr_analysis/mechanism_analysis.json), [STEP 34](outputs/step34_fixed_color_ablation/fixed_color_comparison.json), [STEP 35.1](outputs/step35_loglinear_ablation/step35_1/loglinear_comparison.json), [Test pairs](outputs/step31_final_test/final_test_results.json).

## 12. Limitations and Terminology Audit

- **Single scene and seed:** All final comparisons are Chess and the projection pilots used training seed 17; the original multi-seed goal was not met. [Protocol](protocol/EXPERIMENT_PROTOCOL_KO.md), [training audit](outputs/cd_pilot_15k_lr1e2_100/audit_metrics.json), [Test manifest](outputs/step31_final_test/test_manifest.json).
- **Frozen CNN and short budget:** C/D/E change only Projection logits for 100 updates after the initial full-network CNN training; this does not establish joint-training or converged behavior. [C/D runner](scripts/ae_runner.py), [E training audit](outputs/step35_loglinear_ablation/step35_1/training_audit.json).
- **Augmentation and stochastic objective:** The initial CNN stage and later projection pilots did not share an augmentation policy; C/D pilots used unaugmented RGB. D's native pose loss samples hypotheses, unlike C's direct GT-pose reprojection loss. Initial checkpoint (local-only artifact: `outputs/chess_initialization_20000/step15000/checkpoint_00015000.pt`), [RGB dataset adapter](src/rgb_dataset.py), [runner](scripts/ae_runner.py).
- **Synthetic photometric changes:** The six fixed conditions are controlled perturbations, not evidence of real illumination or day/night generalization. [STEP 30 config](outputs/step30_photometric_robustness/evaluation_config.json), [protocol](protocol/EXPERIMENT_PROTOCOL_KO.md).
- **Test pilot size:** The independent Test result covers 50 frames per official Test sequence, 100 total, not the full 2,000-frame benchmark. [Test manifest](outputs/step31_final_test/test_manifest.json).
- **Threshold wording:** The protocol describes strict `<` success thresholds, while the executed [pose metric code](scripts/chess_pose_eval.py) and STEP 29–31 aggregators use `≤`. A read-only audit of saved pose rows found no errors exactly on 5 or 25 cm, or 5 or 10°, so this wording difference did not change recorded accuracies. [Protocol](protocol/EXPERIMENT_PROTOCOL_KO.md), [STEP 29 rows](outputs/step29_final_lr_analysis/pose_comparison.json), [STEP 30 rows](outputs/step30_photometric_robustness/robustness_comparison.json), [STEP 31 rows](outputs/step31_final_test/final_test_results.json).
- **Brightness code path:** The general [ae_eval.photometric](scripts/ae_eval.py) helper implements additive brightness. STEP 30/31 instead used the explicitly precommitted multiplicative factors. Treat results using the [fixed STEP 30 configuration](outputs/step30_photometric_robustness/evaluation_config.json) and [STEP 31 configuration](outputs/step31_final_test/evaluation_config.json), not the helper's default brightness semantics.
- **Historical report context:** The [initialization report](outputs/chess_initialization_20000/VALIDATION_REPORT.md) describes its stage as having no A–E or Test evaluation; that statement predates STEP 26–35.1. Its 15k pose table uses the upstream PIL grayscale path and reports 71.0% at 25cm/10°, whereas the float-luma Initial validation reference reports 68.0%. STEP 34 verified and reused those 15k grayscale rows as official A; they are **not** Initial and are not pooled with Initial. [STEP 34 source and provenance](outputs/step34_fixed_color_ablation/fixed_color_comparison.json), [Initial rows](outputs/step29_final_lr_analysis/pose_comparison.json).
- **Inlier and reprojection terminology:** GT-pose validation objective, GT-pose valid-only robust reprojection, estimated-pose inlier count, and final pose error are distinct. Older STEP 27 results do not contain estimated poses for a paired inlier analysis; GT scene-coordinate error is unavailable. [Mechanism definitions](outputs/step29_final_lr_analysis/mechanism_analysis.json), [loss code](scripts/rgb_init_objective.py).
- **Validation-based model choice:** The final Test C/D LR choice was made after viewing STEP 30 validation perturbation performance, using the six-condition mean of the secondary 25cm/10° metric. The Test pilot was not used for selection. [STEP 30 results](outputs/step30_photometric_robustness/robustness_comparison.json), [locked Test config](outputs/step31_final_test/evaluation_config.json).
- **Post-Test supplements:** STEP 34 and STEP 35.1 only added validation evidence after the independent Test pilot. A/B/E have no Test performance. B channel substitution does not measure retrained single-channel CNNs. E0 has no perturbed evaluation. [STEP 34 report](outputs/step34_fixed_color_ablation/STEP34_REPORT.md), [STEP 35.1 report](outputs/step35_loglinear_ablation/STEP35_1_REPORT.md).
- **Reprojection-loss choice:** RQ2-2's chosen robust objective and invalid-point fallback were implemented, but alternatives were not benchmarked; no relative optimality is claimed. [Loss code](scripts/rgb_init_objective.py), [original protocol](protocol/EXPERIMENT_PROTOCOL_KO.md).

## 13. Final Conclusion

The completed evidence supports limited answers to the original questions. **RQ1-1:** all three single-channel substitutions produced valid poses under the frozen CNN, with varied accuracy; this does not establish channel-wise information sufficiency under retraining. **RQ1-2:** E's fixed-calibrated log-linear representation and 100-update pose-supervised pilot underperformed D on this validation set; its different initial input and the single seed preclude a general architectural ranking. **RQ2-1:** matched C/D objectives changed RGB mixing, but no consistent final-pose superiority was established. **RQ2-2:** the upstream robust reprojection objective with invalid-point fallback was selected, defined and implemented; relative optimality remains untested. **RQ3:** Under the six fixed synthetic photometric perturbations, learned projections did not establish a consistent robustness improvement. E had lower absolute 25cm/10° accuracy than D in all six conditions, although its clean-relative degradation was smaller in some conditions. E0 was not evaluated under perturbations, and generalization to real illumination or day/night changes was not tested. The independent **100-frame Test pilot** covers only Initial/C/D and reports mixed gains and regressions without Test-driven model selection. Multi-seed and full-benchmark claims are outside the evidence. [C/D audit](outputs/cd_pilot_15k_lr1e2_100/STEP28_AUDIT.md), [STEP 34 report](outputs/step34_fixed_color_ablation/STEP34_REPORT.md), [STEP 35.1 report](outputs/step35_loglinear_ablation/STEP35_1_REPORT.md), [final Test report](outputs/step31_final_test/STEP31_REPORT.md).

**EXPERIMENTS CLOSED.**
