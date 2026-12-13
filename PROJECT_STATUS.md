# Project Status — EXPERIMENTS CLOSED

The final research record includes STEP 34 and STEP 35.1 as **post-Test validation supplements**. No further training, inference, learning-rate, epsilon, or normalization search is part of this record. The independent [100-frame Test pilot](outputs/step31_final_test/STEP31_REPORT.md) and its validation-selected Initial/C/D scope are unchanged. Official A, B-R/B-G/B-B, and E have **no Test evaluation**. See the [final report](FINAL_PROJECT_REPORT.md), [numerical summary](EXPERIMENT_SUMMARY.csv), and [evidence index](EVIDENCE_INDEX.md).

## Midterm research questions and achieved scope

| Question | Meaning preserved from the midterm presentation | Completed evidence and boundary |
|---|---|---|
| RQ1-1 | Is a single R, G, or B channel sufficient as input? | [STEP 34](outputs/step34_fixed_color_ablation/STEP34_REPORT.md) evaluated A/B/Initial/C/D on 200 Clean validation frames. All B substitutions yielded valid poses, but accuracy varied. The grayscale-trained CNN was not retrained by channel, so general information sufficiency is unproven. |
| RQ1-2 | How does a linear versus log-linear projection affect localization under pose supervision? | [STEP 35.1](outputs/step35_loglinear_ablation/STEP35_1_REPORT.md) compared D and E with one frozen 15k CNN, seed 17 and 100 pose-supervised updates. E0 clean distinguishes initial log-linear representation from its trained E endpoint. D/E results are validation-only; E's calibration changes the starting input. |
| RQ2-1 | How do two supervision choices affect grayscale conversion under the same initialization and training budget? | **The central C/D comparison.** [STEP 26/28 training](outputs/cd_pilot_15k_lr1e2_100/STEP28_AUDIT.md) and [STEP 29 pose/mechanism analysis](outputs/step29_final_lr_analysis/STEP29_REPORT.md) show different RGB-weight updates, with no consistent final-pose superiority. The 100-frame [Test pilot](outputs/step31_final_test/STEP31_REPORT.md) covered validation-selected C/D LR 1e-3. |
| RQ2-2 | Which definition of reprojection loss should be used? | The existing DSAC* robust valid-point reprojection term plus invalid-point fallback was defined and adopted in [rgb_init_objective.py](scripts/rgb_init_objective.py), including depth/reprojection validity conditions. The chosen loss's **relative superiority or optimality was not tested**; the question did not require an empirical sweep of multiple losses. | 
| RQ3 | Do the newly learned grayscale transformations adapt to color-tone changes caused by illumination changes? | Under the six fixed synthetic photometric perturbations, learned projections did not establish a consistent robustness improvement. E had lower absolute 25cm/10° accuracy than D in all six conditions, although its clean-relative degradation was smaller in some conditions. E0 was not evaluated under perturbations, and generalization to real illumination or day/night changes was not tested. [STEP 30](outputs/step30_photometric_robustness/STEP30_REPORT.md), [STEP 31](outputs/step31_final_test/STEP31_REPORT.md), [STEP 35.1](outputs/step35_loglinear_ablation/STEP35_1_REPORT.md). |

The midterm presentation identified **C versus D as the main comparison**. STEP 34/35.1 broaden the validation description of fixed and log-linear representations without replacing that priority.

## Experiment closure and provenance

- Shared initial CNN: 15,000 updates, checkpoint SHA256 `4c5ea7362ccf554a50a5e81cf8a8bd349a5b2ee67de342c980f9d3063ddaa23c` ([published sidecar](outputs/chess_initialization_20000/step15000/checkpoint_00015000.pt.sha256)); model weights remain local.
- Official A is upstream PIL grayscale. Initial is continuous float luma; they are separate rows in [STEP 34](outputs/step34_fixed_color_ablation/fixed_color_comparison.json).
- [STEP 35 HOLD](outputs/step35_loglinear_ablation/training_audit.json) recorded a CPU/GPU integrity-check error before the first update. [STEP 35.1 PASS](outputs/step35_loglinear_ablation/step35_1/training_audit.json) is a separate, fully audited 100-update E run; the earlier HOLD record is preserved.
- The Test manifest selects 50 frames from each official Test sequence, **100 total** ([manifest](outputs/step31_final_test/test_manifest.json)); this is a held-out pilot, not the 2,000-frame benchmark. STEP 34/35.1 did not use Test for training, calibration, selection, or inference.
- One Chess scene, one projection-training seed, short projection training, a frozen CNN, correlated validation frames, and synthetic photometric conditions limit generalization. The completed comparisons are descriptive; intermediate metric associations do not establish causation.

**RQ3 conclusion:** No consistent robustness gain was established under the fixed synthetic conditions. This is not evidence of generalization to real illumination changes.

**Final state: EXPERIMENTS CLOSED.**
