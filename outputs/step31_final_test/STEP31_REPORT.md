# STEP 31 — Final Independent Test Evaluation

**Scope:** Held-out Chess pilot evaluation on 100 fixed Test frames (50 each from official sequences 03 and 05). This is not the full 2,000-frame Test benchmark. This is the project’s final inference experiment.

## Locked selection and integrity

- STEP 30 validation six-condition mean 25cm/10° accuracy: C LR 1e-3 60.000% versus LR 1e-2 58.917%; D LR 1e-3 60.083% versus LR 1e-2 58.833%. Both LR 1e-3 choices were made after validation; Test results did not enter selection.
- Official TrainSplit sequences: 01, 02, 04, 06. Official TestSplit sequences: 03, 05. Train/Validation/Test image ID overlap: 0. All 2,000 official Test RGB, pose, and calibration entries exist and match filenames.
- No prior fixed Test manifest existed. The pilot selects each test sequence’s sorted filename indices 10, 30, …, 990. Selection was frozen before inference.
- Test manifest SHA256: `6419ae1ac7c89d05f04a00547eb81b566da7def2511359ac30ee62a6cd875684`; evaluation config SHA256: `4390857ab815427342f54439cd81ef33ef6be567f9e8761bd35d1f88369c7a84`.
- Checkpoint SHA256: Initial `4c5ea7362ccf554a50a5e81cf8a8bd349a5b2ee67de342c980f9d3063ddaa23c`; C_1e-3 `ada4bc520c51ccf215e2d855f5b9cac4e02bc0263d72685ec25f54ed6fa3bb1d`; D_1e-3 `512fa7bcb70d15d8b29ae96a1ee9417d8dd82de504ab433c0448d54816bdde9a`.
- STEP 30 formulas, RGB-first application order, fresh DSAC* worker per pose, clean-plus-six conditions, and seed 17 were retained. All three models use the same perturbed frame per condition.
- Total new pose inferences: 3 models × 7 conditions × 100 frames = 2,100. No additional training or tuning was performed.

## Absolute Test pose performance

Translation is cm; rotation is degrees. Median and mean use valid poses only. Accuracy denominators include all frames, counting failed poses as misses.

| Condition | Model | Valid / failed | T median / mean | R median / mean | 5cm/5° | 25cm/10° |
|---|---|---:|---:|---:|---:|---:|
| clean | Initial | 100 / 0 | 11.33 / 17.76 | 3.31 / 5.29 | 14.0% | 89.0% |
| clean | C_1e-3 | 100 / 0 | 11.71 / 17.75 | 3.20 / 5.25 | 11.0% | 90.0% |
| clean | D_1e-3 | 100 / 0 | 10.77 / 15.92 | 3.05 / 4.63 | 13.0% | 90.0% |
| brightness_0.7 | Initial | 100 / 0 | 15.27 / 33.44 | 4.63 / 9.83 | 4.0% | 69.0% |
| brightness_0.7 | C_1e-3 | 100 / 0 | 15.38 / 32.94 | 4.70 / 9.60 | 4.0% | 70.0% |
| brightness_0.7 | D_1e-3 | 100 / 0 | 15.09 / 35.23 | 4.76 / 11.06 | 4.0% | 70.0% |
| brightness_1.3 | Initial | 100 / 0 | 21.52 / 49.02 | 6.35 / 16.56 | 5.0% | 55.0% |
| brightness_1.3 | C_1e-3 | 100 / 0 | 22.13 / 52.70 | 6.94 / 16.13 | 4.0% | 54.0% |
| brightness_1.3 | D_1e-3 | 100 / 0 | 22.26 / 54.62 | 7.48 / 17.09 | 5.0% | 53.0% |
| contrast_0.7 | Initial | 100 / 0 | 20.04 / 31.00 | 5.31 / 9.44 | 3.0% | 66.0% |
| contrast_0.7 | C_1e-3 | 100 / 0 | 20.63 / 29.55 | 5.35 / 9.08 | 1.0% | 65.0% |
| contrast_0.7 | D_1e-3 | 100 / 0 | 19.23 / 30.15 | 4.94 / 9.34 | 2.0% | 68.0% |
| contrast_1.3 | Initial | 100 / 0 | 13.83 / 21.78 | 3.87 / 6.32 | 10.0% | 79.0% |
| contrast_1.3 | C_1e-3 | 100 / 0 | 13.56 / 21.78 | 3.61 / 6.25 | 12.0% | 79.0% |
| contrast_1.3 | D_1e-3 | 100 / 0 | 13.84 / 22.28 | 3.62 / 6.50 | 8.0% | 76.0% |
| channel_gain_warm | Initial | 100 / 0 | 11.07 / 15.91 | 3.24 / 5.16 | 11.0% | 82.0% |
| channel_gain_warm | C_1e-3 | 100 / 0 | 11.04 / 16.12 | 3.24 / 5.26 | 12.0% | 82.0% |
| channel_gain_warm | D_1e-3 | 100 / 0 | 11.61 / 15.42 | 3.31 / 5.10 | 10.0% | 82.0% |
| channel_gain_cool | Initial | 100 / 0 | 10.68 / 18.19 | 3.08 / 5.45 | 14.0% | 93.0% |
| channel_gain_cool | C_1e-3 | 100 / 0 | 10.73 / 19.06 | 3.14 / 5.54 | 13.0% | 95.0% |
| channel_gain_cool | D_1e-3 | 100 / 0 | 10.60 / 16.97 | 3.04 / 5.04 | 11.0% | 93.0% |

## Clean-relative degradation

Positive error deltas and accuracy drops indicate worse performance relative to that model’s Test clean result. This differs from absolute performance under perturbation.

| Condition | Model | ΔT median / mean (cm) | ΔR median / mean (°) | 5cm/5° drop (pp) | 25cm/10° drop (pp) | Failure rise (pp) |
|---|---|---:|---:|---:|---:|---:|
| brightness_0.7 | Initial | 3.94 / 15.67 | 1.31 / 4.54 | +10.0 | +20.0 | +0.0 |
| brightness_0.7 | C_1e-3 | 3.67 / 15.19 | 1.50 / 4.35 | +7.0 | +20.0 | +0.0 |
| brightness_0.7 | D_1e-3 | 4.32 / 19.31 | 1.71 / 6.43 | +9.0 | +20.0 | +0.0 |
| brightness_1.3 | Initial | 10.20 / 31.25 | 3.04 / 11.27 | +9.0 | +34.0 | +0.0 |
| brightness_1.3 | C_1e-3 | 10.42 / 34.95 | 3.74 / 10.88 | +7.0 | +36.0 | +0.0 |
| brightness_1.3 | D_1e-3 | 11.49 / 38.70 | 4.42 / 12.47 | +8.0 | +37.0 | +0.0 |
| contrast_0.7 | Initial | 8.72 / 13.23 | 2.00 / 4.15 | +11.0 | +23.0 | +0.0 |
| contrast_0.7 | C_1e-3 | 8.92 / 11.81 | 2.14 / 3.83 | +10.0 | +25.0 | +0.0 |
| contrast_0.7 | D_1e-3 | 8.46 / 14.23 | 1.89 / 4.71 | +11.0 | +22.0 | +0.0 |
| contrast_1.3 | Initial | 2.50 / 4.01 | 0.56 / 1.03 | +4.0 | +10.0 | +0.0 |
| contrast_1.3 | C_1e-3 | 1.85 / 4.03 | 0.41 / 1.00 | -1.0 | +11.0 | +0.0 |
| contrast_1.3 | D_1e-3 | 3.07 / 6.36 | 0.57 / 1.87 | +5.0 | +14.0 | +0.0 |
| channel_gain_warm | Initial | -0.25 / -1.86 | -0.08 / -0.13 | +3.0 | +7.0 | +0.0 |
| channel_gain_warm | C_1e-3 | -0.67 / -1.63 | 0.04 / 0.01 | -1.0 | +8.0 | +0.0 |
| channel_gain_warm | D_1e-3 | 0.84 / -0.50 | 0.26 / 0.47 | +3.0 | +8.0 | +0.0 |
| channel_gain_cool | Initial | -0.64 / 0.43 | -0.24 / 0.16 | +0.0 | -4.0 | +0.0 |
| channel_gain_cool | C_1e-3 | -0.98 / 1.32 | -0.06 / 0.29 | -2.0 | -5.0 | +0.0 |
| channel_gain_cool | D_1e-3 | -0.17 / 1.05 | -0.01 / 0.41 | +2.0 | -3.0 | +0.0 |

## Paired comparison with Initial

Paired mean ΔT is each selected method minus Initial on the same Test image and condition; negative is better.

| Condition | Method | Paired mean / median ΔT (cm) | Paired mean ΔR (°) | T improved / worsened |
|---|---|---:|---:|---:|
| clean | C_1e-3 | -0.02 / -0.04 | -0.04 | 52 / 48 |
| clean | D_1e-3 | -1.85 / -0.02 | -0.66 | 55 / 45 |
| brightness_0.7 | C_1e-3 | -0.50 / -0.04 | -0.23 | 51 / 49 |
| brightness_0.7 | D_1e-3 | 1.79 / -0.03 | 1.22 | 54 / 46 |
| brightness_1.3 | C_1e-3 | 3.69 / 0.05 | -0.43 | 47 / 53 |
| brightness_1.3 | D_1e-3 | 5.61 / 0.09 | 0.53 | 45 / 55 |
| contrast_0.7 | C_1e-3 | -1.44 / 0.02 | -0.36 | 48 / 52 |
| contrast_0.7 | D_1e-3 | -0.85 / 0.06 | -0.10 | 43 / 57 |
| contrast_1.3 | C_1e-3 | 0.00 / 0.07 | -0.07 | 44 / 56 |
| contrast_1.3 | D_1e-3 | 0.50 / 0.08 | 0.18 | 39 / 61 |
| channel_gain_warm | C_1e-3 | 0.21 / 0.02 | 0.10 | 48 / 52 |
| channel_gain_warm | D_1e-3 | -0.49 / 0.04 | -0.06 | 42 / 58 |
| channel_gain_cool | C_1e-3 | 0.87 / 0.04 | 0.10 | 47 / 53 |
| channel_gain_cool | D_1e-3 | -1.22 / 0.02 | -0.41 | 47 / 53 |

## By official Test sequence

| Condition | Model | Seq | Valid / failed | T median / mean (cm) | R median / mean (°) | 5cm/5° | 25cm/10° |
|---|---|---|---:|---:|---:|---:|---:|
| clean | Initial | 03 | 50 / 0 | 9.52 / 21.20 | 2.95 / 6.15 | 12.0% | 90.0% |
| clean | Initial | 05 | 50 / 0 | 12.43 / 14.33 | 3.44 / 4.43 | 16.0% | 88.0% |
| clean | C_1e-3 | 03 | 50 / 0 | 9.93 / 21.02 | 2.84 / 6.03 | 8.0% | 92.0% |
| clean | C_1e-3 | 05 | 50 / 0 | 12.66 / 14.47 | 3.34 / 4.47 | 14.0% | 88.0% |
| clean | D_1e-3 | 03 | 50 / 0 | 9.98 / 17.93 | 2.77 / 5.00 | 10.0% | 92.0% |
| clean | D_1e-3 | 05 | 50 / 0 | 12.06 / 13.90 | 3.34 / 4.26 | 16.0% | 88.0% |
| brightness_0.7 | Initial | 03 | 50 / 0 | 18.65 / 47.05 | 5.41 / 13.85 | 4.0% | 62.0% |
| brightness_0.7 | Initial | 05 | 50 / 0 | 14.57 / 19.82 | 4.08 / 5.81 | 4.0% | 76.0% |
| brightness_0.7 | C_1e-3 | 03 | 50 / 0 | 19.14 / 47.24 | 5.38 / 13.83 | 4.0% | 62.0% |
| brightness_0.7 | C_1e-3 | 05 | 50 / 0 | 14.22 / 18.64 | 4.09 / 5.37 | 4.0% | 78.0% |
| brightness_0.7 | D_1e-3 | 03 | 50 / 0 | 18.96 / 49.34 | 5.56 / 15.92 | 4.0% | 66.0% |
| brightness_0.7 | D_1e-3 | 05 | 50 / 0 | 14.02 / 21.12 | 4.16 / 6.19 | 4.0% | 74.0% |
| brightness_1.3 | Initial | 03 | 50 / 0 | 23.14 / 51.13 | 6.35 / 19.07 | 4.0% | 54.0% |
| brightness_1.3 | Initial | 05 | 50 / 0 | 19.90 / 46.90 | 6.68 / 14.05 | 6.0% | 56.0% |
| brightness_1.3 | C_1e-3 | 03 | 50 / 0 | 22.43 / 53.04 | 6.94 / 16.77 | 4.0% | 52.0% |
| brightness_1.3 | C_1e-3 | 05 | 50 / 0 | 21.13 / 52.36 | 7.46 / 15.50 | 4.0% | 56.0% |
| brightness_1.3 | D_1e-3 | 03 | 50 / 0 | 22.00 / 55.79 | 6.75 / 18.30 | 4.0% | 52.0% |
| brightness_1.3 | D_1e-3 | 05 | 50 / 0 | 22.90 / 53.45 | 8.27 / 15.89 | 6.0% | 54.0% |
| contrast_0.7 | Initial | 03 | 50 / 0 | 18.31 / 38.08 | 4.79 / 11.00 | 4.0% | 64.0% |
| contrast_0.7 | Initial | 05 | 50 / 0 | 20.78 / 23.91 | 5.45 / 7.89 | 2.0% | 68.0% |
| contrast_0.7 | C_1e-3 | 03 | 50 / 0 | 17.70 / 34.10 | 5.28 / 9.88 | 2.0% | 66.0% |
| contrast_0.7 | C_1e-3 | 05 | 50 / 0 | 22.24 / 25.01 | 5.44 / 8.28 | 0.0% | 64.0% |
| contrast_0.7 | D_1e-3 | 03 | 50 / 0 | 15.81 / 36.24 | 4.77 / 10.49 | 2.0% | 70.0% |
| contrast_0.7 | D_1e-3 | 05 | 50 / 0 | 20.55 / 24.05 | 5.02 / 8.19 | 2.0% | 66.0% |
| contrast_1.3 | Initial | 03 | 50 / 0 | 11.32 / 25.44 | 3.47 / 7.52 | 20.0% | 78.0% |
| contrast_1.3 | Initial | 05 | 50 / 0 | 14.23 / 18.11 | 4.05 / 5.13 | 0.0% | 80.0% |
| contrast_1.3 | C_1e-3 | 03 | 50 / 0 | 11.27 / 25.07 | 2.95 / 7.27 | 24.0% | 80.0% |
| contrast_1.3 | C_1e-3 | 05 | 50 / 0 | 14.81 / 18.49 | 4.12 / 5.24 | 0.0% | 78.0% |
| contrast_1.3 | D_1e-3 | 03 | 50 / 0 | 11.83 / 26.31 | 3.24 / 7.81 | 16.0% | 72.0% |
| contrast_1.3 | D_1e-3 | 05 | 50 / 0 | 15.03 / 18.24 | 4.10 / 5.20 | 0.0% | 80.0% |
| channel_gain_warm | Initial | 03 | 50 / 0 | 9.75 / 16.60 | 2.81 / 5.58 | 6.0% | 86.0% |
| channel_gain_warm | Initial | 05 | 50 / 0 | 13.63 / 15.22 | 3.70 / 4.74 | 16.0% | 78.0% |
| channel_gain_warm | C_1e-3 | 03 | 50 / 0 | 9.71 / 16.98 | 2.93 / 5.78 | 6.0% | 84.0% |
| channel_gain_warm | C_1e-3 | 05 | 50 / 0 | 13.87 / 15.26 | 3.69 / 4.74 | 18.0% | 80.0% |
| channel_gain_warm | D_1e-3 | 03 | 50 / 0 | 10.16 / 14.83 | 3.08 / 4.90 | 4.0% | 86.0% |
| channel_gain_warm | D_1e-3 | 05 | 50 / 0 | 13.61 / 16.00 | 3.76 / 5.30 | 16.0% | 78.0% |
| channel_gain_cool | Initial | 03 | 50 / 0 | 8.54 / 23.21 | 2.90 / 6.77 | 16.0% | 90.0% |
| channel_gain_cool | Initial | 05 | 50 / 0 | 12.01 / 13.18 | 3.27 / 4.13 | 12.0% | 96.0% |
| channel_gain_cool | C_1e-3 | 03 | 50 / 0 | 8.50 / 24.94 | 2.73 / 6.97 | 18.0% | 92.0% |
| channel_gain_cool | C_1e-3 | 05 | 50 / 0 | 12.38 / 13.19 | 3.43 / 4.12 | 8.0% | 98.0% |
| channel_gain_cool | D_1e-3 | 03 | 50 / 0 | 8.32 / 20.70 | 2.77 / 5.89 | 14.0% | 88.0% |
| channel_gain_cool | D_1e-3 | 05 | 50 / 0 | 12.23 / 13.24 | 3.47 / 4.18 | 8.0% | 98.0% |

## Original A–E scope

- The planned A method is official fixed PIL grayscale. The evaluated Initial here is the float RGB luma projection from the 15k checkpoint, so it is not an A result.
- B-R, B-G, B-B fixed-channel methods have no completed matched training/evaluation artifacts in this final comparison.
- C and D are represented by their validation-selected LR 1e-3 checkpoints. LR 1e-2 runs remain validation analyses and were not retested.
- E remains unavailable because its log-linear formula and normalization were never finalized. No missing method was trained or inferred for this step.
- Only one training seed and a 100-frame pilot per Test sequence are covered. Synthetic perturbations do not establish real day/night generalization.

## Final conclusion

- clean: 25cm/10° Initial 89.0%, C 90.0%, D 90.0%.
- brightness_0.7: 25cm/10° Initial 69.0%, C 70.0%, D 70.0%.
- brightness_1.3: 25cm/10° Initial 55.0%, C 54.0%, D 53.0%.
- contrast_0.7: 25cm/10° Initial 66.0%, C 65.0%, D 68.0%.
- contrast_1.3: 25cm/10° Initial 79.0%, C 79.0%, D 76.0%.
- channel_gain_warm: 25cm/10° Initial 82.0%, C 82.0%, D 82.0%.
- channel_gain_cool: 25cm/10° Initial 93.0%, C 95.0%, D 93.0%.

On clean Test frames, C and D each exceed Initial by 1 percentage point at 25cm/10°, while both have lower 5cm/5° accuracy. Perturbed results are mixed: both methods regress under brightness 1.3, and neither improves 25cm/10° accuracy across all six perturbations. These small pilot differences do not establish a general robustness gain.

All observed improvements and regressions are reported as measured. This held-out pilot closes the project’s inference experiments; no Test-driven model selection was performed.
