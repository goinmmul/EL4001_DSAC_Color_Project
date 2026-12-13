# STEP 35.1 — Method E Resumption and Validation

**Status: COMPLETE, post-Test validation supplement.** The original STEP 35 HOLD record is preserved at [training_audit.json](training_audit.json); this resumption has separate [preflight](step35_1/preflight_audit.json), [training audit](step35_1/training_audit.json), [checkpoint sidecar](step35_1/checkpoint_00000100.pt.sha256), [inference config](step35_1/evaluation_run_config.json), and [result JSON](step35_1/loglinear_comparison.json). No Test data were accessed. STEP 31 selection and results were not changed.

## Fixed method and provenance

- Method E uses `F=Σ softmax(logits)_c log(I_c+1/255)` and `gray_E=clip(mu_D+(F−mu_E)σ_D/σ_E,0,1)` followed by `(gray_E−0.4)/0.25`. The same initial weights as D do not produce the same initial image. Calibration uses all pixels of 3,400 training images only and was reused unchanged. See [config](evaluation_config.json) and [calibration](calibration_stats.json).
- [Clement et al., Section III-B](https://arxiv.org/html/1904.01080v5) motivate weighted log responses; their image-pair rescaling and matchability training differ from this single-image DSAC* adaptation. This is not a reproduction of their full method.
- Locked config SHA256 `7101fe9693f3a3e2962dae0fc3d2a2f59a7a259d0cbb12701972f02aadce8199`; calibration SHA256 `c7c14a930695c4cf6c5bd5df3f50535da77fbb6e38b843092e137c67edf9ebfc`; initial checkpoint SHA256 `4c5ea7362ccf554a50a5e81cf8a8bd349a5b2ee67de342c980f9d3063ddaa23c`; E checkpoint SHA256 `4dce375c312664caa00ce1b7292bfaa7152c43602f36374b2e37208de530a142`; manifest SHA256 `3b8addb5cbf97b45b3a38b74aa14bf69c799a88248dac54f3886b34474a6e8d2`.
- Corrected integrity check requires matching dtype and exact tensor equality after moving the actual CNN state to the reference device. Full preflight reran and passed before training. The original HOLD attempt had 0 updates; this separate run completed the single fixed 100-update E setting.

## Training integrity

- Adam LR 1e-3, seed 17, 100 updates, native DSAC* pose loss, frozen CNN, same 100 training image names and order as STEP26 D. CNN state entries changed: **0**. NaN/Inf count: **0**.
- RGB weights: `(0.299, 0.587, 0.114)` → `(0.29211, 0.590682, 0.117208)`; L1 change `0.013780`. First/last training loss `52.5351` / `11.4397`; gradient norm min/mean/max `0.813532` / `12.954540` / `71.576866`. GT-pose validation objective at update 100: `87.4294`. This validation scalar is not the native D/E pose training loss.
- New inference: E0 clean 200, E clean 200, E under six fixed perturbations 1,200 = **1,600**. Existing A/B/Initial/C/D clean and D photometric rows were hash-verified and reused.

## A–E clean validation

Same 200 frames, 50 each from Chess sequences 01/02/04/06. Medians/means use valid poses only; failures count as misses in both accuracies. A is official PIL grayscale; Initial is continuous float luma.

| Method | Valid / failed | T median / mean (cm) | R median / mean (°) | 5cm/5° | 25cm/10° |
|---|---:|---:|---:|---:|---:|
| A | 200 / 0 | 13.28 / 22.23 | 3.54 / 8.29 | 3.0% | 71.0% |
| B-R | 200 / 0 | 14.80 / 27.99 | 3.72 / 10.48 | 7.5% | 59.0% |
| B-G | 200 / 0 | 15.56 / 25.61 | 4.24 / 9.15 | 0.5% | 66.0% |
| B-B | 200 / 0 | 18.63 / 41.06 | 4.48 / 12.15 | 2.0% | 56.0% |
| Initial | 200 / 0 | 13.53 / 22.44 | 3.60 / 8.27 | 3.5% | 68.0% |
| C | 200 / 0 | 13.49 / 22.44 | 3.58 / 8.33 | 3.0% | 70.0% |
| D | 200 / 0 | 13.58 / 23.04 | 3.57 / 8.41 | 2.5% | 68.5% |
| E0 | 200 / 0 | 20.87 / 39.25 | 4.61 / 13.31 | 1.0% | 55.0% |
| E | 200 / 0 | 21.93 / 37.72 | 4.67 / 12.73 | 0.5% | 54.5% |

## D versus E under fixed photometric conditions

Absolute perturbed accuracy is separate from the drop relative to each model’s own clean accuracy. Positive drops mean degradation. Full median/mean errors, failure rates, sequence summaries and frame-level pairs are in [loglinear_comparison.json](step35_1/loglinear_comparison.json).

| Condition | D 5cm/5° | E 5cm/5° | D 25cm/10° | E 25cm/10° | D / E clean-relative 25cm/10° drop (pp) |
|---|---:|---:|---:|---:|---:|
| brightness_0.7 | 1.5% | 0.5% | 56.0% | 25.0% | +12.5 / +29.5 |
| brightness_1.3 | 6.0% | 1.5% | 50.0% | 44.5% | +18.5 / +10.0 |
| contrast_0.7 | 1.0% | 0.0% | 60.0% | 25.0% | +8.5 / +29.5 |
| contrast_1.3 | 1.5% | 0.0% | 58.0% | 37.0% | +10.5 / +17.5 |
| channel_gain_warm | 4.5% | 0.5% | 66.5% | 55.5% | +2.0 / -1.0 |
| channel_gain_cool | 2.0% | 2.0% | 70.0% | 62.5% | -1.5 / -8.0 |

### Sequence-level D/E 25cm/10° accuracy

| Condition | Model | Seq 01 | Seq 02 | Seq 04 | Seq 06 |
|---|---|---:|---:|---:|---:|
| clean | D | 100.0% | 100.0% | 56.0% | 18.0% |
| clean | E0 | 90.0% | 100.0% | 28.0% | 2.0% |
| clean | E | 90.0% | 100.0% | 26.0% | 2.0% |
| brightness_0.7 | D | 60.0% | 74.0% | 64.0% | 26.0% |
| brightness_0.7 | E | 18.0% | 38.0% | 42.0% | 2.0% |
| brightness_1.3 | D | 94.0% | 100.0% | 6.0% | 0.0% |
| brightness_1.3 | E | 80.0% | 96.0% | 2.0% | 0.0% |
| contrast_0.7 | D | 94.0% | 96.0% | 50.0% | 0.0% |
| contrast_0.7 | E | 50.0% | 46.0% | 4.0% | 0.0% |
| contrast_1.3 | D | 100.0% | 92.0% | 28.0% | 12.0% |
| contrast_1.3 | E | 52.0% | 68.0% | 26.0% | 2.0% |
| channel_gain_warm | D | 100.0% | 100.0% | 52.0% | 14.0% |
| channel_gain_warm | E | 94.0% | 100.0% | 28.0% | 0.0% |
| channel_gain_cool | D | 100.0% | 100.0% | 64.0% | 16.0% |
| channel_gain_cool | E | 94.0% | 100.0% | 52.0% | 4.0% |

Six-condition mean 5cm/5° accuracy: D `2.750%`, E `0.750%`. Six-condition mean 25cm/10° accuracy: D `60.083%`, E `41.583%`.

## Paired comparisons

D→E means E minus D on the same image and condition. E0→E means trained E minus its own untrained log-linear start on clean images.

| Pair | Both valid | Mean ΔT (cm) | Mean ΔR (°) | 5cm/5° Δ (pp) | 25cm/10° Δ (pp) |
|---|---:|---:|---:|---:|---:|
| E0→E clean | 200 | -1.53 | -0.58 | -0.5 | -0.5 |
| D→E clean | 200 | 14.68 | 4.32 | -2.0 | -14.0 |
| D→E brightness_0.7 | 200 | 18.99 | 4.97 | -1.0 | -31.0 |
| D→E brightness_1.3 | 200 | 9.40 | 2.16 | -4.5 | -5.5 |
| D→E contrast_0.7 | 200 | 43.42 | 10.41 | -1.0 | -35.0 |
| D→E contrast_1.3 | 200 | 18.70 | 5.68 | -1.5 | -21.0 |
| D→E channel_gain_warm | 200 | 16.94 | 4.45 | -4.0 | -11.0 |
| D→E channel_gain_cool | 200 | 14.15 | 3.61 | +0.0 | -7.5 |

## RQ1-2 conclusion and limits

- Under the same pose-level supervision and fixed 100-update budget, D clean 25cm/10° is `68.5%` and E is `54.5%`; E0 is `55.0%`. These are descriptive results for the one frozen CNN and seed.
- The initial D and E input distributions and per-image values differ despite equal initial weights. E0→E isolates weight training within the log-linear transform on clean validation; D→E also changes the transform and its fixed calibration. Neither paired association proves a general causal advantage of log-linear processing.
- E0 was evaluated on clean frames only, so D/E photometric differences cannot be attributed to E weight learning alone. The six perturbations are synthetic, and the validation frames come from one Chess scene and temporally related training sequences. No Test inference, new hyperparameter search or further model training was performed.

**STEP 35.1 complete; STEP 31 Test record unchanged.**
