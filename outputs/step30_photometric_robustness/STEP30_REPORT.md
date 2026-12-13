# STEP 30 — Final Photometric Robustness Evaluation

## Fixed setup

- These six perturbations were newly precommitted for STEP 30 after confirming that the prior plan did not record severity values. No condition was changed after results were observed.
- Configuration SHA256: `4bdf752e7e9740c52d9859a4f3d82a6dfcb6a01f48a1e1aef8cfe79822f4ae8d`. Clean source SHA256: `5245ea423773c85c8581a718ecc3ab63b74219c2359df8684363c44cb110bba7`.
- Validation only: the same 200 frames (50 each from sequences 01, 02, 04, 06), seed 17, one repeat, and the same DSAC* pose configuration as STEP 29.
- Clean rows are reused from STEP 29; six conditions × five models × 200 frames = 6,000 new pose inferences.
- RGB float [0,1] perturbation occurs before RGB Projection and DSAC normalization. Conditions are applied independently, then clipped to [0,1].
- Brightness factors: 0.7 and 1.3, multiplied into RGB. Contrast factors: 0.7 and 1.3 around 0.5. Channel gain warm: [1.2,1.0,0.8]; cool: [0.8,1.0,1.2].

## Absolute pose performance

Medians and means use valid poses only. Accuracy denominators include failures. Translation is cm; rotation is degrees.

| Condition | Model | Valid / failed | T median / mean | R median / mean | 5cm/5° | 25cm/10° |
|---|---|---:|---:|---:|---:|---:|
| clean | Initial | 200 / 0 | 13.53 / 22.44 | 3.60 / 8.27 | 3.5% | 68.0% |
| clean | C_1e-3 | 200 / 0 | 13.49 / 22.44 | 3.58 / 8.33 | 3.0% | 70.0% |
| clean | C_1e-2 | 200 / 0 | 13.39 / 22.69 | 3.51 / 8.50 | 3.5% | 67.0% |
| clean | D_1e-3 | 200 / 0 | 13.58 / 23.04 | 3.57 / 8.41 | 2.5% | 68.5% |
| clean | D_1e-2 | 200 / 0 | 13.91 / 23.43 | 3.75 / 8.65 | 2.5% | 69.5% |
| brightness_0.7 | Initial | 200 / 0 | 23.36 / 43.16 | 5.87 / 13.86 | 1.0% | 57.0% |
| brightness_0.7 | C_1e-3 | 200 / 0 | 23.69 / 41.99 | 5.98 / 13.43 | 1.5% | 57.5% |
| brightness_0.7 | C_1e-2 | 200 / 0 | 23.97 / 43.26 | 6.07 / 12.73 | 1.0% | 53.0% |
| brightness_0.7 | D_1e-3 | 200 / 0 | 23.57 / 45.84 | 6.00 / 14.81 | 1.5% | 56.0% |
| brightness_0.7 | D_1e-2 | 200 / 0 | 23.78 / 44.24 | 6.08 / 13.98 | 1.0% | 53.0% |
| brightness_1.3 | Initial | 200 / 0 | 30.33 / 77.37 | 6.90 / 25.57 | 5.5% | 49.5% |
| brightness_1.3 | C_1e-3 | 200 / 0 | 25.93 / 74.93 | 7.19 / 25.41 | 5.0% | 49.0% |
| brightness_1.3 | C_1e-2 | 200 / 0 | 35.07 / 77.12 | 5.84 / 24.65 | 4.5% | 49.0% |
| brightness_1.3 | D_1e-3 | 200 / 0 | 24.78 / 78.40 | 6.96 / 26.53 | 6.0% | 50.0% |
| brightness_1.3 | D_1e-2 | 200 / 0 | 33.17 / 71.13 | 6.94 / 24.44 | 5.5% | 48.0% |
| contrast_0.7 | Initial | 200 / 0 | 19.97 / 56.04 | 4.77 / 14.65 | 1.0% | 59.5% |
| contrast_0.7 | C_1e-3 | 200 / 0 | 20.09 / 54.96 | 4.83 / 14.84 | 0.5% | 59.0% |
| contrast_0.7 | C_1e-2 | 200 / 0 | 20.80 / 59.07 | 5.09 / 16.12 | 0.5% | 56.5% |
| contrast_0.7 | D_1e-3 | 200 / 0 | 19.68 / 56.64 | 4.85 / 14.83 | 1.0% | 60.0% |
| contrast_0.7 | D_1e-2 | 200 / 0 | 19.76 / 52.90 | 4.66 / 13.74 | 0.5% | 60.5% |
| contrast_1.3 | Initial | 200 / 0 | 20.13 / 35.21 | 5.77 / 11.66 | 1.5% | 56.0% |
| contrast_1.3 | C_1e-3 | 200 / 0 | 20.89 / 34.68 | 5.61 / 11.31 | 2.0% | 56.5% |
| contrast_1.3 | C_1e-2 | 200 / 0 | 19.32 / 30.56 | 5.07 / 10.15 | 1.5% | 58.0% |
| contrast_1.3 | D_1e-3 | 200 / 0 | 19.30 / 33.24 | 5.14 / 10.69 | 1.5% | 58.0% |
| contrast_1.3 | D_1e-2 | 200 / 0 | 20.77 / 33.57 | 6.29 / 11.17 | 1.5% | 56.0% |
| channel_gain_warm | Initial | 200 / 0 | 13.67 / 23.09 | 3.35 / 8.61 | 4.5% | 65.5% |
| channel_gain_warm | C_1e-3 | 200 / 0 | 13.54 / 24.11 | 3.33 / 8.95 | 5.5% | 66.5% |
| channel_gain_warm | C_1e-2 | 200 / 0 | 12.87 / 22.70 | 3.36 / 8.50 | 5.0% | 65.5% |
| channel_gain_warm | D_1e-3 | 200 / 0 | 13.27 / 23.30 | 3.40 / 8.67 | 4.5% | 66.5% |
| channel_gain_warm | D_1e-2 | 200 / 0 | 13.06 / 23.99 | 3.25 / 8.82 | 5.0% | 66.0% |
| channel_gain_cool | Initial | 200 / 0 | 13.62 / 23.22 | 3.59 / 7.95 | 3.0% | 70.5% |
| channel_gain_cool | C_1e-3 | 200 / 0 | 13.53 / 22.97 | 3.66 / 8.13 | 3.0% | 71.5% |
| channel_gain_cool | C_1e-2 | 200 / 0 | 13.08 / 22.08 | 3.57 / 7.70 | 2.5% | 71.5% |
| channel_gain_cool | D_1e-3 | 200 / 0 | 13.49 / 24.27 | 3.56 / 8.31 | 2.0% | 70.0% |
| channel_gain_cool | D_1e-2 | 200 / 0 | 13.66 / 23.73 | 3.59 / 8.15 | 2.5% | 69.5% |

## Clean-relative degradation

Positive error deltas and positive accuracy drops indicate worse performance. These are aggregate differences; per-frame paired deltas are in JSON.

| Condition | Model | ΔT median / mean (cm) | ΔR median / mean (°) | 5cm/5° drop (pp) | 25cm/10° drop (pp) | Failure rise (pp) |
|---|---|---:|---:|---:|---:|---:|
| brightness_0.7 | Initial | 9.83 / 20.73 | 2.27 / 5.59 | +2.5 | +11.0 | +0.0 |
| brightness_0.7 | C_1e-3 | 10.20 / 19.55 | 2.40 / 5.09 | +1.5 | +12.5 | +0.0 |
| brightness_0.7 | C_1e-2 | 10.57 / 20.57 | 2.56 / 4.23 | +2.5 | +14.0 | +0.0 |
| brightness_0.7 | D_1e-3 | 9.99 / 22.79 | 2.43 / 6.40 | +1.0 | +12.5 | +0.0 |
| brightness_0.7 | D_1e-2 | 9.87 / 20.81 | 2.33 / 5.33 | +1.5 | +16.5 | +0.0 |
| brightness_1.3 | Initial | 16.80 / 54.93 | 3.30 / 17.30 | -2.0 | +18.5 | +0.0 |
| brightness_1.3 | C_1e-3 | 12.44 / 52.49 | 3.61 / 17.08 | -2.0 | +21.0 | +0.0 |
| brightness_1.3 | C_1e-2 | 21.67 / 54.43 | 2.34 / 16.15 | -1.0 | +18.0 | +0.0 |
| brightness_1.3 | D_1e-3 | 11.21 / 55.36 | 3.40 / 18.12 | -3.5 | +18.5 | +0.0 |
| brightness_1.3 | D_1e-2 | 19.26 / 47.70 | 3.20 / 15.80 | -3.0 | +21.5 | +0.0 |
| contrast_0.7 | Initial | 6.44 / 33.60 | 1.18 / 6.39 | +2.5 | +8.5 | +0.0 |
| contrast_0.7 | C_1e-3 | 6.60 / 32.52 | 1.25 / 6.50 | +2.5 | +11.0 | +0.0 |
| contrast_0.7 | C_1e-2 | 7.41 / 36.38 | 1.58 / 7.62 | +3.0 | +10.5 | +0.0 |
| contrast_0.7 | D_1e-3 | 6.11 / 33.59 | 1.28 / 6.42 | +1.5 | +8.5 | +0.0 |
| contrast_0.7 | D_1e-2 | 5.85 / 29.47 | 0.91 / 5.10 | +2.0 | +9.0 | +0.0 |
| contrast_1.3 | Initial | 6.60 / 12.77 | 2.17 / 3.39 | +2.0 | +12.0 | +0.0 |
| contrast_1.3 | C_1e-3 | 7.39 / 12.24 | 2.03 / 2.98 | +1.0 | +13.5 | +0.0 |
| contrast_1.3 | C_1e-2 | 5.93 / 7.87 | 1.56 / 1.65 | +2.0 | +9.0 | +0.0 |
| contrast_1.3 | D_1e-3 | 5.73 / 10.19 | 1.57 / 2.29 | +1.0 | +10.5 | +0.0 |
| contrast_1.3 | D_1e-2 | 6.85 / 10.14 | 2.54 / 2.53 | +1.0 | +13.5 | +0.0 |
| channel_gain_warm | Initial | 0.13 / 0.65 | -0.25 / 0.34 | -1.0 | +2.5 | +0.0 |
| channel_gain_warm | C_1e-3 | 0.04 / 1.67 | -0.25 / 0.62 | -2.5 | +3.5 | +0.0 |
| channel_gain_warm | C_1e-2 | -0.52 / 0.01 | -0.15 / 0.00 | -1.5 | +1.5 | +0.0 |
| channel_gain_warm | D_1e-3 | -0.30 / 0.25 | -0.17 / 0.26 | -2.0 | +2.0 | +0.0 |
| channel_gain_warm | D_1e-2 | -0.85 / 0.56 | -0.49 / 0.17 | -2.5 | +3.5 | +0.0 |
| channel_gain_cool | Initial | 0.09 / 0.79 | -0.01 / -0.31 | +0.5 | -2.5 | +0.0 |
| channel_gain_cool | C_1e-3 | 0.04 / 0.53 | 0.08 / -0.20 | +0.0 | -1.5 | +0.0 |
| channel_gain_cool | C_1e-2 | -0.32 / -0.61 | 0.06 / -0.80 | +1.0 | -4.5 | +0.0 |
| channel_gain_cool | D_1e-3 | -0.09 / 1.23 | -0.01 / -0.10 | +0.5 | -1.5 | +0.0 |
| channel_gain_cool | D_1e-2 | -0.25 / 0.30 | -0.15 / -0.50 | +0.0 | +0.0 | +0.0 |

## Paired comparisons and sequence effects

Paired mean ΔT below compares a model with Initial **under the same perturbation**; negative means the model has lower translation error. Gain/loss counts compare clean with perturbed 5cm/5° success on the same frame.

| Condition | Model | Perturbed 25cm/10° vs Initial (pp) | Paired mean ΔT vs Initial (cm) | Clean success gained / lost |
|---|---|---:|---:|---:|
| brightness_0.7 | C_1e-3 | +0.5 | -1.17 | 3 / 6 |
| brightness_0.7 | C_1e-2 | -4.0 | 0.10 | 2 / 7 |
| brightness_0.7 | D_1e-3 | -1.0 | 2.67 | 3 / 5 |
| brightness_0.7 | D_1e-2 | -4.0 | 1.07 | 2 / 5 |
| brightness_1.3 | C_1e-3 | -0.5 | -2.44 | 9 / 5 |
| brightness_1.3 | C_1e-2 | -0.5 | -0.25 | 7 / 5 |
| brightness_1.3 | D_1e-3 | +0.5 | 1.03 | 11 / 4 |
| brightness_1.3 | D_1e-2 | -1.5 | -6.24 | 10 / 4 |
| contrast_0.7 | C_1e-3 | -0.5 | -1.08 | 1 / 6 |
| contrast_0.7 | C_1e-2 | -3.0 | 3.04 | 1 / 7 |
| contrast_0.7 | D_1e-3 | +0.5 | 0.60 | 2 / 5 |
| contrast_0.7 | D_1e-2 | +1.0 | -3.14 | 1 / 5 |
| contrast_1.3 | C_1e-3 | +0.5 | -0.53 | 2 / 4 |
| contrast_1.3 | C_1e-2 | +2.0 | -4.65 | 2 / 6 |
| contrast_1.3 | D_1e-3 | +2.0 | -1.97 | 2 / 4 |
| contrast_1.3 | D_1e-2 | +0.0 | -1.64 | 2 / 4 |
| channel_gain_warm | C_1e-3 | +1.0 | 1.02 | 8 / 3 |
| channel_gain_warm | C_1e-2 | +0.0 | -0.39 | 6 / 3 |
| channel_gain_warm | D_1e-3 | +1.0 | 0.21 | 7 / 3 |
| channel_gain_warm | D_1e-2 | +0.5 | 0.90 | 8 / 3 |
| channel_gain_cool | C_1e-3 | +1.0 | -0.25 | 5 / 5 |
| channel_gain_cool | C_1e-2 | +1.0 | -1.15 | 5 / 7 |
| channel_gain_cool | D_1e-3 | -0.5 | 1.05 | 4 / 5 |
| channel_gain_cool | D_1e-2 | -1.0 | 0.51 | 4 / 4 |

### Sequence-level results

The table gives 25cm/10° accuracy; all sequence-level median/mean errors, valid/failure rates, and paired frame records are in `robustness_comparison.json`.

| Condition | Model | Seq 01 | Seq 02 | Seq 04 | Seq 06 |
|---|---|---:|---:|---:|---:|
| brightness_0.7 | Initial | 60.0% | 76.0% | 68.0% | 24.0% |
| brightness_0.7 | C_1e-3 | 62.0% | 80.0% | 64.0% | 24.0% |
| brightness_0.7 | C_1e-2 | 58.0% | 74.0% | 60.0% | 20.0% |
| brightness_0.7 | D_1e-3 | 60.0% | 74.0% | 64.0% | 26.0% |
| brightness_0.7 | D_1e-2 | 58.0% | 76.0% | 60.0% | 18.0% |
| brightness_1.3 | Initial | 94.0% | 98.0% | 6.0% | 0.0% |
| brightness_1.3 | C_1e-3 | 92.0% | 98.0% | 6.0% | 0.0% |
| brightness_1.3 | C_1e-2 | 90.0% | 100.0% | 6.0% | 0.0% |
| brightness_1.3 | D_1e-3 | 94.0% | 100.0% | 6.0% | 0.0% |
| brightness_1.3 | D_1e-2 | 88.0% | 98.0% | 6.0% | 0.0% |
| contrast_0.7 | Initial | 96.0% | 96.0% | 46.0% | 0.0% |
| contrast_0.7 | C_1e-3 | 96.0% | 96.0% | 44.0% | 0.0% |
| contrast_0.7 | C_1e-2 | 92.0% | 94.0% | 40.0% | 0.0% |
| contrast_0.7 | D_1e-3 | 94.0% | 96.0% | 50.0% | 0.0% |
| contrast_0.7 | D_1e-2 | 98.0% | 98.0% | 46.0% | 0.0% |
| contrast_1.3 | Initial | 100.0% | 94.0% | 22.0% | 8.0% |
| contrast_1.3 | C_1e-3 | 100.0% | 92.0% | 24.0% | 10.0% |
| contrast_1.3 | C_1e-2 | 98.0% | 96.0% | 26.0% | 12.0% |
| contrast_1.3 | D_1e-3 | 100.0% | 92.0% | 28.0% | 12.0% |
| contrast_1.3 | D_1e-2 | 100.0% | 94.0% | 22.0% | 8.0% |
| channel_gain_warm | Initial | 100.0% | 100.0% | 46.0% | 16.0% |
| channel_gain_warm | C_1e-3 | 100.0% | 100.0% | 52.0% | 14.0% |
| channel_gain_warm | C_1e-2 | 100.0% | 100.0% | 48.0% | 14.0% |
| channel_gain_warm | D_1e-3 | 100.0% | 100.0% | 52.0% | 14.0% |
| channel_gain_warm | D_1e-2 | 100.0% | 100.0% | 56.0% | 8.0% |
| channel_gain_cool | Initial | 100.0% | 100.0% | 60.0% | 22.0% |
| channel_gain_cool | C_1e-3 | 100.0% | 100.0% | 64.0% | 22.0% |
| channel_gain_cool | C_1e-2 | 100.0% | 100.0% | 68.0% | 18.0% |
| channel_gain_cool | D_1e-3 | 100.0% | 100.0% | 64.0% | 16.0% |
| channel_gain_cool | D_1e-2 | 100.0% | 100.0% | 60.0% | 18.0% |

## Interpretation and decision

- brightness_0.7: Initial 25cm/10°=57.0%; models above Initial: C_1e-3.
- brightness_1.3: Initial 25cm/10°=49.5%; models above Initial: D_1e-3.
- contrast_0.7: Initial 25cm/10°=59.5%; models above Initial: D_1e-3, D_1e-2.
- contrast_1.3: Initial 25cm/10°=56.0%; models above Initial: C_1e-3, C_1e-2, D_1e-3.
- channel_gain_warm: Initial 25cm/10°=65.5%; models above Initial: C_1e-3, D_1e-3, D_1e-2.
- channel_gain_cool: Initial 25cm/10°=70.5%; models above Initial: C_1e-3, C_1e-2.

**HOLD:** No learned projection shows a consistent 25cm/10° absolute and clean-relative gain over Initial in all six conditions.
A gain confined to one perturbation is not interpreted as a general robustness improvement. These synthetic changes do not establish real day/night generalization. The study uses one training seed.
