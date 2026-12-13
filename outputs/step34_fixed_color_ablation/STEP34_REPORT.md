# STEP 34 — Fixed Color Representation Ablation

**Status:** Post hoc validation supplement after the final independent Test evaluation. No training, LR changes, Test inference, or photometric perturbation were performed. Existing C/D selection and Test findings are unchanged.

## Protocol and integrity

- Clean 200-frame locked validation set: 50 images each from official Chess training sequences 01, 02, 04, and 06. Seed 17 was reset for each new B method; the fresh native DSAC* worker uses its fixed default RNG seed. The solver uses 64 hypotheses, a 10 px inlier threshold, 100 px maximum reprojection error, and 8 refinements.
- Initial 15k CNN checkpoint SHA256: `4c5ea7362ccf554a50a5e81cf8a8bd349a5b2ee67de342c980f9d3063ddaa23c`. Manifest SHA256: `3b8addb5cbf97b45b3a38b74aa14bf69c799a88248dac54f3886b34474a6e8d2`. Exact input rules and source hashes: [evaluation_config.json](evaluation_config.json).
- Reused A from `outputs/chess_initialization_20000/pose_15000.json` after checking the 15k step, manifest hash, checkpoint sidecar, all 200 ordered frame IDs, and stored aggregates. Reused Initial/C/D LR 1e-3 from `outputs/step29_final_lr_analysis/pose_comparison.json` after checking the same manifest and initial checkpoint hashes, C/D checkpoint sidecars, and all rows. The older A file has no explicit Python seed field; reuse is justified by the same clean unaugmented loader and fresh worker with fixed native RNG. Source SHA256 values are in the config and result JSON.
- New pose inferences: B-R 200, B-G 200, B-B 200; **600 total**, within the 800 limit. All seven rows per image are paired by filename.

## Input definitions

- A uses the unmodified upstream `CamLocDataset(mode=0, augment=False)` path: image read → PIL conversion → resize to height 480 → PIL grayscale → tensor → `(x−0.4)/0.25`. This includes 8-bit grayscale quantization.
- B-R/B-G/B-B read the same image into float RGB `[0,1]`, resize to height 480, select exactly one channel, then apply `(x−0.4)/0.25`. The CNN is the same frozen 15k checkpoint for every method.
- Initial applies continuous float luma weights `(0.299, 0.587, 0.114)` to the resized RGB and then normalizes. C and D use their learned projections with the same frozen CNN. A is not relabeled as Initial.
- A versus Initial normalized input absolute difference: mean across all 200 frame means **0.003887**, maximum across all pixels/frames **0.007843**. Per-frame values: [fixed_color_comparison.json](fixed_color_comparison.json).

## Overall pose comparison

Translation and rotation mean/median use **valid poses only**. Accuracy uses all 200 frames; failures count as misses. “Valid” means a finite near-rigid pose with at least four estimated-pose inliers, not accurate localization.

| Method | Valid / failure | Translation median / mean (cm) | Rotation median / mean (°) | 5cm/5° | 25cm/10° |
|---|---:|---:|---:|---:|---:|
| A | 200 / 0 | 13.28 / 22.23 | 3.54 / 8.29 | 3.0% | 71.0% |
| B-R | 200 / 0 | 14.80 / 27.99 | 3.72 / 10.48 | 7.5% | 59.0% |
| B-G | 200 / 0 | 15.56 / 25.61 | 4.24 / 9.15 | 0.5% | 66.0% |
| B-B | 200 / 0 | 18.63 / 41.06 | 4.48 / 12.15 | 2.0% | 56.0% |
| Initial | 200 / 0 | 13.53 / 22.44 | 3.60 / 8.27 | 3.5% | 68.0% |
| C | 200 / 0 | 13.49 / 22.44 | 3.58 / 8.33 | 3.0% | 70.0% |
| D | 200 / 0 | 13.58 / 23.04 | 3.57 / 8.41 | 2.5% | 68.5% |

## Sequence results

### Sequence 01

| Method | Valid / failure | Translation median / mean (cm) | Rotation median / mean (°) | 5cm/5° | 25cm/10° |
|---|---:|---:|---:|---:|---:|
| A | 50 / 0 | 6.87 / 7.33 | 1.35 / 1.45 | 6.0% | 100.0% |
| B-R | 50 / 0 | 8.17 / 9.09 | 1.33 / 1.41 | 14.0% | 100.0% |
| B-G | 50 / 0 | 8.91 / 10.34 | 1.91 / 2.11 | 0.0% | 98.0% |
| B-B | 50 / 0 | 7.79 / 8.62 | 1.84 / 1.96 | 8.0% | 100.0% |
| Initial | 50 / 0 | 6.82 / 7.26 | 1.38 / 1.46 | 6.0% | 100.0% |
| C | 50 / 0 | 6.81 / 7.26 | 1.34 / 1.45 | 6.0% | 100.0% |
| D | 50 / 0 | 6.80 / 7.16 | 1.36 / 1.43 | 4.0% | 100.0% |

### Sequence 02

| Method | Valid / failure | Translation median / mean (cm) | Rotation median / mean (°) | 5cm/5° | 25cm/10° |
|---|---:|---:|---:|---:|---:|
| A | 50 / 0 | 12.51 / 12.45 | 3.09 / 3.11 | 0.0% | 100.0% |
| B-R | 50 / 0 | 8.38 / 8.57 | 2.75 / 2.67 | 16.0% | 100.0% |
| B-G | 50 / 0 | 12.63 / 12.71 | 3.47 / 3.53 | 0.0% | 100.0% |
| B-B | 50 / 0 | 13.96 / 14.94 | 3.54 / 3.66 | 0.0% | 98.0% |
| Initial | 50 / 0 | 12.43 / 12.51 | 3.10 / 3.11 | 0.0% | 100.0% |
| C | 50 / 0 | 12.56 / 12.54 | 3.08 / 3.11 | 0.0% | 100.0% |
| D | 50 / 0 | 12.46 / 12.39 | 3.06 / 3.08 | 0.0% | 100.0% |

### Sequence 04

| Method | Valid / failure | Translation median / mean (cm) | Rotation median / mean (°) | 5cm/5° | 25cm/10° |
|---|---:|---:|---:|---:|---:|
| A | 50 / 0 | 18.74 / 22.57 | 8.39 / 9.44 | 6.0% | 60.0% |
| B-R | 50 / 0 | 35.00 / 42.11 | 13.72 / 16.85 | 0.0% | 28.0% |
| B-G | 50 / 0 | 22.80 / 24.08 | 8.20 / 9.31 | 2.0% | 56.0% |
| B-B | 50 / 0 | 33.76 / 42.72 | 12.92 / 14.34 | 0.0% | 26.0% |
| Initial | 50 / 0 | 21.87 / 23.33 | 8.51 / 9.67 | 8.0% | 56.0% |
| C | 50 / 0 | 21.68 / 23.85 | 8.50 / 9.67 | 6.0% | 60.0% |
| D | 50 / 0 | 21.42 / 23.81 | 8.61 / 9.64 | 6.0% | 56.0% |

### Sequence 06

| Method | Valid / failure | Translation median / mean (cm) | Rotation median / mean (°) | 5cm/5° | 25cm/10° |
|---|---:|---:|---:|---:|---:|
| A | 50 / 0 | 36.76 / 46.59 | 16.14 / 19.17 | 0.0% | 24.0% |
| B-R | 50 / 0 | 45.23 / 52.20 | 17.89 / 21.00 | 0.0% | 8.0% |
| B-G | 50 / 0 | 42.40 / 55.29 | 18.07 / 21.65 | 0.0% | 10.0% |
| B-B | 50 / 0 | 82.82 / 97.98 | 26.13 / 28.64 | 0.0% | 0.0% |
| Initial | 50 / 0 | 39.14 / 46.64 | 16.50 / 18.82 | 0.0% | 16.0% |
| C | 50 / 0 | 39.28 / 46.13 | 16.68 / 19.09 | 0.0% | 20.0% |
| D | 50 / 0 | 39.47 / 48.82 | 16.58 / 19.49 | 0.0% | 18.0% |

## Paired comparisons

Deltas below are method minus Initial on the **same image**. Negative translation delta is better; positive accuracy delta is better. Failure rows are excluded from mean translation delta but counted as misses in accuracy. Frame-level paired deltas are in [fixed_color_comparison.json](fixed_color_comparison.json).

| Method | Both valid | Mean / median Δ translation (cm) | Mean Δ rotation (°) | 5cm/5° Δ (pp) | 25cm/10° Δ (pp) |
|---|---:|---:|---:|---:|---:|
| A | 200 | -0.20 / -0.04 | 0.03 | -0.5 | +3.0 |
| B-R | 200 | 5.56 / -0.11 | 2.22 | +4.0 | -9.0 |
| B-G | 200 | 3.17 / 1.51 | 0.89 | -3.0 | -2.0 |
| B-B | 200 | 18.63 / 3.95 | 3.89 | -1.5 | -12.0 |
| C | 200 | 0.01 / 0.01 | 0.07 | -0.5 | +2.0 |
| D | 200 | 0.61 / -0.02 | 0.14 | -1.0 | +0.5 |

B versus official A on the same images (B minus A):

| Method | Both valid | Mean Δ translation (cm) | 5cm/5° Δ (pp) | 25cm/10° Δ (pp) |
|---|---:|---:|---:|---:|
| B-R | 200 | 5.76 | +4.5 | -12.0 |
| B-G | 200 | 3.37 | -2.5 | -5.0 |
| B-B | 200 | 18.83 | -1.0 | -15.0 |

## Interpretation and RQ1-1

- Among the three single-channel substitutions on this exact checkpoint and split, **B-G** has the highest 25cm/10° accuracy and **B-R** has the highest 5cm/5° accuracy (ties resolved by method order for display). These are descriptive rankings under a frozen CNN; they do not identify a generally optimal color channel.
- Pose validity and accurate localization are distinct. A method may produce a valid rigid pose while missing either accuracy threshold. The table reports both.
- A and Initial differ because PIL grayscale quantizes the resized image while Initial uses continuous float luma. Their input difference and paired pose differences quantify the observed effect under this setup; they are separate baselines.
- C and D were trained as projection-only pilots, while A and B are fixed representations. Their comparison describes outcomes for this one seed and 200-frame validation set; it does not isolate all possible training effects.
- **Limited answer to RQ1-1:** a single RGB channel can be fed through the existing CNN and yield the measured pose validity and accuracy above. Because this CNN was trained with grayscale input and never retrained for each channel, these outcomes do not establish channel-wise information sufficiency or performance of separately trained single-channel models.

## Limits

- This is a post hoc supplement after the completed Test study. It is clean validation only, one Chess scene, one initial CNN and one seed. No Test result was revisited or used for any new selection.
- The legacy A pose result did not record an explicit Python seed field. The native solver uses a fixed seed in a fresh process for each image; the report records the reuse condition instead of claiming a newly seeded A run.
- Correlated frames within sequences and fixed-checkpoint channel substitution limit generalization. Small paired differences should not be read as causal evidence.

**STEP 34 complete — supplemental validation evidence.**
