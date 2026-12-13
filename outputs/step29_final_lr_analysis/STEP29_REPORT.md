# STEP 29 — Final LR Pose Evaluation & Mechanism Analysis

## Evaluation setup and integrity

- Validation only: manifest locked to sequences 01, 02, 04, 06; 50 frames each (200 total).
- STEP 27 Initial/C/D pose rows were reused after checking manifest and initial checkpoint hashes, C/D checkpoint SHA256 sidecars, 200 unique ordered frame names, and run configuration. Only STEP 28 C/D received new pose inference.
- Inference matches `ae_eval.evaluate`: clean images, one repeat, seed 17 reset per method, `chess_pose_eval.estimate` with the same DSAC* configuration and validity rules.
- All five scene-coordinate and GT-pose reprojection mechanism passes use the same validation frames; no test data or further training was used.
- STEP 27 source SHA256: `29946e457ed2625380c8dfb561d8b59a3c88ca78cf873d80d0f354283ce1688a`; manifest SHA256: `3b8addb5cbf97b45b3a38b74aa14bf69c799a88248dac54f3886b34474a6e8d2`.

## Pose results

Translation is cm; rotation is degrees. Medians and means below use valid estimates only. Both accuracy denominators include all 200 frames, with failures counted as misses.

| Model | Valid / failed | T median / mean | R median / mean | 5cm/5° | 25cm/10° |
|---|---:|---:|---:|---:|---:|
| Initial_STEP27 | 200 / 0 | 13.532 / 22.436 | 3.596 / 8.266 | 3.5% | 68.0% |
| C_1e-3_STEP27 | 200 / 0 | 13.493 / 22.444 | 3.578 / 8.332 | 3.0% | 70.0% |
| C_1e-2_STEP28 | 200 / 0 | 13.394 / 22.690 | 3.507 / 8.498 | 3.5% | 67.0% |
| D_1e-3_STEP27 | 200 / 0 | 13.576 / 23.044 | 3.566 / 8.409 | 2.5% | 68.5% |
| D_1e-2_STEP28 | 200 / 0 | 13.913 / 23.432 | 3.748 / 8.645 | 2.5% | 69.5% |

### By sequence

| Model | Seq | Valid / failed | T median / mean | R median / mean | 5cm/5° | 25cm/10° |
|---|---|---:|---:|---:|---:|---:|
| Initial_STEP27 | 01 | 50 / 0 | 6.815 / 7.261 | 1.376 / 1.462 | 6.0% | 100.0% |
| Initial_STEP27 | 02 | 50 / 0 | 12.428 / 12.509 | 3.101 / 3.114 | 0.0% | 100.0% |
| Initial_STEP27 | 04 | 50 / 0 | 21.874 / 23.333 | 8.512 / 9.666 | 8.0% | 56.0% |
| Initial_STEP27 | 06 | 50 / 0 | 39.143 / 46.643 | 16.502 / 18.822 | 0.0% | 16.0% |
| C_1e-3_STEP27 | 01 | 50 / 0 | 6.806 / 7.264 | 1.342 / 1.446 | 6.0% | 100.0% |
| C_1e-3_STEP27 | 02 | 50 / 0 | 12.563 / 12.538 | 3.082 / 3.114 | 0.0% | 100.0% |
| C_1e-3_STEP27 | 04 | 50 / 0 | 21.677 / 23.845 | 8.502 / 9.672 | 6.0% | 60.0% |
| C_1e-3_STEP27 | 06 | 50 / 0 | 39.277 / 46.128 | 16.677 / 19.095 | 0.0% | 20.0% |
| C_1e-2_STEP28 | 01 | 50 / 0 | 6.795 / 7.010 | 1.281 / 1.429 | 8.0% | 100.0% |
| C_1e-2_STEP28 | 02 | 50 / 0 | 12.446 / 12.485 | 3.065 / 3.064 | 0.0% | 100.0% |
| C_1e-2_STEP28 | 04 | 50 / 0 | 23.493 / 27.288 | 9.633 / 10.855 | 2.0% | 50.0% |
| C_1e-2_STEP28 | 06 | 50 / 0 | 36.528 / 43.976 | 16.056 / 18.646 | 4.0% | 18.0% |
| D_1e-3_STEP27 | 01 | 50 / 0 | 6.804 / 7.157 | 1.358 / 1.430 | 4.0% | 100.0% |
| D_1e-3_STEP27 | 02 | 50 / 0 | 12.458 / 12.394 | 3.058 / 3.076 | 0.0% | 100.0% |
| D_1e-3_STEP27 | 04 | 50 / 0 | 21.423 / 23.807 | 8.606 / 9.640 | 6.0% | 56.0% |
| D_1e-3_STEP27 | 06 | 50 / 0 | 39.466 / 48.816 | 16.581 / 19.488 | 0.0% | 18.0% |
| D_1e-2_STEP28 | 01 | 50 / 0 | 7.096 / 7.385 | 1.375 / 1.476 | 4.0% | 100.0% |
| D_1e-2_STEP28 | 02 | 50 / 0 | 12.540 / 12.619 | 3.171 / 3.143 | 0.0% | 100.0% |
| D_1e-2_STEP28 | 04 | 50 / 0 | 21.906 / 26.250 | 8.533 / 10.234 | 6.0% | 62.0% |
| D_1e-2_STEP28 | 06 | 50 / 0 | 40.390 / 47.473 | 17.941 / 19.728 | 0.0% | 16.0% |

## Paired LR comparison

Deltas below are LR 1e-2 minus LR 1e-3 on the same image; negative is better.

| Method | Both valid | T improved / worsened | R improved / worsened | Mean / median ΔT (cm) | Mean ΔR (°) |
|---|---:|---:|---:|---:|---:|
| C | 200 | 102 / 98 | 103 / 97 | 0.246 / -0.020 | 0.167 |
| D | 200 | 87 / 113 | 77 / 123 | 0.388 / 0.059 | 0.237 |

**C largest translation improvements:** `seq-06-frame-000408.color.png` (-135.50 cm, -47.71°), `seq-06-frame-000434.color.png` (-52.54 cm, -22.29°), `seq-06-frame-000431.color.png` (-40.74 cm, -14.99°).
**C largest translation regressions:** `seq-06-frame-000414.color.png` (+77.14 cm, +30.32°), `seq-04-frame-000449.color.png` (+67.99 cm, +10.33°), `seq-06-frame-000419.color.png` (+55.09 cm, +30.73°).

**D largest translation improvements:** `seq-06-frame-000420.color.png` (-85.18 cm, +0.26°), `seq-06-frame-000419.color.png` (-63.07 cm, -1.51°), `seq-06-frame-000413.color.png` (-45.80 cm, -20.65°).
**D largest translation regressions:** `seq-06-frame-000414.color.png` (+92.95 cm, +14.23°), `seq-04-frame-000449.color.png` (+68.04 cm, +10.32°), `seq-06-frame-000447.color.png` (+35.37 cm, +12.16°).

## Mechanism

Projection input change is mean absolute change after luma mixing and DSAC normalization `(gray−0.4)/0.25`, relative to the Initial projection. Scene-coordinate change is Euclidean distance in metres at corresponding 8-pixel output-grid locations relative to Initial, averaged per frame and then over frames. GT-pose reprojection objective is `rgb_init_loss`: robust valid-point pixel error plus invalid-point 3D fallback, divided by **all** output-grid points. It is not raw mean pixel error. GT valid ratio uses depth 0.1–1000 m and error ≤1000 px. GT-pose robust reprojection is the existing `src.reprojection.reprojection_loss`: valid-point robust pixel errors summed and divided by all grid points, with no invalid-point fallback.

| Model | Projection L1 | Input mean abs | Scene Δ mean (m) | GT-pose objective | GT-pose robust reproj | GT valid ratio | Est-pose inliers / ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| Initial_STEP27 | 0.00000 | 0.00000 | NA | 70.1272 | 70.0100 | 0.984 | NOT AVAILABLE |
| C_1e-3_STEP27 | 0.01371 | 0.00120 | 0.00191 | 70.1119 | 69.9946 | 0.984 | NOT AVAILABLE |
| C_1e-2_STEP28 | 0.10618 | 0.00928 | 0.01443 | 70.0947 | 69.9772 | 0.984 | 895.8 / 0.187 |
| D_1e-3_STEP27 | 0.01075 | 0.00169 | 0.00256 | 70.1045 | 69.9873 | 0.984 | NOT AVAILABLE |
| D_1e-2_STEP28 | 0.02715 | 0.00346 | 0.00534 | 70.1571 | 70.0397 | 0.984 | 889.9 / 0.185 |

Estimated-pose inliers use `chess_pose_eval.inliers`: positive-depth points with reprojection error <10 px under the estimated pose. The ratio divides by every scene-coordinate grid point. They are available only for newly inferred STEP 28 poses; STEP 27 stored neither estimated poses nor scene coordinates.

**NOT AVAILABLE:** GT scene-coordinate error. The validation RGB dataset has no `depth`, `init`, or `eye` GT coordinate directory. Estimated-pose mean reprojection error is also unavailable for paired LR comparison because STEP 27 poses were not stored.

### Intermediate metrics and pose changes

- C: scene-coordinate distance from Initial changes 0.00191 → 0.01443 m; GT-pose objective 70.1119 → 70.0947. Across paired frames, Spearman ρ of changes in scene-coordinate distance versus translation error change is 0.014; GT-pose objective change versus translation error change is 0.107.
- D: scene-coordinate distance from Initial changes 0.00256 → 0.00534 m; GT-pose objective 70.1045 → 70.1571. Across paired frames, Spearman ρ of changes in scene-coordinate distance versus translation error change is 0.021; GT-pose objective change versus translation error change is -0.054.

These are associations across validation frames, not evidence of causation. The GT-pose objective and the estimated-pose inlier count use different reference poses and must not be interpreted as the same reprojection error.

## Validation loss definition

`ae_runner.py` evaluates each validation image with `rgb_init_loss` under its **GT pose** and reports the arithmetic mean of the 200 per-image scalar losses at update 100. Each scalar sums robust reprojection error for valid predictions and the invalid-point camera-space proxy fallback, then divides by all grid points. This is neither DSAC* pose loss nor raw mean reprojection error under the estimated pose.

## Final decision

- C: Δ median translation -0.099 cm; Δ 5cm/5° accuracy +0.5 percentage points; Δ 25cm/10° accuracy -3.0 points.
- D: Δ median translation +0.337 cm; Δ 5cm/5° accuracy +0.0 percentage points; Δ 25cm/10° accuracy +1.0 points.

**HOLD:** The larger projection updates do not consistently improve the final pose metrics across C and D.
This decision applies to the locked 200-frame validation comparison only.
