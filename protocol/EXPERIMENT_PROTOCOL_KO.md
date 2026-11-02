# DSAC* RGB Channel Aggregation — Experimental Protocol v1.0

## 1. Research question

동일한 RGB-to-Grayscale 변환 구조를 Reprojection-related Loss와 최종 Pose Loss로 학습할 때, 채널 가중치 및 Camera Relocalization 성능에 유의미한 차이가 발생하는가?

연구 가설은 성능 향상을 미리 가정하지 않는다. 두 Objective의 차이가 검증 가능한지 살펴보고, 원인을 분석한다.

## 2. A–E comparison matrix

| ID | Input | Color projection training |
|---|---|---|
| A | Official fixed grayscale | None |
| B-R, B-G, B-B | R/G/B single-channel | None |
| C | Learned linear RGB mixing | Reprojection objective |
| D | Learned linear RGB mixing | Pose objective |
| E | Learned log-linear mixing | Pose objective (formula not finalized) |

**C vs D가 가장 중요한 통제 실험**이다. E의 로그 적용 위치 및 normalization을 확정하기 전에는 해당 실험을 실행하지 않는다.

## 3. Implementation

RGB input tensor x has shape [N,3,H,W], float range [0,1], channel order R,G,B. The learned linear projection is

Y = sum_i w_i x_i,  w_i = softmax(theta)_i.

Initialize weights to (0.299, 0.587, 0.114). Map normalized DSAC* input as (Y - 0.4)/0.25. Parameter logits alone are trainable at the strict first pilot. Note that the official PIL Grayscale path has 8-bit rounding differences; quantify these with check_grayscale_equivalence.py.

DSAC* scene-coordinate CNN remains one-channel. Do not change its conv1 or use RGB directly as a three-channel baseline without a separately controlled model change.

## 4. Dataset

Use official Microsoft 7-Scenes RGB, camera poses and calibration with original train/test split, preferably starting with **Chess**. The official setup_7scenes.py creates train/ and test/ directories. Record data source, exact file counts, hash of train/test image IDs and any rendered depth provenance.

Official raw 7-Scenes depth is not RGB-registered; do not assume it is valid as-is for mode-1 dense initialization. Use author-provided registered/rendered depth or a verified alternative. Keep model selection off the held-out test set; introduce a validation split from training sequences.

## 5. Training phases

- **Phase 0 / G0:** Verify GPU, C++ extension compile and real extension forward/backward.
- **Phase 1 / G1:** Verify train/test files, split, intrinsics, RGB channel order, depth registration.
- **Phase 2 / G2:** Run original DSAC* fixed grayscale baseline unchanged and record errors.
- **Phase 3 / G3:** Add projection adapter and compare fixed float output with official PIL baseline; retain raw RGB before projection.
- **Phase 4 / G4:** Compute real projection-logit gradients for C and D; require finite, nonzero gradients and stable losses.
- **Phase 5 / G5:** Freeze scene coordinate CNN and train projection logits under matched C/D conditions; repeat seeds.
- **Phase 6 / G6:** Re-train or fine-tune CNN+projection in a separate branch of experiments and extend to other scenes and log-linear E only if initial results justify it.

C uses valid projection of predicted 3D scene points under GT camera pose and intrinsics. Robust loss must log excluded invalid predictions and gradients. D obtains pose-supervised gradients from dsacstar.backward_rgb and propagates them through the scene-coordinate CNN to logits. Keep all other training components aligned and record differences that cannot be held identical.

Do not compare the stock train_init stage directly against train_e2e and attribute performance differences exclusively to the loss: stage and optimization context differ.

## 6. Evaluation

Primary metric: proportion of images meeting BOTH translation error < 5 cm and rotation error < 5 degrees. Report 5cm/5degree success rate, median translation cm and median rotation degrees, per-image paired errors, inference time and peak GPU memory.

Evaluate clean images plus deterministic brightness/contrast/channel-gain perturbations at prespecified severity levels. Preserve camera pose and intrinsics, avoid image geometry changes in the primary robustness comparison. Use the same images, seeds and transformations across models.

At least three independently trained random seeds for the pilot where feasible. Display per-scene and per-severity results, seed variability, and potential negative results. No assertion of real-world nighttime generalization from synthetic photometric tests alone.

## 7. Stop/go rules and reproducibility

Stop when the C++ extension fails, dataset correspondences are unverified, benchmark results are nonfinite, or either gradient path is disconnected. Only advance to more scenes after C/D comparison is interpretable.

Log: commit SHA, upstream SHA, environment versions, dataset hash, train/validation/test split IDs, random seed, training config, optimizer and LR, color logits and weights over time, gradient norms, valid pixels, loss curves, output pose errors, runtime and VRAM. Preserve originals and never overwrite baseline results.

## 8. Research integrity

These files specify a planned experiment and contain **no measured DSAC* results**. Unit tests and a local synthetic gradient check do not establish actual pose-gradient correctness.
