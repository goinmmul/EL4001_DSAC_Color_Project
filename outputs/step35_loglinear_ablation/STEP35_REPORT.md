# STEP 35 — Method E Log-linear Projection: HOLD

**Status: HOLD.** This is a post-Test, validation-only supplement. Calibration and the projection-only preflight passed, but the CNN state integrity check in the training preflight raised a device mismatch before any optimizer update. The user-specified stop condition was applied. **Completed training updates: 0. New pose inferences: 0. No E checkpoint exists.** STEP 31 model selection and Test results were not touched.

## Definition and relationship to the reference

The implemented single-image mapping is `F = Σ softmax(θ)_c log(I_c + 1/255)` with initial RGB weights `(0.299, 0.587, 0.114)`, followed by training-split moment calibration, clipping to `[0,1]`, and DSAC* normalization `(gray−0.4)/0.25`. See [projection source](loglinear_projection.py) and the [fixed configuration](evaluation_config.json). The initial D and E weights are the same; the resulting input images differ.

[Clement et al., Section III-B](https://arxiv.org/html/1904.01080v5) describe a weighted sum of log responses in Equation (4) and an image-pair mean/std rescaling in Equation (7). Their objective concerns image-pair feature matchability. This STEP 35 adaptation uses one image, a fixed training-split calibration, and DSAC* pose supervision. It is **not a full reproduction** of their SumLog method. Their [official code](https://github.com/utiasSTARS/matchable-image-transforms) was consulted but not copied or modified.

## Training-only calibration and completed preflight

All pixels from the locked 3,400 training frames were used; validation and Test frames were excluded. Statistics were fixed before any E training attempt. The formula is `gray_E = clip(mu_D + (F−mu_E) sigma_D/sigma_E, 0, 1)`. The standard deviations were finite and positive.

| Statistic | Value |
|---|---:|
| Training frames / pixels | 3,400 / 1,044,480,000 |
| D initial gray mean / std | 0.459392 / 0.213731 |
| E initial log response mean / std | −0.904449 / 0.527448 |
| E calibrated clipped gray mean / std | 0.462464 / 0.205212 |
| Initial D/E gray MAE | 0.047631 |
| Initial D/E normalized input MAE | 0.190523 |
| Initial E clipping ratio | 2.8369% |
| Projection gradient norm on a training frame | 0.056778 |

The projection preflight checked shape, finite output, `[0,1]` gray range, zero/black/white/constant RGB cases, and a nonzero finite projection gradient. Full values and the preflight record are in [calibration_stats.json](calibration_stats.json). Manifest SHA256: `3b8addb5cbf97b45b3a38b74aa14bf69c799a88248dac54f3886b34474a6e8d2`; initial 15k checkpoint SHA256: `4c5ea7362ccf554a50a5e81cf8a8bd349a5b2ee67de342c980f9d3063ddaa23c` ([evaluation_config.json](evaluation_config.json)).

## Training preflight failure and stop

The training runner loaded the verified initial CNN, froze its parameters, and checked that Adam's only parameter was the E projection logits. A CNN-to-projection backpropagation check was then attempted. Its integrity assertion compared a CUDA `state_dict` tensor directly with a CPU reference tensor using `torch.equal`, which raised `RuntimeError: Expected all tensors to be on the same device`. This was an error in the verification code, **not evidence that the CNN changed**. The comparison was corrected in the new [training script](train_step35.py) by moving the checked tensor to CPU, but the script was **not rerun** because the specified technical-failure stop rule applies. No training log, checkpoint, or sidecar was created. The existing Method D code, checkpoint, and result hashes still match the fixed configuration. See [training_audit.json](training_audit.json).

## Existing clean validation reference; E unavailable

The table below is a **read-only reference** from the verified [STEP 34 result](../step34_fixed_color_ablation/fixed_color_comparison.json). All available entries are on the same 200 clean validation frames. The unavailable E rows are deliberately not assigned numbers.

| Method | Valid / failure | Median / mean translation (cm) | Median / mean rotation (°) | 5cm/5° | 25cm/10° |
|---|---:|---:|---:|---:|---:|
| A official PIL | 200 / 0 | 13.28 / 22.23 | 3.54 / 8.29 | 3.0% | 71.0% |
| B-R | 200 / 0 | 14.80 / 27.99 | 3.72 / 10.48 | 7.5% | 59.0% |
| B-G | 200 / 0 | 15.56 / 25.61 | 4.24 / 9.15 | 0.5% | 66.0% |
| B-B | 200 / 0 | 18.63 / 41.06 | 4.48 / 12.15 | 2.0% | 56.0% |
| Initial float luma | 200 / 0 | 13.53 / 22.44 | 3.60 / 8.27 | 3.5% | 68.0% |
| C LR 1e-3 | 200 / 0 | 13.49 / 22.44 | 3.58 / 8.33 | 3.0% | 70.0% |
| D LR 1e-3 | 200 / 0 | 13.58 / 23.04 | 3.57 / 8.41 | 2.5% | 68.5% |
| E0 | NOT RUN | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE |
| E | NOT RUN | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE |

No D/E photometric robustness, E0/E paired comparison, clean-relative degradation, six-condition mean, or sequence-level E result can be reported. The planned six photometric conditions remain recorded in the [configuration](evaluation_config.json), but none was run for E. The [comparison JSON](loglinear_comparison.json) records existing clean references and explicit `NOT RUN` E status.

## RQ1-2 conclusion and limits

**RQ1-2 remains unresolved.** Calibration confirms that the proposed E transform produces a numerically valid but materially different initial input from D. Pose-level training and validation did not occur, so no conclusion about linear versus log-linear projection quality or robustness is supported. The calibration was single-scene, train-only, and the available A/B/C/D references use one training seed and a frozen CNN. The experiment is a post-Test supplement and does not alter the previous Test evaluation.
