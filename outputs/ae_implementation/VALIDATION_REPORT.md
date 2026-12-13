# A–E implementation validation

Date: 2026-12-13. **Overall: HOLD for real-data A–E training.** Implementation and bounded CPU checks are complete to the extent permitted by the unresolved E definition and unavailable validated Chess initialization. No A–E optimizer update or official test evaluation was run. CUDA is unavailable in this sandbox.

## Files and experiment configuration

New files: `scripts/ae_runner.py`, `scripts/ae_eval.py`, `tests/test_ae_implementation.py`, this report. Existing upstream and initialization files were not edited. The runner reuses project-owned `src/color_projection.py`, `src/rgb_dataset.py`, `scripts/rgb_init_objective.py`, `scripts/chess_rgb_init.py`, and `scripts/chess_pose_eval.py`.

| ID | Input projection | Objective | Parameters updated by default | Readiness |
|---|---|---|---|---|
| A | Exact upstream PIL Resize→Grayscale (8-bit)→ToTensor→`(x-.4)/.25` | Full validated RGB-only reprojection objective | CNN | HOLD: Chess checkpoint gate |
| B-R/G/B | Resized float RGB, selected channel, then `(x-.4)/.25` | Same reprojection objective | CNN; no channel weights | HOLD: checkpoint gate |
| C | `Y=Σ softmax(θ)_i x_i`, `θ=log(.299,.587,.114)` | Same reprojection objective | CNN and logits | HOLD: checkpoint gate |
| D | Identical projection and initialization to C | Official `dsacstar.backward_rgb` pose gradient | CNN and logits | HOLD: real-data pose gradient and checkpoint gate |
| E | Undefined by protocol | Pose | None | HOLD: mathematical definition and approval |

B channel values retain upstream `ToTensor` [0,1] intensity and the original DSAC* `(.4,.25)` input normalization. This is a documented choice; per-channel dataset statistics are not substituted. Fixed B modules contain buffers only. C/D float luma differs from PIL due to 8-bit rounding; the bounded 8-image check found mean normalized absolute difference 0.0039258 and maximum 0.0078589. A uses the actual upstream loader to preserve exact behavior. All variants retain one CNN input channel and resize height 480; learned variants use the RGB-preserving adapter. Augmentation is disabled in this first controlled runner because upstream augmentation converts to grayscale before photometric jitter. This differs from production initialization and must be accounted for in results.

## Fairness, state and data

The same full-network initialization checkpoint is loaded strictly for each run, including the `mean` buffer. C/D use identical projection code, luma logits, seed, training index permutation, Adam initialization, constant LR and update budget when launched with matching options. Their intended configured distinction is the objective. The pose solver consumes a seeded native random draw per update; the reprojection objective does not use one, an unavoidable objective-specific stochastic difference. `--freeze-network` permits the protocol's projection-only pilot, while the default trains both CNN and projection and allows the D gradient to reach both. A/B have no trainable projection and therefore inherently have different optimizer parameter sets. A and B use the same frozen split and network initialization as C/D.

`get_data` verifies the Phase 5.1 manifest SHA-256, exact 3,400 train / 200 validation / 400 embargo IDs, sequence/frame naming, original loader pairing and a dataset stat fingerprint. Official Chess test sequences 03/05 are excluded. Validation uses only the 200 blocked training-sequence frames. The stat fingerprint is not a content hash of image bytes. The runner rejects unknown objectives, E, invalid budgets, existing output logs, mismatched initialization metadata, checkpoint SHA mismatch and strict state-shape mismatch. Checkpoints store network, projection, optimizer, update count, sampler permutation/position/generator and Python/NumPy/PyTorch/CUDA RNG states, plus provenance. Resume requires a new output directory and restores those states; full step-for-step A–D replay has **not** been validated on CUDA. Source checkpoint and logs remain untouched.

## Evaluation interface

`ae_eval.evaluate` uses the corrected near-SO(3) rotation metric and native solver wrapper from `chess_pose_eval.py`. It reports overall and per-sequence 5 cm/5° rate, translation/rotation medians with failures counted as infinity, valid-only distribution quantiles, failure reasons, rows, and fixed-seed repeats. `photometric` offers clean, brightness, contrast, gamma and channel-gain transforms on images only; GT pose and focal are read unchanged. The current robustness interface requires the RGB adapter; A's PIL grayscale perturbation adapter is pending. Evaluation has not been run on the official test split. Native solver reproducibility across environments is not established.

## Bounded validation

- `python -m unittest discover -s tests -q`: **21 passed** on CPU.
- C/D initial projection outputs and state keys match exactly; B channel extraction and lack of parameters pass; C logits receive finite nonzero reprojection gradients; mock checkpoint checksum, metadata and strict shape rejection pass.
- Existing Phase 3 synthetic GPU test previously found nonzero CNN and projection gradients through `dsacstar.backward_rgb`; it was **not rerun** here because CUDA is unavailable. No real-data D pose update has been verified.
- E has no candidate implementation. The protocol explicitly says its log location and normalization are unresolved. This avoids inventing a transform; zero/near-zero log stability cannot be meaningfully tested until the formula is fixed.
- `python -m scripts.check_grayscale_equivalence`: completed with the quantified PIL/float difference above. Direct invocation of that legacy script lacks repository import path setup; module invocation succeeds.

## Remaining gates and launch instructions

A–D require a separately approved, validated Chess initialization with compatible full-network architecture, dataset provenance and acceptable pose quality. The latest available 15,000-step validation reports 13.28 cm / 3.54° medians and 3% at 5 cm/5° on a correlated blocked split; this is not an approval of the checkpoint. D additionally needs a bounded real-Chess gradient/update preflight. E requires a protocol amendment specifying the exact transform, normalization, epsilon policy and initialization, followed by numerical and gradient tests. GPU integration, actual resume replay, and robustness evaluation are still HOLD. Do not interpret mock or synthetic evidence as real-data pose-loss readiness.

After those gates are approved, run from the repository root in the existing CUDA environment, with a **new empty output directory per run**. Example for C:

```bash
python scripts/ae_runner.py --experiment C --initialization /absolute/path/to/approved_chess_checkpoint.pt --manifest outputs/chess_phase5_1/split_manifest.json --output-dir outputs/ae_runs/C_seed17 --updates APPROVED_COUNT --seed 17 --lr APPROVED_LR --save-every APPROVED_INTERVAL --validate-every APPROVED_INTERVAL
```

Substitute `A`, `B-R`, `B-G`, `B-B`, or `D` and paired output directories; use identical C/D seed, count, LR, intervals, and `--freeze-network` policy. Use `--resume /absolute/path/to/ae_checkpoint.pt` with a **new** output directory and a larger cumulative `--updates`. No E launch command is authorized. The experimental protocol must authorize the final test before any official test evaluation.
