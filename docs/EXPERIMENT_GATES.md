# Research gates — DSAC* RGB color projection

## Controlled primary comparison: C vs D

- C: learn RGB mixing logits from a robust reprojection-based objective.
- D: learn the **same** RGB mixing logits from final pose loss through DSAC* backward_rgb.
- Start from identical scene-coordinate CNN checkpoint, projection initialization, scene and split, image order, perturbation samples, learning-rate search budget, number of updates, and evaluation.
- First **freeze** the scene-coordinate CNN to isolate the projection learning signal. Do not infer that this is equivalent to joint optimization.
- Report any later joint CNN + projection fine-tuning as a **separate** experiment.
- Never use the stock train_init and train_e2e outputs as if they were a controlled C-versus-D ablation.

## Gates

| Gate | Required evidence | Stop condition |
|---|---|---|
| G0 | CUDA GEMM, DSAC* modern build, actual forward_rgb/backward_rgb smoke | Extension not executable or nonfinite gradients |
| G1 | 7-Scenes dataset integrity, official split, pose & calibration, depth alignment provenance | Missing or mispaired source |
| G2 | Unchanged official grayscale baseline on Chess, reasonable pose error logs | Baseline cannot run or output nonfinite |
| G3 | Fixed float projection vs PIL grayscale numerical discrepancy recorded | Color order, range or normalization incorrect |
| G4 | Real C and D gradients reach mapping logits; finite and nonzero | Disconnected or invalid gradient |
| G5 | Chess C/D matched pilot, at least 3 seeds, paired clean + photometric evaluation | Predefined comparison invalid |
| G6 | Expansion to more scenes and groups B/E after core pilot | Expand only if pilot interpretable |

## Evaluation

Primary: success rate at **translation < 5 cm AND rotation < 5 degrees**.
Secondary: median translation error (cm), median rotation error (deg), paired per-image clean-to-perturbed degradation, mapping weight trajectories, seed uncertainty, runtime, peak VRAM.

Photometric conditions: clean, brightness, contrast and per-channel gain. Apply the exact same deterministic perturbation to each method's test image. Do not claim synthetic perturbations validate real day/night generalization.

For each run, save a machine-readable record with dataset split, upstream SHA, environment, exact weights/initialization, seed, optimizer, valid-pixel mask ratio, learning rate, all gradient norms and model output hashes. Do not upload raw data or heavy checkpoints to GitHub.
