# STEP 20 — Real-Chess C/D gradient feasibility validation

**Verdict: HOLD for both C and D.** The pilot stopped at a critical environment failure before either objective could run: PyTorch CUDA initialization raised `RuntimeError: Found no NVIDIA driver on your system`. No optimizer update occurred. Real-data gradient feasibility remains unverified.

## Verified preflight

- The existing `step20000/checkpoint_00020000.pt` SHA-256 is `96efe50bb52834ba68a1260d075d6b489583cbd89c8e7b7aa3cad46f2c171a95`, matching its sidecar and the requested hash. The checkpoint was read for hashing; strict architecture loading was **not reached**.
- The frozen `split_manifest.json` SHA-256 is `3b8addb5cbf97b45b3a38b74aa14bf69c799a88248dac54f3886b34474a6e8d2`. `get_data` validated the manifest against the upstream Chess **train** directory, filenames and file statistics, and confirmed 3,400 training, 200 blocked validation and 400 embargo records. No official test directory was accessed.
- Code review confirmed the full `Network(mean, False)` architecture is required by `load_initialization`, which checks checkpoint dataset fingerprints and strictly loads its state. This live compatibility check was blocked by CUDA initialization.
- `RGBDataset` loads unaugmented RGB training frames, resizes to height 480, and returns `[0,1]` tensors. `LearnedLinearProjection` uses softmax logits initialized to `(0.299, 0.587, 0.114)` and applies `(gray−0.4)/0.25`. C uses `rgb_init_loss`, including robust reprojection and invalid-point fallback. D uses native `dsacstar.backward_rgb` with 64 hypotheses in a newly spawned process per call; the worker transfers the scene-coordinate gradient back to PyTorch autograd. These are inherently different objectives: C scores per-pixel reprojection and fallback, while D scores sampled pose hypotheses.

## Pilot status and measurements

The isolated pilot script is [pilot.py](pilot.py). It specified deterministic training-only selection (seed `202620`, two images), identical checkpoint network weights and luma projection initialization, frozen CNN parameters with gradient propagation to the projection, and Adam (`lr=1e-6`, default betas and epsilon) for at most two updates per method. It planned distinct D seeds `170001` and `170002` and a first-step direct native backward comparison. Execution stopped while constructing the official full network, before image selection, checkpoint loading, forward passes or worker launch.

| Required measurement | C | D |
|---|---|---|
| Loss, effective validity, logit gradient and norm | Not measured | Not measured |
| Logit/weight update | None | None |
| Worker/direct backward agreement | Not applicable | Not measured |
| Step time and memory | Not measured | Not measured |

The observed failure occurred about 4.7 seconds after pilot launch. That is failure latency, **not** training throughput. No numerical or stochastic instability was observed because the objectives did not execute. Worker failure behavior and gradient transfer on real frames remain unverified. There is no pose-accuracy claim.

## Requirements before full training

1. Run in a CUDA environment with a working NVIDIA driver and the `dsac-abi1` extension; confirm CUDA availability before allocating the network.
2. Complete strict loading of the verified 20,000-step checkpoint against the frozen dataset fingerprint, and retain the matched C/D starting state.
3. Execute the bounded two-update training-only pilot; require finite losses, valid predictions, finite nonzero projection gradients, actual logit changes and unchanged CNN weights for both methods.
4. For D, confirm distinct per-step seeds, finite subprocess gradients, direct-backward agreement where feasible, explicit worker failure handling, and measured wall time and peak memory.
5. Review the real-data evidence and resource cost before authorizing full C/D training. Two updates cannot establish improved pose accuracy.

No initialization training, full A–E experiment, official test evaluation, checkpoint overwrite, upstream edit, commit or push occurred. Previous results were preserved.
