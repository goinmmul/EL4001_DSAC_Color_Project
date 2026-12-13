# STEP 28 — Final Learning Rate Audit

**Decision: PASS for the 100-update training and integrity audit.** The 1e-2 runs are finite and retain the frozen CNN. No pose evaluation or test inference was performed in this step.

## Configuration and integrity

- Method C: reprojection objective; Method D: DSAC* pose objective.
- Both runs use the 15,000-update initialization, seed 17, 100 updates, Adam with constant learning rate, and a frozen CNN.
- STEP 26 and STEP 28 configurations match except for learning rate (1e-3 versus 1e-2) and output path. Training image order matches exactly.
- The STEP 28 runner is a copy of `scripts/ae_runner.py` with only its location adjusted and gradient norm logging added. The logging has no effect on optimization.
- Initial checkpoint SHA256: `4c5ea7362ccf554a50a5e81cf8a8bd349a5b2ee67de342c980f9d3063ddaa23c`; manifest SHA256: `3b8addb5cbf97b45b3a38b74aa14bf69c799a88248dac54f3886b34474a6e8d2`.
- STEP 28 runner SHA256: `1d8bf7a46f3d852957dad25b9995266940622ea2c3ee1d9baea885f64fd7c9b5`.
- All four C/D checkpoint sidecars match their checkpoint SHA256. Checkpoint provenance matches each run log. CNN state entries changed: 0 in every run.

## Results

| Method | LR | Updates | Final RGB weights | Weight L1 change | Input mean / max abs change | CNN changed | First / last loss | Loss range | Gradient norm median / max | Validation loss |
|---|---:|---:|---|---:|---|---:|---|---|---|---:|
| C STEP26 | 1e-3 | 100 | 0.301421, 0.580144, 0.118436 | 0.013713 | 0.001221 / 0.017490 | 0 | 65.1557 / 64.4686 | 22.8462–92.8360 | — | 70.1119 |
| C STEP28 | 1e-2 | 100 | 0.315955, 0.533911, 0.150135 | 0.106178 | 0.009493 / 0.140705 | 0 | 65.1557 / 64.6250 | 22.8605–92.6524 | 2.179 / 12.49 | 70.0947 |
| D STEP26 | 1e-3 | 100 | 0.303972, 0.581625, 0.114403 | 0.010749 | 0.001696 / 0.016155 | 0 | 23.3490 / 10.0098 | 3.4326–63.8300 | — | 70.1045 |
| D STEP28 | 1e-2 | 100 | 0.293508, 0.578916, 0.127577 | 0.027153 | 0.003662 / 0.045237 | 0 | 23.3490 / 12.3885 | 3.3768–73.8174 | 4.27 / 85.01 | 70.1571 |

Initial RGB weights in all runs: **(0.299, 0.587, 0.114)**. Input changes are absolute differences in the normalized single-channel CNN input, averaged over every pixel of the unique sampled training frames; the maximum is over those same pixels. This uses the exact RGB resize and projection formula from training.

## Stability and projection assessment

- **C:** Projection L1 change is 7.74× STEP 26; validation loss changes by -0.0171. The first/last ten loss means are 47.3530 / 55.4754; gradient norm spans 0.1955–12.49. All 100 losses and gradients are finite.
- **D:** Projection L1 change is 2.53× STEP 26; validation loss changes by +0.0527. The first/last ten loss means are 9.9267 / 22.6565; gradient norm spans 0.2748–85.01. All 100 losses and gradients are finite.

The audit requires 100 sequential updates, finite positive gradients, finite losses and validation loss, unchanged CNN state, matching SHA256, validation loss, median loss, and last-ten mean loss each below twice their STEP 26 values, and maximum gradient norm below 100 times its median. These checks passed. The same image order in both runs permits matched-window comparison; the early and late windows have different frame difficulty, especially for D.

The 1e-2 setting increases the projection change, but the 100-update audit alone does not establish improved pose accuracy or generalization. No 200-frame pose evaluation, test inference, or further LR search was run.

Detailed metrics and checkpoint digests are in `audit_metrics.json`.
