# Chess Phase 5.1 production readiness gate

Date: 2026-12-13. **Verdict: HOLD for the first 5,000 updates.** The blocked split is frozen, a read-only DSAC* pose evaluator and checkpoint safeguards are implemented, and bounded synthetic and recovery tests passed. However, the epoch-level stopping branch has only been tested on a controlled fixture rather than a real epoch, pose evaluation has not been tested on a trained Chess checkpoint, and interruption between checkpoints necessarily replays unsaved updates. Do not interpret the bounded 20-step checkpoints as initialized models or launch the 5,000-update stage yet.

## Blocked split and leakage audit

The prior interleaved split put a training frame one frame away from every validation frame. The frozen replacement uses only Chess training sequences 01, 02, 04, 06, independently per sequence:

- Frames 400–449: validation (50 per sequence, **200** total).
- Frames 350–399 and 450–499: embargo (**400** total).
- Remaining frames: training (**3,400** total).

Minimum temporal distance between a validation frame and a training frame within its own sequence is **51 frames**. Frame identities are unique; no frames from official test sequences 03/05 were opened for this work. Relative to the prior split, training coverage falls from 3,800 to 3,400 frames (an additional 400 withheld, 10% of the original 4,000 training frames). Sequence boundaries are respected, and each allowed sequence contributes equally. The loader enforces these exact IDs, counts and ranges.

For each of the 200 validation frames, `split_audit.json` compares its RGB pixels and camera pose with both closest train-side boundary frames 349 and 500 in the same sequence (400 comparisons). There were no identical pixel arrays; the median RGB mean absolute difference was **53.69/255**, median translation difference **0.737 m**, and median rotation difference **22.18 degrees**. This is a targeted boundary-frame comparison, not an exhaustive nearest-image search over all 3,400 training images: cameras can revisit the same place later, and 51-frame temporal separation does not establish statistical independence. The rule was designed before inspecting these comparison values; no claim of independent-scene or cross-sequence generalization is made.

Frozen SHA-256 identities:

| Manifest | Count | SHA-256 |
|---|---:|---|
| `train_manifest.json` | 3,400 | `f62c8ab1bc0ac30119436e55cd44d276384e267953f39a94f1697a469c9c1910` |
| `validation_manifest.json` | 200 | `86c7eeff35ae82a3c8d21daa6db867ad5e416801c6a5ba5b33f7bdefe80fb20e` |
| `embargo_manifest.json` | 400 | `4e0e4661dc235f3fad218fe0dd82d068a71a032e4d37e2d71268cd37a4ae4e2b` |
| `split_manifest.json` | 4,000 | `3b8addb5cbf97b45b3a38b74aa14bf69c799a88248dac54f3886b34474a6e8d2` |

The runner enforces the combined manifest hash and uses a filename/size/mtime dataset fingerprint. These hashes identify the manifests, not the image/pose content; content hashing remains a stronger integrity improvement.

## Pose evaluator

`scripts/chess_pose_eval.py` performs read-only inference on the 200 locked validation frames using the saved full network, upstream unaugmented grayscale preprocessing, and existing DSAC* `forward_rgb` (64 hypotheses, 10 px threshold, 100 inlier alpha, 100 px max error, stride 8). It reports overall and per-sequence median translation in cm and rotation in degrees, 5 cm/5 degree accuracy, valid-estimate rate, failed count, and individual failure reasons. Accuracy uses all validation frames as denominator. For medians it reports valid-only values *and* failure-adjusted values, treating failures as infinite and representing a nonfinite median as null.

Native calls run in separate processes with a timeout; the wrapper rejects nonfinite inputs, abnormal process termination, timeout, non-rigid/nonfinite output and outputs with fewer than four 10-pixel reprojection inliers. This mitigates but cannot eliminate false-success identification: upstream `forward_rgb` returns no explicit RANSAC success flag. A geometrically valid yet wrong pose is measured by its error rather than marked a failure. The native API does not expose a user-settable forward seed; separate processes use its built-in initialization. OpenMP is set to one thread by default for repeatability, but exact reproducibility across extension builds or environments has not been established. The evaluator verifies the checkpoint's manifest/stat identity, but loads trusted checkpoints with `weights_only=False`; its own read path does not independently verify the checkpoint SHA sidecar, so verify the sidecar before evaluation.

Synthetic nonplanar known-identity correspondences passed through actual `forward_rgb`: observed translation error **0.000000471 cm**, rotation error **0.0 degrees**. Controlled nonfinite input and a deliberately tiny timeout produced explicit failures; a mixed synthetic accounting example gave one failure in two and 50% 5 cm/5 degree accuracy. These are functional tests, not Chess checkpoint quality. No real-data pose-quality result is claimed.

## Checkpoint and interruption verification

The runner now writes a same-directory temporary checkpoint, flushes and fsyncs it, creates a SHA-256 sidecar exclusively, then publishes with Linux `renameat2(RENAME_NOREPLACE)` and fsyncs the directory. A duplicate checkpoint name was rejected with the prior bytes unchanged. Resume checks the checkpoint hash before deserializing and rejects changed manifest/configuration identities. A deliberate byte corruption was rejected; an altered manifest was rejected. The checksum sidecar is not authenticated against malicious replacement and the checkpoint and sidecar are separate filesystem entries; a crash during publication can leave an orphan sidecar and requires operator inspection. Kill during the middle of the write and power-loss recovery were not exercised.

A **20-update** reference saved and validated at 10 and 20. A separate run was forcibly killed with SIGKILL immediately after its completed step-10 checkpoint was durably published, and restarted from that checkpoint to step 20. The two final states matched exactly for model, optimizer, global step, sampler permutation/cursor, epoch counters, sampler RNG, Python/NumPy/PyTorch/CUDA RNG and configuration; image IDs, losses and valid counts were identical for steps 1–20. This verifies no skipped or duplicated step in this controlled checkpoint-boundary scenario. A crash after additional updates but before the next checkpoint necessarily loses those in-memory updates; replay and duplicate log records are possible. Thus exactly-once processing for arbitrary crash timing is **not established**. Use a fresh recovery output directory or reconcile the append-only log after such an interruption; never overwrite prior checkpoints. Total bounded work here was 40 real-image optimizer updates plus 12 small-fixture updates, with no milestone training.

## Training safety, throughput and staged plan

The runner tracks and checkpoints per-epoch total updates and zero-valid updates, and logs their ratio at epoch completion. Warm-up defaults to **5,000 updates**. It stops only when an entire epoch whose start is at or beyond warm-up has zero valid predictions on every update; isolated zero-valid updates continue using the official fallback. Nonfinite losses, gradients or weights, invalid data, and save failures stop immediately. With 3,400 training frames, the first complete epoch eligible for this particular automatic stop begins at step 6,800 and ends at 10,200. A controlled three-update-epoch fixture verified that an all-zero warm-up epoch continues, an all-zero post-warm-up epoch stops at step 6, and resume at the step-3 epoch boundary reproduces the same six-update trace. An actual 3,400-update epoch was not run, so real-data epoch behavior remains unverified. The short test had five zero-valid updates of 20; no failure was inferred from those early fallback steps.

In the bounded reference, the first ten updates took 1.640 s including first-step initialization; excluding the first step, nine took 0.631 s, approximately **14.26 updates/s**. Peak PyTorch allocation was **610,105,856 bytes** and reserved memory **1,214,251,008 bytes**, not total device memory. At this short-sample rate, 5,000 updates would take roughly **5.8 minutes** of update time and 1,003,200 approximately **19.5 hours**, excluding validation, pose evaluation, checkpointing, startup and contention. This extrapolation is an assumption from nine updates, not a validated long-run budget.

Once all HOLD items below are resolved, run stages at **5,000**, **20,000 cumulative** and **50,000 cumulative** updates. Use a common configuration, for example `--save-every 5000 --validate-every 5000`, to create resumable checkpoints and reprojection validation at every 5,000 steps; stop at each milestone and run the pose evaluator separately on its corresponding checkpoint. Resume with the same config and later `--stop-step`. At each milestone review finite state, valid-fraction trajectory, loss and fallback behavior, failure accounting, overall and per-sequence pose metrics, wall time/memory and checkpoint integrity. Continue only after documented stability and evidence of progress relative to earlier measurements. Do not impose an invented absolute accuracy threshold before observing the first checkpoint, and do not select on official test data.

## Decision and remaining gates

- **GO for the first 5,000 only if** the fixture-tested epoch counter and warm-up/stop behavior are verified for a real-data epoch; evaluator failure accounting and sidecar verification are exercised on a usable checkpoint or an equally representative controlled fixture; arbitrary-interruption replay/log reconciliation is explicitly handled; the frozen manifests and environment are rechecked; and the measured budget is accepted.
- **HOLD now:** those tests are outstanding; no trained checkpoint or real pose-quality measurement exists. The 20-step checkpoint cannot establish initialization quality.
- **FAIL / stop:** unexplained objective parity differences, corrupted/mismatched checkpoint or manifest, nonfinite training state, invalid poses, silent failure exclusion, failed publication, unplanned test-split access, or a complete post-warm-up epoch with zero valid predictions.

The complete official mode-0 objective and Phase 5's 79-case parity evidence remain unchanged. Phase 1–5 reports and checkpoints were not overwritten; no full initialization, A–E experiments, large downloads, upstream edits, commit or push occurred. New project-owned scripts are `scripts/chess_pose_eval.py` and `scripts/test_chess_pose_eval.py`; `scripts/chess_rgb_init.py` was updated for the frozen split, atomic checksums and monitoring. Focused synthetic evaluator and epoch-boundary fixture tests passed and the pre-existing unit suite reported **13 passing tests**. The bounded reference and interrupted logs/checkpoints, split audit and test evidence are retained beside this report.
