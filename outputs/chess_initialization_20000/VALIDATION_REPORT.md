# Chess RGB-only initialization: 20,000 updates

**Verdict: HOLD for an uninterrupted continuation to 50,000; GO for a separately bounded real-data pose-loss gradient feasibility check, subject to its own safety gates.** Initialization improved overall, but the 20,000-step checkpoint is not a validated localization model. Sequence 01 regressed between 15,000 and 20,000, and sequence 06 remains difficult. No pose-loss gradient update was performed in this task.

The verified 10,000-step checkpoint (`685269c4926f76af55e1e257c7617747d6a49b80236c275c4ca42c6a709358cf`) was resumed with its existing Adam, sampler and RNG states, seed 17, learning rate 1e-4, upstream-equivalent RGB-only objective and frozen 3,400/200/400 train/validation/embargo manifest (`3b8addb5cbf97b45b3a38b74aa14bf69c799a88248dac54f3886b34474a6e8d2`). Its 34 optimizer states were at step 10,000, its sampler position was 3,200, and the source log contained exactly steps 1–10,000. Runner, objective, upstream and dataset-stat fingerprints matched. Both milestone checkpoints match their SHA-256 sidecars:

- `step15000/checkpoint_00015000.pt`: `4c5ea7362ccf554a50a5e81cf8a8bd349a5b2ee67de342c980f9d3063ddaa23c`.
- `step20000/checkpoint_00020000.pt`: `96efe50bb52834ba68a1260d075d6b489583cbd89c8e7b7aa3cad46f2c171a95`.

The reconciled final log contains exactly one training event for each step 1–20,000. The final checkpoint records step 20,000, Adam states at 20,000 and sampler/epoch position 3,000. No optimizer state was reset. The previously tested recovery protocol preserves original logs and replays unsaved updates from the last committed checkpoint; it does not claim physical exactly-once execution across arbitrary crashes.

## Pose evaluation

All four evaluations used the corrected SO(3) evaluator, the same 200 blocked validation frames, 64 hypotheses and one OpenMP thread. All 200 outputs at each milestone passed the wrapper's finite rigid-pose and minimum-inlier checks; no failures were counted. Native DSAC* exposes no explicit success flag, so a valid output can still be inaccurate. Threshold accuracies include all 200 frames.

| Updates | Median translation cm | Median rotation ° | 5 cm/5° | 25 cm/10° |
|---:|---:|---:|---:|---:|
| 5,000 | 50.53 | 12.78 | 0% | 12.5% |
| 10,000 | 25.93 | 6.09 | 0.5% | 47.5% |
| 15,000 | 13.28 | 3.54 | 3.0% | 71.0% |
| 20,000 | 14.93 | 2.80 | 0% | 77.5% |

At 15,000, overall translation p50/p75/p90 was 13.28/26.61/45.78 cm and rotation p50/p75/p90 was 3.54/11.26/20.06°. At 20,000 those were 14.93/22.28/41.04 cm and 2.80/7.84/14.97°. Upper-percentile and rotation errors improved, but median translation and 5 cm/5° accuracy deteriorated. Per-sequence p50/p75/p90 translation (cm) and rotation (°) are:

| Sequence | 15k translation | 15k rotation | 20k translation | 20k rotation |
|---|---|---|---|---|
| 01 | 6.87 / 7.82 / 9.76 | 1.35 / 1.76 / 2.03 | 15.88 / 17.80 / 19.60 | 2.51 / 2.74 / 2.99 |
| 02 | 12.51 / 13.74 / 15.14 | 3.09 / 3.43 / 3.73 | 10.39 / 11.03 / 11.79 | 0.47 / 0.61 / 0.71 |
| 04 | 18.74 / 28.31 / 33.99 | 8.39 / 12.52 / 14.95 | 13.69 / 18.23 / 23.39 | 4.90 / 6.76 / 8.52 |
| 06 | 36.76 / 55.02 / 83.95 | 16.14 / 25.35 / 33.44 | 35.09 / 48.55 / 95.15 | 14.22 / 19.46 / 26.55 |

Sequence 06's 5 cm/5° accuracy was 0/50 at both milestones; 25 cm/10° was 12/50 (24%) at 15,000 and 10/50 (20%) at 20,000. No pose failures were counted. Its prediction-weighted valid-coordinate fraction was 94.16% and 95.43%, respectively, versus 99.35–100% and 99.33–100% in the other sequences. At 20,000, 40 of the 45 validation frames outside 25 cm/10° belonged to sequence 06.

A descriptive audit of the validation images found sequence 06's median nearest training-camera translation distance was 0.314 m, compared with 0.489, 0.155 and 0.103 m for sequences 01, 02 and 04. Its median grayscale mean/std was 0.458/0.190 versus 0.462–0.474/0.204–0.254 in the others. These are associations from a blocked, temporally and spatially correlated subset; they do not establish the cause of the difficulty or prove visual independence. Official test sequences were not evaluated.

## Training and resources

| Updates | Last-100 mean train loss | Validation mean full loss | Validation valid-coordinate fraction |
|---:|---:|---:|---:|
| 15,000 | 63.89 | 70.14 | 98.38% |
| 20,000 | 54.65 | 67.97 | 98.69% |

Losses and gradients were finite; parameters were checked after every update. There were zero zero-valid updates from 10,001 through 20,000. The complete post-warm-up epochs ending at 10,200, 13,600 and 17,000 each had zero zero-valid updates; the final epoch is incomplete. The two 5,000-update segments took 312.31 and 315.71 seconds of logged time, at 16.01 and 15.84 updates/s, respectively. Peak PyTorch allocated/reserved memory was 630,251,008/1,660,944,384 bytes for the first segment and 629,010,432/1,547,698,176 bytes for the second; these are allocator values rather than total device usage. Separate pose evaluations took several minutes each. The current unit suite passed 21 tests.

The 20,000-step checkpoint has sufficiently nondegenerate, checksum-verified scene-coordinate predictions to justify a **bounded feasibility check** of real-data DSAC* pose-loss gradients; actual projection gradients have not yet been measured, and pose accuracy is not assured. For initialization toward 50,000, use smaller reviewed milestones and investigate the sequence 01 regression and sequence 06 tail before committing to an uninterrupted long run. The complete per-sequence metrics and audit are in `statistics.json`, `sequence_audit.json`, `validity_15000.json`, `validity_20000.json`, and the individual `pose_*.json` files.

No A–E experiment, test-split evaluation, dataset download, upstream modification, previous-checkpoint overwrite, commit or push occurred. Training did not exceed 20,000 updates.
