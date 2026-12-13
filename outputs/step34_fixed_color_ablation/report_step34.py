#!/usr/bin/env python3
"""Render the fixed-color validation JSON without running inference."""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent
data = json.loads((OUT / 'fixed_color_comparison.json').read_text())
cfg = json.loads((OUT / 'evaluation_config.json').read_text())
dest = OUT / 'STEP34_REPORT.md'
if dest.exists():
    raise FileExistsError(dest)

names = ('A', 'B-R', 'B-G', 'B-B', 'Initial', 'C', 'D')
def fmt(x, n=2):
    return 'NA' if x is None else f'{x:.{n}f}'
def table(seq=None):
    out = ['| Method | Valid / failure | Translation median / mean (cm) | Rotation median / mean (°) | 5cm/5° | 25cm/10° |',
           '|---|---:|---:|---:|---:|---:|']
    for m in names:
        r = data['results'][m]['overall' if seq is None else 'per_sequence'][seq] if seq is not None else data['results'][m]['overall']
        out.append(f"| {m} | {r['valid']} / {r['failed']} | {fmt(r['median_translation_cm_valid_only'])} / {fmt(r['mean_translation_cm_valid_only'])} | {fmt(r['median_rotation_deg_valid_only'])} / {fmt(r['mean_rotation_deg_valid_only'])} | {100*r['accuracy_5cm_5deg']:.1f}% | {100*r['accuracy_25cm_10deg']:.1f}% |")
    return '\n'.join(out)

lines = [
    '# STEP 34 — Fixed Color Representation Ablation',
    '',
    '**Status:** Post hoc validation supplement after the final independent Test evaluation. No training, LR changes, Test inference, or photometric perturbation were performed. Existing C/D selection and Test findings are unchanged.',
    '',
    '## Protocol and integrity',
    '',
    '- Clean 200-frame locked validation set: 50 images each from official Chess training sequences 01, 02, 04, and 06. Seed 17 was reset for each new B method; the fresh native DSAC* worker uses its fixed default RNG seed. The solver uses 64 hypotheses, a 10 px inlier threshold, 100 px maximum reprojection error, and 8 refinements.',
    f"- Initial 15k CNN checkpoint SHA256: `{data['initial_checkpoint_sha256']}`. Manifest SHA256: `{data['manifest_sha256']}`. Exact input rules and source hashes: [evaluation_config.json](evaluation_config.json).",
    '- Reused A from `outputs/chess_initialization_20000/pose_15000.json` after checking the 15k step, manifest hash, checkpoint sidecar, all 200 ordered frame IDs, and stored aggregates. Reused Initial/C/D LR 1e-3 from `outputs/step29_final_lr_analysis/pose_comparison.json` after checking the same manifest and initial checkpoint hashes, C/D checkpoint sidecars, and all rows. The older A file has no explicit Python seed field; reuse is justified by the same clean unaugmented loader and fresh worker with fixed native RNG. Source SHA256 values are in the config and result JSON.',
    '- New pose inferences: B-R 200, B-G 200, B-B 200; **600 total**, within the 800 limit. All seven rows per image are paired by filename.',
    '',
    '## Input definitions',
    '',
    '- A uses the unmodified upstream `CamLocDataset(mode=0, augment=False)` path: image read → PIL conversion → resize to height 480 → PIL grayscale → tensor → `(x−0.4)/0.25`. This includes 8-bit grayscale quantization.',
    '- B-R/B-G/B-B read the same image into float RGB `[0,1]`, resize to height 480, select exactly one channel, then apply `(x−0.4)/0.25`. The CNN is the same frozen 15k checkpoint for every method.',
    '- Initial applies continuous float luma weights `(0.299, 0.587, 0.114)` to the resized RGB and then normalizes. C and D use their learned projections with the same frozen CNN. A is not relabeled as Initial.',
    f"- A versus Initial normalized input absolute difference: mean across all 200 frame means **{data['A_vs_Initial_normalized_input']['mean_abs_over_all_pixels_and_frames']:.6f}**, maximum across all pixels/frames **{data['A_vs_Initial_normalized_input']['max_abs_over_all_pixels_and_frames']:.6f}**. Per-frame values: [fixed_color_comparison.json](fixed_color_comparison.json).",
    '',
    '## Overall pose comparison',
    '',
    'Translation and rotation mean/median use **valid poses only**. Accuracy uses all 200 frames; failures count as misses. “Valid” means a finite near-rigid pose with at least four estimated-pose inliers, not accurate localization.',
    '',
    table(),
    '',
    '## Sequence results',
]
for seq in ('01', '02', '04', '06'):
    lines += ['', f'### Sequence {seq}', '', table(seq)]

lines += ['', '## Paired comparisons', '',
          'Deltas below are method minus Initial on the **same image**. Negative translation delta is better; positive accuracy delta is better. Failure rows are excluded from mean translation delta but counted as misses in accuracy. Frame-level paired deltas are in [fixed_color_comparison.json](fixed_color_comparison.json).', '',
          '| Method | Both valid | Mean / median Δ translation (cm) | Mean Δ rotation (°) | 5cm/5° Δ (pp) | 25cm/10° Δ (pp) |',
          '|---|---:|---:|---:|---:|---:|']
for m in names:
    if m == 'Initial':
        continue
    p = data['paired_vs_Initial'][m]
    lines.append(f"| {m} | {p['both_valid']} | {fmt(p['translation_mean_delta_cm'])} / {fmt(p['translation_median_delta_cm'])} | {fmt(p['rotation_mean_delta_deg'])} | {p['accuracy_5cm_5deg_delta_pp']:+.1f} | {p['accuracy_25cm_10deg_delta_pp']:+.1f} |")

lines += ['', 'B versus official A on the same images (B minus A):', '',
          '| Method | Both valid | Mean Δ translation (cm) | 5cm/5° Δ (pp) | 25cm/10° Δ (pp) |',
          '|---|---:|---:|---:|---:|']
for m in ('B-R', 'B-G', 'B-B'):
    p = data['paired_B_vs_A'][m]
    lines.append(f"| {m} | {p['both_valid']} | {fmt(p['translation_mean_delta_cm'])} | {p['accuracy_5cm_5deg_delta_pp']:+.1f} | {p['accuracy_25cm_10deg_delta_pp']:+.1f} |")

best_b = max(('B-R', 'B-G', 'B-B'), key=lambda m: data['results'][m]['overall']['accuracy_25cm_10deg'])
best_b5 = max(('B-R', 'B-G', 'B-B'), key=lambda m: data['results'][m]['overall']['accuracy_5cm_5deg'])
lines += ['', '## Interpretation and RQ1-1', '',
          f"- Among the three single-channel substitutions on this exact checkpoint and split, **{best_b}** has the highest 25cm/10° accuracy and **{best_b5}** has the highest 5cm/5° accuracy (ties resolved by method order for display). These are descriptive rankings under a frozen CNN; they do not identify a generally optimal color channel.",
          '- Pose validity and accurate localization are distinct. A method may produce a valid rigid pose while missing either accuracy threshold. The table reports both.',
          '- A and Initial differ because PIL grayscale quantizes the resized image while Initial uses continuous float luma. Their input difference and paired pose differences quantify the observed effect under this setup; they are separate baselines.',
          '- C and D were trained as projection-only pilots, while A and B are fixed representations. Their comparison describes outcomes for this one seed and 200-frame validation set; it does not isolate all possible training effects.',
          '- **Limited answer to RQ1-1:** a single RGB channel can be fed through the existing CNN and yield the measured pose validity and accuracy above. Because this CNN was trained with grayscale input and never retrained for each channel, these outcomes do not establish channel-wise information sufficiency or performance of separately trained single-channel models.',
          '', '## Limits', '',
          '- This is a post hoc supplement after the completed Test study. It is clean validation only, one Chess scene, one initial CNN and one seed. No Test result was revisited or used for any new selection.',
          '- The legacy A pose result did not record an explicit Python seed field. The native solver uses a fixed seed in a fresh process for each image; the report records the reuse condition instead of claiming a newly seeded A run.',
          '- Correlated frames within sequences and fixed-checkpoint channel substitution limit generalization. Small paired differences should not be read as causal evidence.',
          '', '**STEP 34 complete — supplemental validation evidence.**', '']

with dest.open('x') as f:
    f.write('\n'.join(lines))
print('STEP34_REPORT.md saved')
