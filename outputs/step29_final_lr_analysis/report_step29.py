#!/usr/bin/env python3
"""Summarize the locked STEP 29 JSON without further model inference."""
import json, math, statistics
from pathlib import Path
from scipy.stats import spearmanr

OUT=Path(__file__).resolve().parent
pose_path=OUT/'pose_comparison.json'
mech_path=OUT/'mechanism_analysis.json'
report_path=OUT/'STEP29_REPORT.md'
if report_path.exists():raise FileExistsError(report_path)
p=json.loads(pose_path.read_text());m=json.loads(mech_path.read_text())
labels=('Initial_STEP27','C_1e-3_STEP27','C_1e-2_STEP28','D_1e-3_STEP27','D_1e-2_STEP28')

def median(a):return statistics.median(a) if a else None
def mean(a):return statistics.mean(a) if a else None
def nfmt(x,d=3):return 'NA' if x is None else f'{x:.{d}f}'
def valid(rows):return [r for r in rows if r['error'] is None]
def summary(label,rows):
    good=valid(rows);n=len(rows)
    return {'total':n,'valid':len(good),'failed':n-len(good),'valid_rate':len(good)/n,
            'failure_rate':(n-len(good))/n,
            'median_translation_cm_valid_only':median([r['translation_cm'] for r in good]),
            'mean_translation_cm_valid_only':mean([r['translation_cm'] for r in good]),
            'median_rotation_deg_valid_only':median([r['rotation_deg'] for r in good]),
            'mean_rotation_deg_valid_only':mean([r['rotation_deg'] for r in good]),
            'accuracy_5cm_5deg':sum(r['translation_cm']<=5 and r['rotation_deg']<=5 for r in good)/n,
            'accuracy_25cm_10deg':sum(r['translation_cm']<=25 and r['rotation_deg']<=10 for r in good)/n}

overall={label:summary(label,p['results'][label]['rows']) for label in labels}
by_seq={label:{seq:summary(label,[r for r in p['results'][label]['rows'] if r['sequence']==seq])
                for seq in ('01','02','04','06')} for label in labels}
paired={}
for method in ('C','D'):
    low=f'{method}_1e-3_STEP27';high=f'{method}_1e-2_STEP28'
    old=p['results'][low]['rows'];new=p['results'][high]['rows']
    assert [r['file'] for r in old]==[r['file'] for r in new]
    rows=[]
    for a,b in zip(old,new):
        row={'file':a['file'],'sequence':a['sequence'],'old_error':a['error'],'new_error':b['error'],
             'old_translation_cm':a['translation_cm'],'new_translation_cm':b['translation_cm'],
             'old_rotation_deg':a['rotation_deg'],'new_rotation_deg':b['rotation_deg'],
             'delta_translation_cm':b['translation_cm']-a['translation_cm'] if a['error'] is None and b['error'] is None else None,
             'delta_rotation_deg':b['rotation_deg']-a['rotation_deg'] if a['error'] is None and b['error'] is None else None}
        rows.append(row)
    both=[r for r in rows if r['delta_translation_cm'] is not None]
    old_mech={r['file']:r for r in m['results'][low]['rows']}
    new_mech={r['file']:r for r in m['results'][high]['rows']}
    dx=[new_mech[r['file']]['scene_coordinate_l2_mean_m']-old_mech[r['file']]['scene_coordinate_l2_mean_m'] for r in both]
    dr=[new_mech[r['file']]['gt_pose_reprojection_objective']-old_mech[r['file']]['gt_pose_reprojection_objective'] for r in both]
    dt=[r['delta_translation_cm'] for r in both]
    corr_sc=spearmanr(dx,dt).statistic if len(both)>2 else None
    corr_reproj=spearmanr(dr,dt).statistic if len(both)>2 else None
    paired[method]={'both_valid':len(both),'translation_improved':sum(r['delta_translation_cm']<0 for r in both),
                    'translation_worsened':sum(r['delta_translation_cm']>0 for r in both),
                    'rotation_improved':sum(r['delta_rotation_deg']<0 for r in both),
                    'rotation_worsened':sum(r['delta_rotation_deg']>0 for r in both),
                    'mean_delta_translation_cm':mean(dt),'median_delta_translation_cm':median(dt),
                    'mean_delta_rotation_deg':mean([r['delta_rotation_deg'] for r in both]),
                    'spearman_delta_scene_distance_vs_delta_translation':corr_sc,
                    'spearman_delta_gt_reprojection_objective_vs_delta_translation':corr_reproj,
                    'rows':rows}
p['summaries']=overall;p['per_sequence_summaries']=by_seq;p['paired_comparison']=paired
pose_path.write_text(json.dumps(p,indent=2,allow_nan=False))

def ms(label,key):
    return mean([r[key] for r in m['results'][label]['rows'] if r.get(key) is not None])

lines=['# STEP 29 — Final LR Pose Evaluation & Mechanism Analysis','',
       '## Evaluation setup and integrity','',
       '- Validation only: manifest locked to sequences 01, 02, 04, 06; 50 frames each (200 total).',
       '- STEP 27 Initial/C/D pose rows were reused after checking manifest and initial checkpoint hashes, '
       'C/D checkpoint SHA256 sidecars, 200 unique ordered frame names, and run configuration. '
       'Only STEP 28 C/D received new pose inference.',
       '- Inference matches `ae_eval.evaluate`: clean images, one repeat, seed 17 reset per method, '
       '`chess_pose_eval.estimate` with the same DSAC* configuration and validity rules.',
       '- All five scene-coordinate and GT-pose reprojection mechanism passes use the same '
       'validation frames; no test data or further training was used.',
       f"- STEP 27 source SHA256: `{p['source_step27_sha256']}`; manifest SHA256: `{p['manifest_sha256']}`.",
       '', '## Pose results', '',
       'Translation is cm; rotation is degrees. Medians and means below use valid estimates only. '
       'Both accuracy denominators include all 200 frames, with failures counted as misses.', '',
       '| Model | Valid / failed | T median / mean | R median / mean | 5cm/5° | 25cm/10° |',
       '|---|---:|---:|---:|---:|---:|']
for label in labels:
    s=overall[label]
    lines.append(f"| {label} | {s['valid']} / {s['failed']} | "
                 f"{nfmt(s['median_translation_cm_valid_only'])} / {nfmt(s['mean_translation_cm_valid_only'])} | "
                 f"{nfmt(s['median_rotation_deg_valid_only'])} / {nfmt(s['mean_rotation_deg_valid_only'])} | "
                 f"{100*s['accuracy_5cm_5deg']:.1f}% | {100*s['accuracy_25cm_10deg']:.1f}% |")
lines += ['', '### By sequence', '',
          '| Model | Seq | Valid / failed | T median / mean | R median / mean | 5cm/5° | 25cm/10° |',
          '|---|---|---:|---:|---:|---:|---:|']
for label in labels:
    for seq,s in by_seq[label].items():
        lines.append(f"| {label} | {seq} | {s['valid']} / {s['failed']} | "
                     f"{nfmt(s['median_translation_cm_valid_only'])} / {nfmt(s['mean_translation_cm_valid_only'])} | "
                     f"{nfmt(s['median_rotation_deg_valid_only'])} / {nfmt(s['mean_rotation_deg_valid_only'])} | "
                     f"{100*s['accuracy_5cm_5deg']:.1f}% | {100*s['accuracy_25cm_10deg']:.1f}% |")
lines += ['', '## Paired LR comparison', '',
          'Deltas below are LR 1e-2 minus LR 1e-3 on the same image; negative is better.', '',
          '| Method | Both valid | T improved / worsened | R improved / worsened | Mean / median ΔT (cm) | Mean ΔR (°) |',
          '|---|---:|---:|---:|---:|---:|']
for method,d in paired.items():
    lines.append(f"| {method} | {d['both_valid']} | {d['translation_improved']} / {d['translation_worsened']} | "
                 f"{d['rotation_improved']} / {d['rotation_worsened']} | "
                 f"{nfmt(d['mean_delta_translation_cm'])} / {nfmt(d['median_delta_translation_cm'])} | "
                 f"{nfmt(d['mean_delta_rotation_deg'])} |")
for method,d in paired.items():
    both=[r for r in d['rows'] if r['delta_translation_cm'] is not None]
    better=sorted(both,key=lambda r:r['delta_translation_cm'])[:3]
    worse=sorted(both,key=lambda r:r['delta_translation_cm'],reverse=True)[:3]
    lines += ['',f'**{method} largest translation improvements:** '+', '.join(f"`{r['file']}` ({r['delta_translation_cm']:+.2f} cm, {r['delta_rotation_deg']:+.2f}°)" for r in better)+'.',
              f'**{method} largest translation regressions:** '+', '.join(f"`{r['file']}` ({r['delta_translation_cm']:+.2f} cm, {r['delta_rotation_deg']:+.2f}°)" for r in worse)+'.']
lines += ['', '## Mechanism', '',
          'Projection input change is mean absolute change after luma mixing and DSAC normalization '
          '`(gray−0.4)/0.25`, relative to the Initial projection. Scene-coordinate change is '
          'Euclidean distance in metres at corresponding 8-pixel output-grid locations relative '
          'to Initial, averaged per frame and then over frames. GT-pose reprojection objective is '
          '`rgb_init_loss`: robust valid-point pixel error plus invalid-point 3D fallback, divided '
          'by **all** output-grid points. It is not raw mean pixel error. GT valid ratio uses depth '
          '0.1–1000 m and error ≤1000 px. GT-pose robust reprojection is the existing '
          '`src.reprojection.reprojection_loss`: valid-point robust pixel errors summed and '
          'divided by all grid points, with no invalid-point fallback.', '',
          '| Model | Projection L1 | Input mean abs | Scene Δ mean (m) | GT-pose objective | GT-pose robust reproj | GT valid ratio | Est-pose inliers / ratio |',
          '|---|---:|---:|---:|---:|---:|---:|---:|']
for label in labels:
    r=m['results'][label]
    cnt=ms(label,'estimated_pose_inlier_count');rat=ms(label,'estimated_pose_inlier_ratio')
    inlier='NOT AVAILABLE' if cnt is None else f'{cnt:.1f} / {rat:.3f}'
    sc=ms(label,'scene_coordinate_l2_mean_m')
    lines.append(f"| {label} | {r['projection_weight_l1_change']:.5f} | "
                 f"{ms(label,'projection_input_mean_abs_change'):.5f} | {nfmt(sc,5)} | "
                 f"{ms(label,'gt_pose_reprojection_objective'):.4f} | "
                 f"{ms(label,'gt_pose_valid_robust_reprojection_loss'):.4f} | "
                 f"{ms(label,'gt_pose_valid_ratio'):.3f} | {inlier} |")
lines += ['', 'Estimated-pose inliers use `chess_pose_eval.inliers`: positive-depth points '
          'with reprojection error <10 px under the estimated pose. The ratio divides by every '
          'scene-coordinate grid point. They are available only for newly inferred STEP 28 poses; '
          'STEP 27 stored neither estimated poses nor scene coordinates.',
          '', '**NOT AVAILABLE:** GT scene-coordinate error. The validation RGB dataset has no '
          '`depth`, `init`, or `eye` GT coordinate directory. Estimated-pose mean reprojection '
          'error is also unavailable for paired LR comparison because STEP 27 poses were not stored.',
          '', '### Intermediate metrics and pose changes', '']
for method,d in paired.items():
    lo=f'{method}_1e-3_STEP27';hi=f'{method}_1e-2_STEP28'
    lines.append(f"- {method}: scene-coordinate distance from Initial changes "
                 f"{ms(lo,'scene_coordinate_l2_mean_m'):.5f} → {ms(hi,'scene_coordinate_l2_mean_m'):.5f} m; "
                 f"GT-pose objective {ms(lo,'gt_pose_reprojection_objective'):.4f} → "
                 f"{ms(hi,'gt_pose_reprojection_objective'):.4f}. "
                 f"Across paired frames, Spearman ρ of changes in scene-coordinate distance "
                 f"versus translation error change is {d['spearman_delta_scene_distance_vs_delta_translation']:.3f}; "
                 f"GT-pose objective change versus translation error change is "
                 f"{d['spearman_delta_gt_reprojection_objective_vs_delta_translation']:.3f}.")
lines += ['', 'These are associations across validation frames, not evidence of causation. '
          'The GT-pose objective and the estimated-pose inlier count use different reference '
          'poses and must not be interpreted as the same reprojection error.',
          '', '## Validation loss definition', '',
          '`ae_runner.py` evaluates each validation image with `rgb_init_loss` under its **GT pose** '
          'and reports the arithmetic mean of the 200 per-image scalar losses at update 100. '
          'Each scalar sums robust reprojection error for valid predictions and the invalid-point '
          'camera-space proxy fallback, then divides by all grid points. This is neither DSAC* '
          'pose loss nor raw mean reprojection error under the estimated pose.', '',
          '## Final decision', '']
for method in ('C','D'):
    lo=overall[f'{method}_1e-3_STEP27'];hi=overall[f'{method}_1e-2_STEP28']
    lines.append(f"- {method}: Δ median translation {hi['median_translation_cm_valid_only']-lo['median_translation_cm_valid_only']:+.3f} cm; "
                 f"Δ 5cm/5° accuracy {(hi['accuracy_5cm_5deg']-lo['accuracy_5cm_5deg'])*100:+.1f} percentage points; "
                 f"Δ 25cm/10° accuracy {(hi['accuracy_25cm_10deg']-lo['accuracy_25cm_10deg'])*100:+.1f} points.")
better=all(overall[f'{x}_1e-2_STEP28']['median_translation_cm_valid_only'] < overall[f'{x}_1e-3_STEP27']['median_translation_cm_valid_only'] and
           overall[f'{x}_1e-2_STEP28']['accuracy_5cm_5deg'] >= overall[f'{x}_1e-3_STEP27']['accuracy_5cm_5deg'] for x in ('C','D'))
decision='PASS' if better else 'HOLD'
lines += ['',f'**{decision}:** '+('Both methods improve median translation without reducing 5cm/5° accuracy.' if better else
          'The larger projection updates do not consistently improve the final pose metrics across C and D.'),
          'This decision applies to the locked 200-frame validation comparison only.', '']
report_path.write_text('\n'.join(lines))
print('Model | T median cm | R median deg | 5cm/5deg | 25cm/10deg | valid')
for label in labels:
    s=overall[label]
    print(f"{label} | {s['median_translation_cm_valid_only']:.3f} | {s['median_rotation_deg_valid_only']:.3f} | "
          f"{100*s['accuracy_5cm_5deg']:.1f}% | {100*s['accuracy_25cm_10deg']:.1f}% | {s['valid']}/200")
print(f'{decision}: pose comparison complete; GT scene coordinates and paired estimated-pose inliers NOT AVAILABLE')
