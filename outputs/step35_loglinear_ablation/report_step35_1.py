#!/usr/bin/env python3
"""Read-only STEP35.1 result aggregation and report; no pose inference."""
import hashlib,json,math,statistics
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
BASE=Path(__file__).resolve().parent
OUT=BASE/'step35_1'
DEST=OUT/'loglinear_comparison.json'
REPORT=BASE/'STEP35_1_REPORT.md'

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,obj):
    with p.open('x') as f:json.dump(obj,f,indent=2,allow_nan=False);f.write('\n')
def summary(rows):
    good=[r for r in rows if r['error'] is None];n=len(rows)
    def mean(k):return statistics.mean(r[k] for r in good) if good else None
    def med(k):return statistics.median(r[k] for r in good) if good else None
    return {'total':n,'valid':len(good),'failed':n-len(good),'valid_rate':len(good)/n,'failure_rate':1-len(good)/n,
            'median_translation_cm_valid_only':med('translation_cm'),'mean_translation_cm_valid_only':mean('translation_cm'),
            'median_rotation_deg_valid_only':med('rotation_deg'),'mean_rotation_deg_valid_only':mean('rotation_deg'),
            'accuracy_5cm_5deg':sum(r['translation_cm']<=5 and r['rotation_deg']<=5 for r in good)/n,
            'accuracy_25cm_10deg':sum(r['translation_cm']<=25 and r['rotation_deg']<=10 for r in good)/n}
def pair(a,b):
    assert [r['file'] for r in a]==[r['file'] for r in b]
    rows=[]
    for x,y in zip(a,b):
        both=x['error'] is None and y['error'] is None
        rows.append({'file':x['file'],'sequence':x['sequence'],
                     'reference_error':x['error'],'comparison_error':y['error'],
                     'delta_translation_cm':y['translation_cm']-x['translation_cm'] if both else None,
                     'delta_rotation_deg':y['rotation_deg']-x['rotation_deg'] if both else None,
                     'delta_5cm_5deg_success':int(y['error'] is None and y['translation_cm']<=5 and y['rotation_deg']<=5)-int(x['error'] is None and x['translation_cm']<=5 and x['rotation_deg']<=5),
                     'delta_25cm_10deg_success':int(y['error'] is None and y['translation_cm']<=25 and y['rotation_deg']<=10)-int(x['error'] is None and x['translation_cm']<=25 and x['rotation_deg']<=10)})
    both=[r for r in rows if r['delta_translation_cm'] is not None]
    return {'both_valid':len(both),'mean_delta_translation_cm':statistics.mean(r['delta_translation_cm'] for r in both) if both else None,
            'median_delta_translation_cm':statistics.median(r['delta_translation_cm'] for r in both) if both else None,
            'mean_delta_rotation_deg':statistics.mean(r['delta_rotation_deg'] for r in both) if both else None,
            'translation_improved':sum(r['delta_translation_cm']<0 for r in both),
            'translation_worsened':sum(r['delta_translation_cm']>0 for r in both),
            'accuracy_5cm_5deg_delta_pp':100*sum(r['delta_5cm_5deg_success'] for r in rows)/len(rows),
            'accuracy_25cm_10deg_delta_pp':100*sum(r['delta_25cm_10deg_success'] for r in rows)/len(rows),
            'rows':rows}
def fmt(x,n=2):return 'NA' if x is None else f'{x:.{n}f}'

def main():
    if DEST.exists() or REPORT.exists():raise FileExistsError('STEP35.1 final output exists')
    cfg=json.loads((BASE/'evaluation_config.json').read_text())
    run=json.loads((OUT/'evaluation_run_config.json').read_text())
    audit=json.loads((OUT/'training_audit.json').read_text())
    stats=json.loads((BASE/'calibration_stats.json').read_text())
    assert audit['completed_updates']==100 and audit['cnn_state_entries_changed']==0
    assert sha(BASE/'evaluation_config.json')==run['parent_config_sha256']==audit['config_sha256']
    assert sha(BASE/'calibration_stats.json')==run['calibration_sha256']==audit['calibration_sha256']
    assert sha(OUT/'checkpoint_00000100.pt')==run['checkpoint_sha256']==audit['checkpoint_sha256']
    step34path=ROOT/'outputs/step34_fixed_color_ablation/fixed_color_comparison.json'
    step30path=ROOT/'outputs/step30_photometric_robustness/robustness_comparison.json'
    assert sha(step34path)==run['source_step34_sha256'] and sha(step30path)==run['source_step30_sha256']
    step34=json.loads(step34path.read_text());step30=json.loads(step30path.read_text())
    names=[r['file'] for r in step34['results']['Initial']['rows']]
    assert len(names)==len(set(names))==200
    rows=[json.loads(x) for x in (OUT/'pose_rows.jsonl').read_text().splitlines()]
    assert len(rows)==1600
    conds=['clean']+[x['id'] for x in cfg['photometric_conditions']]
    expected=[('clean','E0')]*200+[('clean','E')]*200+[(c,'E') for c in conds[1:] for _ in range(200)]
    for i,(r,(c,m)) in enumerate(zip(rows,expected)):
        assert (r['condition'],r['model'],r['file'],r['frame_index'])==(c,m,names[i%200],i%200)
        if r['error'] is None:assert math.isfinite(r['translation_cm']) and math.isfinite(r['rotation_deg'])
    clean={m:step34['results'][m]['rows'] for m in ('A','B-R','B-G','B-B','Initial','C','D')}
    clean['E0']=rows[:200];clean['E']=rows[200:400]
    for r in clean.values():assert [x['file'] for x in r]==names
    d_pert={c:step30['perturbed_rows'][c]['D_1e-3'] for c in conds[1:]}
    e_pert={c:rows[400+j*200:600+j*200] for j,c in enumerate(conds[1:])}
    for c in conds[1:]:
        assert [x['file'] for x in d_pert[c]]==names==[x['file'] for x in e_pert[c]]
    clean_summary={m:summary(r) for m,r in clean.items()}
    per_seq={m:{s:summary([r for r in clean[m] if r['sequence']==s]) for s in ('01','02','04','06')} for m in clean}
    pert_summary={c:{m:summary(r) for m,r in (('D',d_pert[c]),('E',e_pert[c]))} for c in conds[1:]}
    pert_seq={c:{m:{s:summary([r for r in rr if r['sequence']==s]) for s in ('01','02','04','06')} for m,rr in (('D',d_pert[c]),('E',e_pert[c]))} for c in conds[1:]}
    degradation={c:{m:{'drop_5cm_5deg_pp':100*(clean_summary[m]['accuracy_5cm_5deg']-pert_summary[c][m]['accuracy_5cm_5deg']),
                     'drop_25cm_10deg_pp':100*(clean_summary[m]['accuracy_25cm_10deg']-pert_summary[c][m]['accuracy_25cm_10deg']),
                     'delta_mean_translation_cm':pert_summary[c][m]['mean_translation_cm_valid_only']-clean_summary[m]['mean_translation_cm_valid_only'],
                     'delta_mean_rotation_deg':pert_summary[c][m]['mean_rotation_deg_valid_only']-clean_summary[m]['mean_rotation_deg_valid_only']} for m in ('D','E')} for c in conds[1:]}
    paired_de={c:pair(clean['D'],clean['E']) if c=='clean' else pair(d_pert[c],e_pert[c]) for c in conds}
    paired_e0e=pair(clean['E0'],clean['E'])
    avg={m:{'accuracy_5cm_5deg':statistics.mean(pert_summary[c][m]['accuracy_5cm_5deg'] for c in conds[1:]),
            'accuracy_25cm_10deg':statistics.mean(pert_summary[c][m]['accuracy_25cm_10deg'] for c in conds[1:])} for m in ('D','E')}
    result={'status':'COMPLETE','provenance':run,'old_hold_audit_sha256':sha(BASE/'training_audit.json'),
            'new_training_audit_sha256':sha(OUT/'training_audit.json'),'new_pose_inferences':1600,
            'definitions':{'pose':'same chess_pose_eval estimate/error_metrics as STEP29/30/34; all frames in accuracy denominator',
                'paired':'comparison minus reference on same image; negative error delta and positive accuracy delta mean improvement',
                'degradation':'model perturbed metric relative to its own clean metric; positive accuracy drop means worse',
                'mean_six':'arithmetic mean of six fixed perturbation accuracies, excluding clean'},
            'clean_summaries':clean_summary,'clean_per_sequence':per_seq,
            'perturbed_summaries':pert_summary,'perturbed_per_sequence':pert_seq,
            'clean_relative_degradation':degradation,'paired_D_to_E':paired_de,
            'paired_E0_to_E_clean':paired_e0e,'six_condition_mean':avg,
            'new_rows':{'E0_clean':clean['E0'],'E_clean':clean['E'],'E_perturbed':e_pert}}
    save(DEST,result)
    lines=['# STEP 35.1 — Method E Resumption and Validation', '',
           '**Status: COMPLETE, post-Test validation supplement.** The original STEP 35 HOLD record is preserved at [training_audit.json](training_audit.json); this resumption has separate [preflight](step35_1/preflight_audit.json), [training audit](step35_1/training_audit.json), [checkpoint sidecar](step35_1/checkpoint_00000100.pt.sha256), [inference config](step35_1/evaluation_run_config.json), and [result JSON](step35_1/loglinear_comparison.json). No Test data were accessed. STEP 31 selection and results were not changed.', '',
           '## Fixed method and provenance','',
           '- Method E uses `F=Σ softmax(logits)_c log(I_c+1/255)` and `gray_E=clip(mu_D+(F−mu_E)σ_D/σ_E,0,1)` followed by `(gray_E−0.4)/0.25`. The same initial weights as D do not produce the same initial image. Calibration uses all pixels of 3,400 training images only and was reused unchanged. See [config](evaluation_config.json) and [calibration](calibration_stats.json).',
           '- [Clement et al., Section III-B](https://arxiv.org/html/1904.01080v5) motivate weighted log responses; their image-pair rescaling and matchability training differ from this single-image DSAC* adaptation. This is not a reproduction of their full method.',
           f"- Locked config SHA256 `{sha(BASE/'evaluation_config.json')}`; calibration SHA256 `{sha(BASE/'calibration_stats.json')}`; initial checkpoint SHA256 `{cfg['sha256']['initial']}`; E checkpoint SHA256 `{audit['checkpoint_sha256']}`; manifest SHA256 `{cfg['manifest_sha256']}`.",
           '- Corrected integrity check requires matching dtype and exact tensor equality after moving the actual CNN state to the reference device. Full preflight reran and passed before training. The original HOLD attempt had 0 updates; this separate run completed the single fixed 100-update E setting.', '',
           '## Training integrity','',
           f"- Adam LR 1e-3, seed 17, 100 updates, native DSAC* pose loss, frozen CNN, same 100 training image names and order as STEP26 D. CNN state entries changed: **{audit['cnn_state_entries_changed']}**. NaN/Inf count: **{audit['nan_inf_count']}**.",
           f"- RGB weights: `(0.299, 0.587, 0.114)` → `{tuple(round(x,6) for x in audit['final_rgb_weights'])}`; L1 change `{audit['rgb_weight_l1_change']:.6f}`. First/last training loss `{audit['first_training_loss']:.4f}` / `{audit['last_training_loss']:.4f}`; gradient norm min/mean/max `{audit['gradient_norm_min']:.6f}` / `{audit['gradient_norm_mean']:.6f}` / `{audit['gradient_norm_max']:.6f}`. GT-pose validation objective at update 100: `{audit['validation_loss_gt_pose_objective']:.4f}`. This validation scalar is not the native D/E pose training loss.",
           '- New inference: E0 clean 200, E clean 200, E under six fixed perturbations 1,200 = **1,600**. Existing A/B/Initial/C/D clean and D photometric rows were hash-verified and reused.', '',
           '## A–E clean validation','',
           'Same 200 frames, 50 each from Chess sequences 01/02/04/06. Medians/means use valid poses only; failures count as misses in both accuracies. A is official PIL grayscale; Initial is continuous float luma.', '',
           '| Method | Valid / failed | T median / mean (cm) | R median / mean (°) | 5cm/5° | 25cm/10° |',
           '|---|---:|---:|---:|---:|---:|']
    for m in ('A','B-R','B-G','B-B','Initial','C','D','E0','E'):
        s=clean_summary[m]
        lines.append(f"| {m} | {s['valid']} / {s['failed']} | {fmt(s['median_translation_cm_valid_only'])} / {fmt(s['mean_translation_cm_valid_only'])} | {fmt(s['median_rotation_deg_valid_only'])} / {fmt(s['mean_rotation_deg_valid_only'])} | {100*s['accuracy_5cm_5deg']:.1f}% | {100*s['accuracy_25cm_10deg']:.1f}% |")
    lines += ['', '## D versus E under fixed photometric conditions','',
              'Absolute perturbed accuracy is separate from the drop relative to each model’s own clean accuracy. Positive drops mean degradation. Full median/mean errors, failure rates, sequence summaries and frame-level pairs are in [loglinear_comparison.json](step35_1/loglinear_comparison.json).', '',
              '| Condition | D 5cm/5° | E 5cm/5° | D 25cm/10° | E 25cm/10° | D / E clean-relative 25cm/10° drop (pp) |',
              '|---|---:|---:|---:|---:|---:|']
    for c in conds[1:]:
        ds=pert_summary[c]['D'];es=pert_summary[c]['E'];dd=degradation[c]
        lines.append(f"| {c} | {100*ds['accuracy_5cm_5deg']:.1f}% | {100*es['accuracy_5cm_5deg']:.1f}% | {100*ds['accuracy_25cm_10deg']:.1f}% | {100*es['accuracy_25cm_10deg']:.1f}% | {dd['D']['drop_25cm_10deg_pp']:+.1f} / {dd['E']['drop_25cm_10deg_pp']:+.1f} |")
    lines += ['', '### Sequence-level D/E 25cm/10° accuracy', '',
              '| Condition | Model | Seq 01 | Seq 02 | Seq 04 | Seq 06 |',
              '|---|---|---:|---:|---:|---:|']
    for m in ('D','E0','E'):
        ss=per_seq[m]
        lines.append(f"| clean | {m} | "+' | '.join(f"{100*ss[s]['accuracy_25cm_10deg']:.1f}%" for s in ('01','02','04','06'))+' |')
    for c in conds[1:]:
        for m in ('D','E'):
            ss=pert_seq[c][m]
            lines.append(f"| {c} | {m} | "+' | '.join(f"{100*ss[s]['accuracy_25cm_10deg']:.1f}%" for s in ('01','02','04','06'))+' |')
    lines += ['', f"Six-condition mean 5cm/5° accuracy: D `{100*avg['D']['accuracy_5cm_5deg']:.3f}%`, E `{100*avg['E']['accuracy_5cm_5deg']:.3f}%`. Six-condition mean 25cm/10° accuracy: D `{100*avg['D']['accuracy_25cm_10deg']:.3f}%`, E `{100*avg['E']['accuracy_25cm_10deg']:.3f}%`.", '',
              '## Paired comparisons','',
              'D→E means E minus D on the same image and condition. E0→E means trained E minus its own untrained log-linear start on clean images.', '',
              '| Pair | Both valid | Mean ΔT (cm) | Mean ΔR (°) | 5cm/5° Δ (pp) | 25cm/10° Δ (pp) |',
              '|---|---:|---:|---:|---:|---:|']
    for label,p in [('E0→E clean',paired_e0e)]+[(f'D→E {c}',paired_de[c]) for c in conds]:
        lines.append(f"| {label} | {p['both_valid']} | {fmt(p['mean_delta_translation_cm'])} | {fmt(p['mean_delta_rotation_deg'])} | {p['accuracy_5cm_5deg_delta_pp']:+.1f} | {p['accuracy_25cm_10deg_delta_pp']:+.1f} |")
    e0=clean_summary['E0'];e=clean_summary['E'];d=clean_summary['D']
    lines += ['', '## RQ1-2 conclusion and limits','',
              f"- Under the same pose-level supervision and fixed 100-update budget, D clean 25cm/10° is `{100*d['accuracy_25cm_10deg']:.1f}%` and E is `{100*e['accuracy_25cm_10deg']:.1f}%`; E0 is `{100*e0['accuracy_25cm_10deg']:.1f}%`. These are descriptive results for the one frozen CNN and seed.",
              '- The initial D and E input distributions and per-image values differ despite equal initial weights. E0→E isolates weight training within the log-linear transform on clean validation; D→E also changes the transform and its fixed calibration. Neither paired association proves a general causal advantage of log-linear processing.',
              '- E0 was evaluated on clean frames only, so D/E photometric differences cannot be attributed to E weight learning alone. The six perturbations are synthetic, and the validation frames come from one Chess scene and temporally related training sequences. No Test inference, new hyperparameter search or further model training was performed.', '',
              '**STEP 35.1 complete; STEP 31 Test record unchanged.**','']
    with REPORT.open('x') as f:f.write('\n'.join(lines))
    print('PASS STEP35.1 comparison and report saved')

if __name__=='__main__':main()
