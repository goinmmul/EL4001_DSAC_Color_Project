#!/usr/bin/env python3
"""Build STEP 30 summaries from precommitted rows; no model inference."""
import hashlib, json, math, statistics
from pathlib import Path

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
CONFIG=OUT/'evaluation_config.json'
ROWS=OUT/'pose_rows.jsonl'
DEST=OUT/'robustness_comparison.json'
REPORT=OUT/'STEP30_REPORT.md'

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def mean(a):return statistics.mean(a) if a else None
def median(a):return statistics.median(a) if a else None
def fmt(x,d=2):return 'NA' if x is None else f'{x:.{d}f}'

def summary(rows):
    good=[r for r in rows if r['error'] is None]
    n=len(rows)
    return {'total':n,'valid':len(good),'failed':n-len(good),
            'valid_rate':len(good)/n,'failure_rate':(n-len(good))/n,
            'median_translation_cm_valid_only':median([r['translation_cm'] for r in good]),
            'mean_translation_cm_valid_only':mean([r['translation_cm'] for r in good]),
            'median_rotation_deg_valid_only':median([r['rotation_deg'] for r in good]),
            'mean_rotation_deg_valid_only':mean([r['rotation_deg'] for r in good]),
            'accuracy_5cm_5deg':sum(r['translation_cm']<=5 and r['rotation_deg']<=5 for r in good)/n,
            'accuracy_25cm_10deg':sum(r['translation_cm']<=25 and r['rotation_deg']<=10 for r in good)/n}

def pair(a,b):
    assert [r['file'] for r in a]==[r['file'] for r in b]
    rows=[]
    for x,y in zip(a,b):
        both=x['error'] is None and y['error'] is None
        rows.append({'file':x['file'],'sequence':x['sequence'],
                     'reference_error':x['error'],'comparison_error':y['error'],
                     'reference_translation_cm':x['translation_cm'],
                     'comparison_translation_cm':y['translation_cm'],
                     'delta_translation_cm':y['translation_cm']-x['translation_cm'] if both else None,
                     'reference_rotation_deg':x['rotation_deg'],
                     'comparison_rotation_deg':y['rotation_deg'],
                     'delta_rotation_deg':y['rotation_deg']-x['rotation_deg'] if both else None,
                     'reference_success_5cm_5deg':x['error'] is None and x['translation_cm']<=5 and x['rotation_deg']<=5,
                     'comparison_success_5cm_5deg':y['error'] is None and y['translation_cm']<=5 and y['rotation_deg']<=5})
    both=[r for r in rows if r['delta_translation_cm'] is not None]
    return {'both_valid':len(both),
            'mean_paired_delta_translation_cm':mean([r['delta_translation_cm'] for r in both]),
            'median_paired_delta_translation_cm':median([r['delta_translation_cm'] for r in both]),
            'mean_paired_delta_rotation_deg':mean([r['delta_rotation_deg'] for r in both]),
            'median_paired_delta_rotation_deg':median([r['delta_rotation_deg'] for r in both]),
            'translation_improved':sum(r['delta_translation_cm']<0 for r in both),
            'translation_worsened':sum(r['delta_translation_cm']>0 for r in both),
            'rotation_improved':sum(r['delta_rotation_deg']<0 for r in both),
            'rotation_worsened':sum(r['delta_rotation_deg']>0 for r in both),
            'success_5cm_5deg_gained':sum(not r['reference_success_5cm_5deg'] and r['comparison_success_5cm_5deg'] for r in rows),
            'success_5cm_5deg_lost':sum(r['reference_success_5cm_5deg'] and not r['comparison_success_5cm_5deg'] for r in rows),
            'rows':rows}

def main():
    if DEST.exists() or REPORT.exists():raise FileExistsError('STEP 30 final artifact already exists')
    cfg=json.loads(CONFIG.read_text())
    assert sha(CONFIG)==(OUT/'evaluation_config.json.sha256').read_text().strip()
    assert sha(ROOT/cfg['paths']['clean_source'])==cfg['sha256']['clean_source']
    clean=json.loads((ROOT/cfg['paths']['clean_source']).read_text())
    labels=cfg['models'];conditions=[c['id'] for c in cfg['conditions']]
    clean_rows={label:clean['results']['Initial_STEP27' if label=='Initial' else
        label+('_STEP27' if label.endswith('1e-3') else '_STEP28')]['rows'] for label in labels}
    names=[r['file'] for r in clean_rows['Initial']]
    assert len(names)==200 and len(set(names))==200
    rows=[json.loads(x,parse_constant=lambda s: (_ for _ in ()).throw(ValueError(s))) for x in ROWS.read_text().splitlines()]
    assert len(rows)==cfg['new_pose_inferences']==6000
    perturb_rows={c:{label:[] for label in labels} for c in conditions}
    for j,row in enumerate(rows):
        cond=conditions[j//1000];frame=j//5%200;label=labels[j%5]
        assert (row['condition'],row['frame_index'],row['model'],row['file'])==(cond,frame,label,names[frame])
        assert row['error'] is not None or (math.isfinite(row['translation_cm']) and math.isfinite(row['rotation_deg']))
        perturb_rows[cond][label].append(row)
    summaries={'clean':{label:summary(clean_rows[label]) for label in labels}}
    sequences={'clean':{label:{seq:summary([r for r in clean_rows[label] if r['sequence']==seq]) for seq in cfg['sequences']} for label in labels}}
    paired_clean={};paired_initial={};paired_lr={}
    paired_clean_by_sequence={};paired_initial_by_sequence={};paired_lr_by_sequence={}
    for cond in conditions:
        summaries[cond]={label:summary(perturb_rows[cond][label]) for label in labels}
        sequences[cond]={label:{seq:summary([r for r in perturb_rows[cond][label] if r['sequence']==seq]) for seq in cfg['sequences']} for label in labels}
        paired_clean[cond]={label:pair(clean_rows[label],perturb_rows[cond][label]) for label in labels}
        paired_initial[cond]={label:pair(perturb_rows[cond]['Initial'],perturb_rows[cond][label]) for label in labels if label!='Initial'}
        paired_lr[cond]={method:pair(perturb_rows[cond][method+'_1e-3'],perturb_rows[cond][method+'_1e-2']) for method in ('C','D')}
        paired_clean_by_sequence[cond]={label:{seq:pair([r for r in clean_rows[label] if r['sequence']==seq],
                                                         [r for r in perturb_rows[cond][label] if r['sequence']==seq])
                                                      for seq in cfg['sequences']} for label in labels}
        paired_initial_by_sequence[cond]={label:{seq:pair([r for r in perturb_rows[cond]['Initial'] if r['sequence']==seq],
                                                           [r for r in perturb_rows[cond][label] if r['sequence']==seq])
                                                        for seq in cfg['sequences']} for label in labels if label!='Initial'}
        paired_lr_by_sequence[cond]={method:{seq:pair([r for r in perturb_rows[cond][method+'_1e-3'] if r['sequence']==seq],
                                                        [r for r in perturb_rows[cond][method+'_1e-2'] if r['sequence']==seq])
                                                     for seq in cfg['sequences']} for method in ('C','D')}
    degradation={}
    for cond in conditions:
        degradation[cond]={}
        for label in labels:
            clean_s=summaries['clean'][label];pert_s=summaries[cond][label]
            degradation[cond][label]={
                'delta_median_translation_cm':pert_s['median_translation_cm_valid_only']-clean_s['median_translation_cm_valid_only'] if pert_s['median_translation_cm_valid_only'] is not None else None,
                'delta_mean_translation_cm':pert_s['mean_translation_cm_valid_only']-clean_s['mean_translation_cm_valid_only'] if pert_s['mean_translation_cm_valid_only'] is not None else None,
                'delta_median_rotation_deg':pert_s['median_rotation_deg_valid_only']-clean_s['median_rotation_deg_valid_only'] if pert_s['median_rotation_deg_valid_only'] is not None else None,
                'delta_mean_rotation_deg':pert_s['mean_rotation_deg_valid_only']-clean_s['mean_rotation_deg_valid_only'] if pert_s['mean_rotation_deg_valid_only'] is not None else None,
                'drop_accuracy_5cm_5deg_pp':100*(clean_s['accuracy_5cm_5deg']-pert_s['accuracy_5cm_5deg']),
                'drop_accuracy_25cm_10deg_pp':100*(clean_s['accuracy_25cm_10deg']-pert_s['accuracy_25cm_10deg']),
                'rise_failure_rate_pp':100*(pert_s['failure_rate']-clean_s['failure_rate'])}
    result={'evaluation_config_sha256':sha(CONFIG),'clean_source_sha256':cfg['sha256']['clean_source'],
            'precommitted_new_conditions':cfg['conditions'],'new_inference_count':6000,
            'clean_reused':True,'summaries':summaries,'per_sequence':sequences,
            'clean_degradation':degradation,'paired_clean_to_perturbed':paired_clean,
            'paired_initial_to_model_under_perturbation':paired_initial,
            'paired_lr_under_perturbation':paired_lr,
            'paired_clean_to_perturbed_by_sequence':paired_clean_by_sequence,
            'paired_initial_to_model_by_sequence':paired_initial_by_sequence,
            'paired_lr_by_sequence':paired_lr_by_sequence,
            'perturbed_rows':perturb_rows}
    with DEST.open('x') as f:json.dump(result,f,indent=2,allow_nan=False)
    lines=['# STEP 30 — Final Photometric Robustness Evaluation','',
           '## Fixed setup','',
           '- These six perturbations were newly precommitted for STEP 30 after confirming that the prior plan did not record severity values. No condition was changed after results were observed.',
           f"- Configuration SHA256: `{sha(CONFIG)}`. Clean source SHA256: `{cfg['sha256']['clean_source']}`.",
           '- Validation only: the same 200 frames (50 each from sequences 01, 02, 04, 06), seed 17, one repeat, and the same DSAC* pose configuration as STEP 29.',
           '- Clean rows are reused from STEP 29; six conditions × five models × 200 frames = 6,000 new pose inferences.',
           '- RGB float [0,1] perturbation occurs before RGB Projection and DSAC normalization. Conditions are applied independently, then clipped to [0,1].',
           '- Brightness factors: 0.7 and 1.3, multiplied into RGB. Contrast factors: 0.7 and 1.3 around 0.5. Channel gain warm: [1.2,1.0,0.8]; cool: [0.8,1.0,1.2].',
           '', '## Absolute pose performance','',
           'Medians and means use valid poses only. Accuracy denominators include failures. Translation is cm; rotation is degrees.', '',
           '| Condition | Model | Valid / failed | T median / mean | R median / mean | 5cm/5° | 25cm/10° |',
           '|---|---|---:|---:|---:|---:|---:|']
    for cond in ['clean']+conditions:
        for label in labels:
            s=summaries[cond][label]
            lines.append(f"| {cond} | {label} | {s['valid']} / {s['failed']} | "
                         f"{fmt(s['median_translation_cm_valid_only'])} / {fmt(s['mean_translation_cm_valid_only'])} | "
                         f"{fmt(s['median_rotation_deg_valid_only'])} / {fmt(s['mean_rotation_deg_valid_only'])} | "
                         f"{100*s['accuracy_5cm_5deg']:.1f}% | {100*s['accuracy_25cm_10deg']:.1f}% |")
    lines += ['', '## Clean-relative degradation','',
              'Positive error deltas and positive accuracy drops indicate worse performance. These are aggregate differences; per-frame paired deltas are in JSON.', '',
              '| Condition | Model | ΔT median / mean (cm) | ΔR median / mean (°) | 5cm/5° drop (pp) | 25cm/10° drop (pp) | Failure rise (pp) |',
              '|---|---|---:|---:|---:|---:|---:|']
    for cond in conditions:
        for label in labels:
            d=degradation[cond][label]
            lines.append(f"| {cond} | {label} | {fmt(d['delta_median_translation_cm'])} / {fmt(d['delta_mean_translation_cm'])} | "
                         f"{fmt(d['delta_median_rotation_deg'])} / {fmt(d['delta_mean_rotation_deg'])} | "
                         f"{d['drop_accuracy_5cm_5deg_pp']:+.1f} | {d['drop_accuracy_25cm_10deg_pp']:+.1f} | {d['rise_failure_rate_pp']:+.1f} |")
    lines += ['', '## Paired comparisons and sequence effects','',
              'Paired mean ΔT below compares a model with Initial **under the same perturbation**; negative means the model has lower translation error. Gain/loss counts compare clean with perturbed 5cm/5° success on the same frame.', '',
              '| Condition | Model | Perturbed 25cm/10° vs Initial (pp) | Paired mean ΔT vs Initial (cm) | Clean success gained / lost |',
              '|---|---|---:|---:|---:|']
    for cond in conditions:
        for label in labels[1:]:
            delta=100*(summaries[cond][label]['accuracy_25cm_10deg']-summaries[cond]['Initial']['accuracy_25cm_10deg'])
            a=paired_initial[cond][label];b=paired_clean[cond][label]
            lines.append(f"| {cond} | {label} | {delta:+.1f} | {fmt(a['mean_paired_delta_translation_cm'])} | "
                         f"{b['success_5cm_5deg_gained']} / {b['success_5cm_5deg_lost']} |")
    lines += ['', '### Sequence-level results','',
              'The table gives 25cm/10° accuracy; all sequence-level median/mean errors, valid/failure rates, and paired frame records are in `robustness_comparison.json`.', '',
              '| Condition | Model | Seq 01 | Seq 02 | Seq 04 | Seq 06 |',
              '|---|---|---:|---:|---:|---:|']
    for cond in conditions:
        for label in labels:
            a=[100*sequences[cond][label][seq]['accuracy_25cm_10deg'] for seq in cfg['sequences']]
            lines.append(f"| {cond} | {label} | "+' | '.join(f'{x:.1f}%' for x in a)+' |')
    lines += ['', '## Interpretation and decision','']
    for cond in conditions:
        initial=summaries[cond]['Initial']
        leaders=[label for label in labels[1:] if summaries[cond][label]['accuracy_25cm_10deg']>initial['accuracy_25cm_10deg']]
        lines.append(f"- {cond}: Initial 25cm/10°={100*initial['accuracy_25cm_10deg']:.1f}%; "
                     f"models above Initial: {', '.join(leaders) if leaders else 'none'}.")
    # A robust-gain claim requires consistent improvement in both absolute
    # perturbed accuracy and clean-relative degradation across all six settings.
    robust=[]
    for label in labels[1:]:
        if all(summaries[c][label]['accuracy_25cm_10deg']>=summaries[c]['Initial']['accuracy_25cm_10deg'] and
               degradation[c][label]['drop_accuracy_25cm_10deg_pp']<=degradation[c]['Initial']['drop_accuracy_25cm_10deg_pp']
               for c in conditions):robust.append(label)
    verdict='PASS' if robust else 'HOLD'
    lines += ['', f"**{verdict}:** "+(f"Consistent 25cm/10° absolute and clean-relative gains in all six conditions: {', '.join(robust)}." if robust else
              'No learned projection shows a consistent 25cm/10° absolute and clean-relative gain over Initial in all six conditions.'),
              'A gain confined to one perturbation is not interpreted as a general robustness improvement. These synthetic changes do not establish real day/night generalization. The study uses one training seed.', '']
    with REPORT.open('x') as f:f.write('\n'.join(lines))
    print('Condition | Initial | C 1e-3 | C 1e-2 | D 1e-3 | D 1e-2 (25cm/10deg)')
    for cond in conditions:
        print(cond+' | '+' | '.join(f"{100*summaries[cond][label]['accuracy_25cm_10deg']:.1f}%" for label in labels))
    print(f'{verdict}: robustness conclusion; clean reused, 6000 new inferences')

if __name__=='__main__':main()
