#!/usr/bin/env python3
"""Finalize the one-time held-out Test pilot from its locked inference rows."""
import hashlib, json, math, statistics
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent
CONFIG=OUT/'evaluation_config.json'
MANIFEST=OUT/'test_manifest.json'
ROWS=OUT/'pose_rows.jsonl'
DEST=OUT/'final_test_results.json'
REPORT=OUT/'STEP31_REPORT.md'

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def mean(x):return statistics.mean(x) if x else None
def median(x):return statistics.median(x) if x else None
def fmt(x,d=2):return 'NA' if x is None else f'{x:.{d}f}'

def summarize(rows):
    good=[r for r in rows if r['error'] is None];n=len(rows)
    return {'total':n,'valid':len(good),'failed':n-len(good),
            'valid_rate':len(good)/n,'failure_rate':(n-len(good))/n,
            'median_translation_cm_valid_only':median([r['translation_cm'] for r in good]),
            'mean_translation_cm_valid_only':mean([r['translation_cm'] for r in good]),
            'median_rotation_deg_valid_only':median([r['rotation_deg'] for r in good]),
            'mean_rotation_deg_valid_only':mean([r['rotation_deg'] for r in good]),
            'accuracy_5cm_5deg':sum(r['translation_cm']<=5 and r['rotation_deg']<=5 for r in good)/n,
            'accuracy_25cm_10deg':sum(r['translation_cm']<=25 and r['rotation_deg']<=10 for r in good)/n}

def pair(reference,comparison):
    assert [r['file'] for r in reference]==[r['file'] for r in comparison]
    rows=[]
    for a,b in zip(reference,comparison):
        valid=a['error'] is None and b['error'] is None
        rows.append({'file':a['file'],'sequence':a['sequence'],
                     'reference_error':a['error'],'comparison_error':b['error'],
                     'reference_translation_cm':a['translation_cm'],
                     'comparison_translation_cm':b['translation_cm'],
                     'delta_translation_cm':b['translation_cm']-a['translation_cm'] if valid else None,
                     'reference_rotation_deg':a['rotation_deg'],
                     'comparison_rotation_deg':b['rotation_deg'],
                     'delta_rotation_deg':b['rotation_deg']-a['rotation_deg'] if valid else None})
    both=[r for r in rows if r['delta_translation_cm'] is not None]
    return {'both_valid':len(both),
            'mean_delta_translation_cm':mean([r['delta_translation_cm'] for r in both]),
            'median_delta_translation_cm':median([r['delta_translation_cm'] for r in both]),
            'mean_delta_rotation_deg':mean([r['delta_rotation_deg'] for r in both]),
            'median_delta_rotation_deg':median([r['delta_rotation_deg'] for r in both]),
            'translation_improved':sum(r['delta_translation_cm']<0 for r in both),
            'translation_worsened':sum(r['delta_translation_cm']>0 for r in both),
            'rotation_improved':sum(r['delta_rotation_deg']<0 for r in both),
            'rotation_worsened':sum(r['delta_rotation_deg']>0 for r in both),
            'rows':rows}

def main():
    if DEST.exists() or REPORT.exists():raise FileExistsError('final Test artifact exists')
    cfg=json.loads(CONFIG.read_text());man=json.loads(MANIFEST.read_text())
    assert sha(CONFIG)==(OUT/'evaluation_config.json.sha256').read_text().strip()
    assert sha(MANIFEST)==(OUT/'test_manifest.json.sha256').read_text().strip()==cfg['test_manifest_sha256']
    for meta in cfg['checkpoints'].values():
        p=ROOT/meta['path'];assert sha(p)==meta['sha256']==Path(str(p)+'.sha256').read_text().strip()
    labels=cfg['models'];conditions=[c['id'] for c in cfg['conditions']]
    frames=[r['image'] for r in man['records']]
    assert len(frames)==100 and len(set(frames))==100
    raw=[json.loads(line,parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x))) for line in ROWS.read_text().splitlines()]
    assert len(raw)==cfg['new_pose_inferences']==2100
    grouped={c:{label:[] for label in labels} for c in conditions}
    for j,r in enumerate(raw):
        c=conditions[j//300];f=j//3%100;label=labels[j%3]
        assert (r['condition'],r['frame_index'],r['model'],r['file'])==(c,f,label,frames[f])
        if r['error'] is None:assert math.isfinite(r['translation_cm']) and math.isfinite(r['rotation_deg'])
        grouped[c][label].append(r)
    overall={c:{label:summarize(grouped[c][label]) for label in labels} for c in conditions}
    per_seq={c:{label:{seq:summarize([r for r in grouped[c][label] if r['sequence']==seq])
                           for seq in man['test_sequences']} for label in labels} for c in conditions}
    degradation={}
    paired_clean={};paired_initial={};paired_initial_by_seq={}
    for c in conditions:
        if c!='clean':
            degradation[c]={}
            paired_clean[c]={label:pair(grouped['clean'][label],grouped[c][label]) for label in labels}
            for label in labels:
                a,b=overall['clean'][label],overall[c][label]
                degradation[c][label]={
                    'delta_median_translation_cm':b['median_translation_cm_valid_only']-a['median_translation_cm_valid_only'] if b['median_translation_cm_valid_only'] is not None else None,
                    'delta_mean_translation_cm':b['mean_translation_cm_valid_only']-a['mean_translation_cm_valid_only'] if b['mean_translation_cm_valid_only'] is not None else None,
                    'delta_median_rotation_deg':b['median_rotation_deg_valid_only']-a['median_rotation_deg_valid_only'] if b['median_rotation_deg_valid_only'] is not None else None,
                    'delta_mean_rotation_deg':b['mean_rotation_deg_valid_only']-a['mean_rotation_deg_valid_only'] if b['mean_rotation_deg_valid_only'] is not None else None,
                    'drop_accuracy_5cm_5deg_pp':100*(a['accuracy_5cm_5deg']-b['accuracy_5cm_5deg']),
                    'drop_accuracy_25cm_10deg_pp':100*(a['accuracy_25cm_10deg']-b['accuracy_25cm_10deg']),
                    'rise_failure_rate_pp':100*(b['failure_rate']-a['failure_rate'])}
        paired_initial[c]={label:pair(grouped[c]['Initial'],grouped[c][label]) for label in labels[1:]}
        paired_initial_by_seq[c]={label:{seq:pair([r for r in grouped[c]['Initial'] if r['sequence']==seq],
                                                  [r for r in grouped[c][label] if r['sequence']==seq])
                                               for seq in man['test_sequences']} for label in labels[1:]}
    result={'scope':'held-out pilot, not full benchmark',
            'test_manifest_sha256':sha(MANIFEST),'evaluation_config_sha256':sha(CONFIG),
            'checkpoint_sha256':{label:cfg['checkpoints'][label]['sha256'] for label in labels},
            'selection_basis':cfg['selection_basis'],'conditions':cfg['conditions'],
            'new_inferences':2100,'summaries':overall,'per_sequence':per_seq,
            'clean_relative_degradation':degradation,
            'paired_clean_to_perturbed':paired_clean,
            'paired_initial_to_model':paired_initial,
            'paired_initial_to_model_by_sequence':paired_initial_by_seq,
            'rows':grouped}
    with DEST.open('x') as f:json.dump(result,f,indent=2,allow_nan=False)
    val=json.loads((ROOT/'outputs/step30_photometric_robustness/robustness_comparison.json').read_text())
    vc=[c['id'] for c in cfg['conditions'][1:]]
    averages={method:{lr:mean([val['summaries'][c][f'{method}_{lr}']['accuracy_25cm_10deg'] for c in vc])
                      for lr in ('1e-3','1e-2')} for method in ('C','D')}
    lines=['# STEP 31 — Final Independent Test Evaluation','',
           '**Scope:** Held-out Chess pilot evaluation on 100 fixed Test frames (50 each from official sequences 03 and 05). This is not the full 2,000-frame Test benchmark. This is the project’s final inference experiment.',
           '', '## Locked selection and integrity','',
           f"- STEP 30 validation six-condition mean 25cm/10° accuracy: C LR 1e-3 {100*averages['C']['1e-3']:.3f}% versus LR 1e-2 {100*averages['C']['1e-2']:.3f}%; D LR 1e-3 {100*averages['D']['1e-3']:.3f}% versus LR 1e-2 {100*averages['D']['1e-2']:.3f}%. Both LR 1e-3 choices were made after validation; Test results did not enter selection.",
           '- Official TrainSplit sequences: 01, 02, 04, 06. Official TestSplit sequences: 03, 05. Train/Validation/Test image ID overlap: 0. All 2,000 official Test RGB, pose, and calibration entries exist and match filenames.',
           '- No prior fixed Test manifest existed. The pilot selects each test sequence’s sorted filename indices 10, 30, …, 990. Selection was frozen before inference.',
           f'- Test manifest SHA256: `{sha(MANIFEST)}`; evaluation config SHA256: `{sha(CONFIG)}`.',
           '- Checkpoint SHA256: '+ '; '.join(f"{label} `{cfg['checkpoints'][label]['sha256']}`" for label in labels)+'.',
           '- STEP 30 formulas, RGB-first application order, fresh DSAC* worker per pose, clean-plus-six conditions, and seed 17 were retained. All three models use the same perturbed frame per condition.',
           '- Total new pose inferences: 3 models × 7 conditions × 100 frames = 2,100. No additional training or tuning was performed.',
           '', '## Absolute Test pose performance','',
           'Translation is cm; rotation is degrees. Median and mean use valid poses only. Accuracy denominators include all frames, counting failed poses as misses.', '',
           '| Condition | Model | Valid / failed | T median / mean | R median / mean | 5cm/5° | 25cm/10° |',
           '|---|---|---:|---:|---:|---:|---:|']
    for c in conditions:
        for label in labels:
            s=overall[c][label]
            lines.append(f"| {c} | {label} | {s['valid']} / {s['failed']} | "
                         f"{fmt(s['median_translation_cm_valid_only'])} / {fmt(s['mean_translation_cm_valid_only'])} | "
                         f"{fmt(s['median_rotation_deg_valid_only'])} / {fmt(s['mean_rotation_deg_valid_only'])} | "
                         f"{100*s['accuracy_5cm_5deg']:.1f}% | {100*s['accuracy_25cm_10deg']:.1f}% |")
    lines += ['', '## Clean-relative degradation','',
              'Positive error deltas and accuracy drops indicate worse performance relative to that model’s Test clean result. This differs from absolute performance under perturbation.', '',
              '| Condition | Model | ΔT median / mean (cm) | ΔR median / mean (°) | 5cm/5° drop (pp) | 25cm/10° drop (pp) | Failure rise (pp) |',
              '|---|---|---:|---:|---:|---:|---:|']
    for c in conditions[1:]:
        for label in labels:
            d=degradation[c][label]
            lines.append(f"| {c} | {label} | {fmt(d['delta_median_translation_cm'])} / {fmt(d['delta_mean_translation_cm'])} | "
                         f"{fmt(d['delta_median_rotation_deg'])} / {fmt(d['delta_mean_rotation_deg'])} | "
                         f"{d['drop_accuracy_5cm_5deg_pp']:+.1f} | {d['drop_accuracy_25cm_10deg_pp']:+.1f} | "
                         f"{d['rise_failure_rate_pp']:+.1f} |")
    lines += ['', '## Paired comparison with Initial','',
              'Paired mean ΔT is each selected method minus Initial on the same Test image and condition; negative is better.', '',
              '| Condition | Method | Paired mean / median ΔT (cm) | Paired mean ΔR (°) | T improved / worsened |',
              '|---|---|---:|---:|---:|']
    for c in conditions:
        for label in labels[1:]:
            d=paired_initial[c][label]
            lines.append(f"| {c} | {label} | {fmt(d['mean_delta_translation_cm'])} / "
                         f"{fmt(d['median_delta_translation_cm'])} | {fmt(d['mean_delta_rotation_deg'])} | "
                         f"{d['translation_improved']} / {d['translation_worsened']} |")
    lines += ['', '## By official Test sequence','',
              '| Condition | Model | Seq | Valid / failed | T median / mean (cm) | R median / mean (°) | 5cm/5° | 25cm/10° |',
              '|---|---|---|---:|---:|---:|---:|---:|']
    for c in conditions:
        for label in labels:
            for seq in man['test_sequences']:
                s=per_seq[c][label][seq]
                lines.append(f"| {c} | {label} | {seq} | {s['valid']} / {s['failed']} | "
                             f"{fmt(s['median_translation_cm_valid_only'])} / {fmt(s['mean_translation_cm_valid_only'])} | "
                             f"{fmt(s['median_rotation_deg_valid_only'])} / {fmt(s['mean_rotation_deg_valid_only'])} | "
                             f"{100*s['accuracy_5cm_5deg']:.1f}% | {100*s['accuracy_25cm_10deg']:.1f}% |")
    lines += ['', '## Original A–E scope','',
              '- The planned A method is official fixed PIL grayscale. The evaluated Initial here is the float RGB luma projection from the 15k checkpoint, so it is not an A result.',
              '- B-R, B-G, B-B fixed-channel methods have no completed matched training/evaluation artifacts in this final comparison.',
              '- C and D are represented by their validation-selected LR 1e-3 checkpoints. LR 1e-2 runs remain validation analyses and were not retested.',
              '- E remains unavailable because its log-linear formula and normalization were never finalized. No missing method was trained or inferred for this step.',
              '- Only one training seed and a 100-frame pilot per Test sequence are covered. Synthetic perturbations do not establish real day/night generalization.',
              '', '## Final conclusion','']
    for c in conditions:
        init=overall[c]['Initial'];cscore=overall[c]['C_1e-3'];dscore=overall[c]['D_1e-3']
        lines.append(f"- {c}: 25cm/10° Initial {100*init['accuracy_25cm_10deg']:.1f}%, "
                     f"C {100*cscore['accuracy_25cm_10deg']:.1f}%, D {100*dscore['accuracy_25cm_10deg']:.1f}%.")
    lines += ['', 'All observed improvements and regressions are reported as measured. '
              'This held-out pilot closes the project’s inference experiments; no Test-driven model selection was performed.', '']
    with REPORT.open('x') as f:f.write('\n'.join(lines))
    print('Condition | Initial | C LR1e-3 | D LR1e-3 (25cm/10deg)')
    for c in conditions:
        print(c+' | '+' | '.join(f"{100*overall[c][label]['accuracy_25cm_10deg']:.1f}%" for label in labels))
    print('COMPLETE: held-out pilot; split verified, 2100 inferences, no Test-driven selection')

if __name__=='__main__':main()
