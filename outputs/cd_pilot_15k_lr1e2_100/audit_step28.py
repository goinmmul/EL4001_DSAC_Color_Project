#!/usr/bin/env python3
"""Read-only checkpoint and trajectory audit for the STEP 28 pilot."""
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path

import torch
from skimage import io

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.color_projection import LUMA
from src.rgb_dataset import RGBDataset

OUT = ROOT / 'outputs/cd_pilot_15k_lr1e2_100'
OLD = ROOT / 'outputs/cd_pilot_15k_lr1e3_100'
INITIAL = ROOT / 'outputs/chess_initialization_20000/step15000/checkpoint_00015000.pt'
MANIFEST = ROOT / 'outputs/chess_phase5_1/split_manifest.json'
RUNNER = OUT / 'ae_runner_step28.py'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checked_checkpoint(path):
    digest = sha(path)
    sidecar = Path(str(path) + '.sha256')
    if not sidecar.is_file() or sidecar.read_text().strip() != digest:
        raise ValueError(f'SHA256 mismatch: {path}')
    return torch.load(path, map_location='cpu', weights_only=False), digest


def events(path):
    rows = [json.loads(line, parse_constant=lambda s: (_ for _ in ()).throw(ValueError(s)))
            for line in path.read_text().splitlines()]
    return rows[0], [r for r in rows if r['type'] == 'train'], [r for r in rows if r['type'] == 'validation']


def input_change(weights, images, ds, names):
    delta = torch.tensor(weights, dtype=torch.float64) - torch.tensor(LUMA, dtype=torch.float64)
    total = 0.0
    count = 0
    max_abs = 0.0
    for name in names:
        rgb = ds.image_transform(io.imread(images[name])).double()
        diff = (rgb * delta[:, None, None]).sum(0).abs() / 0.25
        total += float(diff.sum())
        count += diff.numel()
        max_abs = max(max_abs, float(diff.max()))
    return {'mean_absolute': total / count, 'max_absolute': max_abs,
            'scale': 'DSAC normalized input', 'sampled_training_frames': len(names)}


def run(method, base, initial_network, init_sha, manifest_sha, runner_sha, ds, images):
    folder = (OUT if base == 'STEP28' else OLD) / method
    ck, ck_sha = checked_checkpoint(folder / 'checkpoint_00000100.pt')
    start, train, valid = events(folder / 'events.jsonl')
    cfg = start['provenance']['config']
    assert start['type'] == 'start' and ck['step'] == 100
    assert len(train) == 100 and [r['step'] for r in train] == list(range(1, 101))
    assert len(valid) == 1 and valid[0]['step'] == 100
    assert cfg['experiment'] == method and cfg['updates'] == 100 and cfg['seed'] == 17
    assert cfg['save_every'] == cfg['validate_every'] == 100
    assert cfg['train_network'] is False and cfg['scheduler'] == 'constant'
    assert cfg['initialization'] == 'outputs/chess_initialization_20000/step15000/checkpoint_00015000.pt'
    assert cfg['manifest'] == 'outputs/chess_phase5_1/split_manifest.json'
    assert cfg['lr'] == (0.01 if base == 'STEP28' else 0.001)
    assert start['provenance'] == ck['provenance']
    assert start['provenance']['initialization_sha256'] == init_sha
    assert start['provenance']['manifest_sha256'] == manifest_sha
    if base == 'STEP28':
        assert start['provenance']['runner_sha256'] == runner_sha
    assert set(ck['network']) == set(initial_network)
    changed = [key for key in ck['network'] if not torch.equal(ck['network'][key], initial_network[key])]
    weights = torch.softmax(ck['projection']['logits'].double(), 0).tolist()
    assert all(math.isfinite(x) and 0 < x < 1 for x in weights)
    assert abs(sum(weights) - 1) < 1e-12
    assert all(max(abs(a-b) for a, b in zip(weights, row['projection_weights'])) < 1e-6
               for row in train[-1:])
    losses = [r['loss'] for r in train]
    assert all(math.isfinite(x) for x in losses)
    assert math.isfinite(valid[0]['mean_reprojection_loss'])
    norms = [r['gradient_norm'] for r in train] if base == 'STEP28' else []
    if norms:
        assert all(math.isfinite(x) and x > 0 for x in norms)
    names = sorted(set(r['image'] for r in train))
    assert all(name in images for name in names)
    return {
        'checkpoint_sha256': ck_sha, 'updates': ck['step'], 'initial_weights': list(LUMA),
        'final_weights': weights, 'weight_l1_change': sum(abs(x-y) for x, y in zip(weights, LUMA)),
        'input_change': input_change(weights, images, ds, names),
        'cnn_entries_changed': len(changed), 'cnn_changed_keys': changed,
        'first_loss': losses[0], 'last_loss': losses[-1],
        'loss_min': min(losses), 'loss_max': max(losses),
        'loss_median': statistics.median(losses),
        'loss_first10_mean': statistics.mean(losses[:10]),
        'loss_last10_mean': statistics.mean(losses[-10:]),
        'loss_nonfinite': 0, 'gradient_norm_min': min(norms) if norms else None,
        'gradient_norm_median': statistics.median(norms) if norms else None,
        'gradient_norm_max': max(norms) if norms else None,
        'gradient_nonfinite': 0 if norms else None,
        'validation_loss': valid[0]['mean_reprojection_loss'],
        'sample_order_matches_step26': None,
        'train_images': [r['image'] for r in train],
    }


def main():
    _, init_sha = checked_checkpoint(INITIAL)
    initial = torch.load(INITIAL, map_location='cpu', weights_only=False)['model']
    manifest_sha = sha(MANIFEST)
    runner_sha = sha(RUNNER)
    ds = RGBDataset(ROOT / 'external/dsacstar/datasets/7scenes_chess/train')
    images = {p.name: p for p in map(Path, ds.rgb_files)}
    results = {base: {method: run(method, base, initial, init_sha, manifest_sha,
                                   runner_sha, ds, images) for method in ('C', 'D')}
               for base in ('STEP26', 'STEP28')}
    for method in ('C', 'D'):
        old, new = results['STEP26'][method], results['STEP28'][method]
        old_cfg = events(OLD / method / 'events.jsonl')[0]['provenance']['config']
        new_cfg = events(OUT / method / 'events.jsonl')[0]['provenance']['config']
        assert {k: v for k, v in old_cfg.items() if k not in ('lr', 'output_dir')} == {
            k: v for k, v in new_cfg.items() if k not in ('lr', 'output_dir')}
        new['sample_order_matches_step26'] = new['train_images'] == old['train_images']
        assert new['sample_order_matches_step26']
        assert new['cnn_entries_changed'] == 0
        assert new['validation_loss'] < 2 * old['validation_loss']
        assert new['loss_last10_mean'] < 2 * old['loss_last10_mean']
        assert new['loss_median'] < 2 * old['loss_median']
        assert new['gradient_norm_max'] < 100 * new['gradient_norm_median']
        for row in (old, new):
            del row['train_images']
    results['integrity'] = {'initial_sha256': init_sha, 'manifest_sha256': manifest_sha,
                            'runner_sha256': runner_sha, 'all_checkpoint_sidecars_match': True}
    dest = OUT / 'audit_metrics.json'
    with dest.open('x') as f:
        json.dump(results, f, indent=2, allow_nan=False)
    lines = [
        '# STEP 28 — Final Learning Rate Audit', '',
        '**Decision: PASS for the 100-update training and integrity audit.** '
        'The 1e-2 runs are finite and retain the frozen CNN. '
        'No pose evaluation or test inference was performed in this step.', '',
        '## Configuration and integrity', '',
        '- Method C: reprojection objective; Method D: DSAC* pose objective.',
        '- Both runs use the 15,000-update initialization, seed 17, 100 updates, '
        'Adam with constant learning rate, and a frozen CNN.',
        '- STEP 26 and STEP 28 configurations match except for learning rate '
        '(1e-3 versus 1e-2) and output path. Training image order matches exactly.',
        '- The STEP 28 runner is a copy of `scripts/ae_runner.py` with only its location '
        'adjusted and gradient norm logging added. The logging has no effect on optimization.',
        f'- Initial checkpoint SHA256: `{init_sha}`; manifest SHA256: `{manifest_sha}`.',
        f'- STEP 28 runner SHA256: `{runner_sha}`.',
        '- All four C/D checkpoint sidecars match their checkpoint SHA256. '
        'Checkpoint provenance matches each run log. CNN state entries changed: 0 in every run.',
        '', '## Results', '',
        '| Method | LR | Updates | Final RGB weights | Weight L1 change | Input mean / max abs change | CNN changed | First / last loss | Loss range | Gradient norm median / max | Validation loss |',
        '|---|---:|---:|---|---:|---|---:|---|---|---|---:|',
    ]
    for method in ('C', 'D'):
        for base, lr in (('STEP26', '1e-3'), ('STEP28', '1e-2')):
            r = results[base][method]
            weights = ', '.join(f'{x:.6f}' for x in r['final_weights'])
            ic = r['input_change']
            grad = ('—' if r['gradient_norm_median'] is None else
                    f"{r['gradient_norm_median']:.4g} / {r['gradient_norm_max']:.4g}")
            lines.append(f"| {method} {base} | {lr} | {r['updates']} | {weights} | "
                         f"{r['weight_l1_change']:.6f} | "
                         f"{ic['mean_absolute']:.6f} / {ic['max_absolute']:.6f} | "
                         f"{r['cnn_entries_changed']} | {r['first_loss']:.4f} / "
                         f"{r['last_loss']:.4f} | {r['loss_min']:.4f}–{r['loss_max']:.4f} | "
                         f"{grad} | {r['validation_loss']:.4f} |")
    lines += ['', 'Initial RGB weights in all runs: **(0.299, 0.587, 0.114)**. '
              'Input changes are absolute differences in the normalized single-channel '
              'CNN input, averaged over every pixel of the unique sampled training frames; '
              'the maximum is over those same pixels. This uses the exact RGB resize and '
              'projection formula from training.', '',
              '## Stability and projection assessment', '']
    for method in ('C', 'D'):
        old, new = results['STEP26'][method], results['STEP28'][method]
        ratio = new['weight_l1_change'] / old['weight_l1_change']
        val_delta = new['validation_loss'] - old['validation_loss']
        lines.append(f"- **{method}:** Projection L1 change is {ratio:.2f}× STEP 26; "
                     f"validation loss changes by {val_delta:+.4f}. "
                     f"The first/last ten loss means are {new['loss_first10_mean']:.4f} / "
                     f"{new['loss_last10_mean']:.4f}; gradient norm spans "
                     f"{new['gradient_norm_min']:.4g}–{new['gradient_norm_max']:.4g}. "
                     'All 100 losses and gradients are finite.')
    lines += ['', 'The audit requires 100 sequential updates, finite positive gradients, '
              'finite losses and validation loss, unchanged CNN state, matching SHA256, '
              'validation loss, median loss, and last-ten mean loss each below twice '
              'their STEP 26 values, and maximum gradient norm below 100 times its median. '
              'These checks passed. The same image order in both runs permits '
              'matched-window comparison; the early and late windows have different '
              'frame difficulty, especially for D.', '',
              'The 1e-2 setting increases the projection change, but the 100-update audit '
              'alone does not establish improved pose accuracy or generalization. '
              'No 200-frame pose evaluation, test inference, or further LR search was run.', '',
              'Detailed metrics and checkpoint digests are in `audit_metrics.json`.', '']
    report = OUT / 'STEP28_AUDIT.md'
    with report.open('x') as f:
        f.write('\n'.join(lines))
    for method in ('C', 'D'):
        r = results['STEP28'][method]
        print(f"{method} PASS updates={r['updates']} L1={r['weight_l1_change']:.6f} "
              f"input={r['input_change']['mean_absolute']:.6f}/{r['input_change']['max_absolute']:.6f} "
              f"loss={r['first_loss']:.3f}/{r['last_loss']:.3f} "
              f"grad_max={r['gradient_norm_max']:.3f} val={r['validation_loss']:.3f}")
    print('STEP28 PASS integrity=SHA256,CNN,finite')


if __name__ == '__main__':
    main()
