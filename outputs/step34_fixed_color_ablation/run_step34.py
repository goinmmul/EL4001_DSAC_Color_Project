#!/usr/bin/env python3
"""Validation-only fixed-input ablation. Reuses verified pose rows; never trains."""
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT), str(ROOT / 'external/dsacstar'),
                str(ROOT / 'external/dsacstar-build-abi1')]
from chess_rgb_init import get_data, setup
from chess_pose_eval import aggregate, error_metrics, estimate
from dataset import CamLocDataset
from network import Network
from src.color_projection import CHANNEL_WEIGHTS, FixedProjection
from src.rgb_dataset import RGBDataset

OUT = ROOT / 'outputs/step34_fixed_color_ablation'
INITIAL = ROOT / 'outputs/chess_initialization_20000/step15000/checkpoint_00015000.pt'
MANIFEST = ROOT / 'outputs/chess_phase5_1/split_manifest.json'
A_SOURCE = ROOT / 'outputs/chess_initialization_20000/pose_15000.json'
CD_SOURCE = ROOT / 'outputs/step29_final_lr_analysis/pose_comparison.json'
CD_DIR = ROOT / 'outputs/cd_pilot_15k_lr1e3_100'
SEQS = ('01', '02', '04', '06')
METHODS = ('A', 'B-R', 'B-G', 'B-B', 'Initial', 'C', 'D')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verified_checkpoint(path):
    digest = sha(path)
    assert Path(str(path) + '.sha256').read_text().strip() == digest, path
    return digest


def save_new(path, obj):
    with path.open('x') as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write('\n')


def check_rows(rows, names):
    assert len(rows) == 200 and [r['file'] for r in rows] == names
    assert [r['sequence'] for r in rows] == [n[4:6] for n in names]
    for r in rows:
        if r['error'] is None:
            assert math.isfinite(r['translation_cm']) and math.isfinite(r['rotation_deg'])
        else:
            assert r['translation_cm'] is None and r['rotation_deg'] is None


def summary(rows):
    valid = [r for r in rows if r['error'] is None]
    base = aggregate(rows)
    n = len(rows)
    base.update({
        'mean_translation_cm_valid_only': statistics.mean(r['translation_cm'] for r in valid) if valid else None,
        'mean_rotation_deg_valid_only': statistics.mean(r['rotation_deg'] for r in valid) if valid else None,
        'accuracy_25cm_10deg': sum(r['translation_cm'] <= 25 and r['rotation_deg'] <= 10 for r in valid) / n,
        'failure_rate': (n - len(valid)) / n,
    })
    return base


def paired(left, right):
    by_l = {r['file']: r for r in left}
    by_r = {r['file']: r for r in right}
    assert by_l.keys() == by_r.keys()
    both = [(by_l[k], by_r[k]) for k in by_l if by_l[k]['error'] is None and by_r[k]['error'] is None]
    td = [a['translation_cm'] - b['translation_cm'] for a, b in both]
    rd = [a['rotation_deg'] - b['rotation_deg'] for a, b in both]
    def success(r, t, deg):
        return r['error'] is None and r['translation_cm'] <= t and r['rotation_deg'] <= deg
    return {
        'both_valid': len(both),
        'translation_mean_delta_cm': statistics.mean(td) if td else None,
        'translation_median_delta_cm': statistics.median(td) if td else None,
        'rotation_mean_delta_deg': statistics.mean(rd) if rd else None,
        'translation_improved_count': sum(x < 0 for x in td),
        'translation_worsened_count': sum(x > 0 for x in td),
        'accuracy_5cm_5deg_delta_pp': 100 * sum(int(success(a, 5, 5)) - int(success(b, 5, 5)) for a, b in zip(left, right)) / len(left),
        'accuracy_25cm_10deg_delta_pp': 100 * sum(int(success(a, 25, 10)) - int(success(b, 25, 10)) for a, b in zip(left, right)) / len(left),
        'translation_deltas_cm_by_file': {a['file']: a['translation_cm'] - b['translation_cm'] for a, b in both},
    }


def main():
    for name in ('evaluation_config.json', 'fixed_color_comparison.json', 'STEP34_REPORT.md'):
        if (OUT / name).exists():
            raise FileExistsError(OUT / name)
    setup(17)
    _, official, _, indices, manifest_sha, stat_sha = get_data(MANIFEST)
    rgb = RGBDataset(ROOT / 'external/dsacstar/datasets/7scenes_chess/train')
    names = [Path(rgb.rgb_files[i]).name for i in indices]
    assert len(names) == len(set(names)) == 200
    assert all(names[50 * j:50 * (j + 1)] == [f'seq-{s}-frame-{k:06d}.color.png' for k in range(400, 450)] for j, s in enumerate(SEQS))
    assert [Path(official.rgb_files[i]).name for i in indices] == names
    init_sha = verified_checkpoint(INITIAL)
    cd_sha = {m: verified_checkpoint(CD_DIR / m / 'checkpoint_00000100.pt') for m in ('C', 'D')}
    ck = torch.load(INITIAL, map_location='cpu', weights_only=False)
    assert ck['step'] == 15000 and ck['config']['manifest_sha256'] == manifest_sha
    assert ck['config']['dataset_stat_sha256'] == stat_sha
    a = json.loads(A_SOURCE.read_text())
    assert a['checkpoint_step'] == 15000 and a['manifest_sha256'] == manifest_sha
    check_rows(a['rows'], names)
    assert a['overall']['total'] == 200 and a['overall']['valid'] == summary(a['rows'])['valid']
    assert abs(a['overall']['accuracy_5cm_5deg'] - summary(a['rows'])['accuracy_5cm_5deg']) < 1e-12
    cd = json.loads(CD_SOURCE.read_text())
    assert cd['manifest_sha256'] == manifest_sha and cd['initial_sha256'] == init_sha
    assert cd['frames_per_sequence'] == 50
    assert cd['checkpoints_sha256']['STEP26'] == cd_sha
    reused = {'A': a['rows']}
    for m, key in (('Initial', 'Initial_STEP27'), ('C', 'C_1e-3_STEP27'), ('D', 'D_1e-3_STEP27')):
        r = cd['results'][key]
        check_rows(r['rows'], names)
        assert r['overall']['total'] == 200 and r['overall']['valid'] == summary(r['rows'])['valid']
        reused[m] = r['rows']

    config = {
        'status': 'pre-inference fixed; retrospective supplement after STEP31; no Test inference',
        'methods': list(METHODS), 'new_inference_methods': ['B-R', 'B-G', 'B-B'],
        'new_inference_count': 600, 'clean_only': True, 'seed': 17,
        'manifest': str(MANIFEST.relative_to(ROOT)), 'manifest_sha256': manifest_sha,
        'sequences': list(SEQS), 'frames_per_sequence': 50, 'total_frames': 200,
        'initial_checkpoint': str(INITIAL.relative_to(ROOT)), 'initial_checkpoint_sha256': init_sha,
        'cd_checkpoints_sha256': cd_sha,
        'reused_sources_sha256': {str(p.relative_to(ROOT)): sha(p) for p in (A_SOURCE, CD_SOURCE)},
        'preprocessing': {
            'A': 'unmodified upstream CamLocDataset mode=0 augment=False: skimage.imread -> ToPILImage -> Resize(480) -> PIL Grayscale -> ToTensor -> Normalize(mean=0.4,std=0.25)',
            'B': 'RGBDataset: skimage.imread -> ToPILImage -> Resize(480) -> ToTensor RGB [0,1]; select one channel -> Normalize(mean=0.4,std=0.25)',
            'Initial': 'RGBDataset then continuous float luma 0.299 R + 0.587 G + 0.114 B, same normalization',
        },
        'inference': 'chess_pose_eval.estimate: fresh spawned DSAC* worker per image; forward_rgb 64 hypotheses, 10px inlier threshold, 100px max reprojection error, 8 refinements; native ThreadRand default seed 1305 per fresh worker; Python/NumPy/Torch seed 17 per method',
        'reuse_note': 'A legacy 15k pose result lacks an explicit Python seed field; its unaugmented official loader and the same fresh-worker forward_rgb wrapper use the native fixed default RNG seed. Reuse is limited to the verified same 200 ordered frames, checkpoint step, manifest and pose rows.',
    }
    save_new(OUT / 'evaluation_config.json', config)
    print('STEP34 new inference: 3 methods x 200 validation frames = 600', flush=True)

    # One official-versus-float-luma input comparison on every selected frame.
    input_means = []
    input_maxima = []
    for i in indices:
        im_a, _, _, _, _ = official[i]
        im_rgb, _, _, _, _ = rgb[i]
        luma = (im_rgb * torch.tensor((.299, .587, .114)).view(3, 1, 1)).sum(0, keepdim=True)
        im_initial = (luma - .4) / .25
        assert im_a.shape == im_initial.shape
        diff = (im_a - im_initial).abs()
        input_means.append(float(diff.mean()))
        input_maxima.append(float(diff.max()))

    net = Network(torch.zeros(3), False).cuda().eval()
    net.load_state_dict(ck['model'], strict=True)
    rows_by_method = dict(reused)
    for m, color in (('B-R', 'red'), ('B-G', 'green'), ('B-B', 'blue')):
        torch.manual_seed(17)
        np.random.seed(17)
        proj = FixedProjection(CHANNEL_WEIGHTS[color]).cuda().eval()
        rows = []
        for n, i in enumerate(indices, 1):
            im, gt, _, focal, path = rgb[i]
            with torch.no_grad():
                scene = net(proj(im[None].cuda())).cpu()
            pose, reason = estimate(scene, float(focal), im.shape[-1], im.shape[-2])
            errors, error = error_metrics(pose, gt.numpy()) if reason is None else (None, reason)
            name = Path(path).name
            rows.append({'file': name, 'sequence': name[4:6], 'error': error,
                         'translation_cm': errors[0] if errors else None,
                         'rotation_deg': errors[1] if errors else None})
            if n % 50 == 0:
                print(f'{m}: {n}/200', flush=True)
        check_rows(rows, names)
        rows_by_method[m] = rows

    result = {
        'config_sha256': sha(OUT / 'evaluation_config.json'),
        'initial_checkpoint_sha256': init_sha, 'manifest_sha256': manifest_sha,
        'reused_sources_sha256': config['reused_sources_sha256'],
        'definitions': {
            'valid_pose': 'finite near-SO(3) pose with at least four positive-depth <10px reprojection inliers; valid does not imply accurate localization',
            'mean_median': 'translation cm and rotation degrees over valid estimates only',
            'accuracy': 'joint <= thresholds with all 200 images in denominator; invalid poses count as misses',
            'paired_delta': 'left method minus comparator on the same ordered image; negative error is better',
            'normalized_input_difference': 'absolute difference between upstream PIL grayscale-normalized A and continuous float-luma-normalized Initial tensors, after each path resizes to height 480',
        },
        'A_vs_Initial_normalized_input': {
            'mean_abs_over_all_pixels_and_frames': statistics.mean(input_means),
            'max_abs_over_all_pixels_and_frames': max(input_maxima),
            'per_frame_mean_abs': dict(zip(names, input_means)),
            'per_frame_max_abs': dict(zip(names, input_maxima)),
        },
        'results': {m: {'overall': summary(rows_by_method[m]),
                        'per_sequence': {s: summary([r for r in rows_by_method[m] if r['sequence'] == s]) for s in SEQS},
                        'rows': rows_by_method[m],
                        'source': str((A_SOURCE if m == 'A' else CD_SOURCE).relative_to(ROOT)) if m in reused else 'new STEP34 inference'}
                    for m in METHODS},
        'paired_vs_Initial': {m: paired(rows_by_method[m], rows_by_method['Initial']) for m in METHODS if m != 'Initial'},
        'paired_B_vs_A': {m: paired(rows_by_method[m], rows_by_method['A']) for m in ('B-R', 'B-G', 'B-B')},
    }
    save_new(OUT / 'fixed_color_comparison.json', result)
    print('STEP34 JSON saved', flush=True)


if __name__ == '__main__':
    main()
