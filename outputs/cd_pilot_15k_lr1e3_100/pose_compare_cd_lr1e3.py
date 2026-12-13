#!/usr/bin/env python3
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT),
                str(ROOT / 'external/dsacstar'),
                str(ROOT / 'external/dsacstar-build-abi1')]

import torch
from ae_eval import evaluate
from ae_runner import load_initialization
from chess_rgb_init import get_data, setup
from network import Network
from src.color_projection import LearnedLinearProjection
from src.rgb_dataset import RGBDataset


def verified(path):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    sidecar = Path(str(path) + '.sha256')
    if not sidecar.is_file() or sidecar.read_text().strip() != digest:
        raise ValueError(f'Checkpoint hash mismatch: {path}')
    return digest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--frames-per-sequence', type=int, choices=[10, 50], default=10)
    args = parser.parse_args()
    setup(17)
    manifest = ROOT / 'outputs/chess_phase5_1/split_manifest.json'
    initial = ROOT / 'outputs/chess_initialization_20000/step15000/checkpoint_00015000.pt'
    runs = ROOT / 'outputs/cd_pilot_15k_lr1e3_100'
    checkpoints = {'C': runs / 'C/checkpoint_00000100.pt',
                   'D': runs / 'D/checkpoint_00000100.pt'}
    destination = runs / f'pose_comparison_{args.frames_per_sequence}x4.json'
    if destination.exists():
        raise FileExistsError(destination)
    init_sha = verified(initial)
    checkpoint_sha = {name: verified(path) for name, path in checkpoints.items()}
    _, _, train, val, manifest_sha, stat_sha = get_data(manifest)
    ds = RGBDataset(ROOT / 'external/dsacstar/datasets/7scenes_chess/train')
    selected = []
    for seq in ('01', '02', '04', '06'):
        indices = [i for i in val if Path(ds.rgb_files[i]).name.startswith(f'seq-{seq}-')]
        if len(indices) != 50:
            raise ValueError(f'Expected 50 validation frames for {seq}, got {len(indices)}')
        selected.extend(indices[::5] if args.frames_per_sequence == 10 else indices)
    net = Network(torch.zeros(3), False).cuda().eval()
    load_initialization(initial, net, manifest_sha, stat_sha)
    original = {name: t.detach().clone() for name, t in net.state_dict().items()}
    result = {'initial_sha256': init_sha, 'checkpoints_sha256': checkpoint_sha,
              'manifest_sha256': manifest_sha, 'frames_per_sequence': args.frames_per_sequence,
              'results': {}}
    for method in ('Initial', 'C', 'D'):
        net.load_state_dict(original, strict=True)
        projection = LearnedLinearProjection().cuda().eval()
        if method != 'Initial':
            checkpoint = torch.load(checkpoints[method], map_location='cpu', weights_only=False)
            if checkpoint.get('step') != 100:
                raise ValueError('Unexpected update count')
            if checkpoint['provenance']['initialization_sha256'] != init_sha:
                raise ValueError('Initialization mismatch')
            net.load_state_dict(checkpoint['network'], strict=True)
            projection.load_state_dict(checkpoint['projection'], strict=True)
            if not all(torch.equal(t, original[k]) for k, t in net.state_dict().items()):
                raise ValueError('CNN parameters changed despite freeze-network')
        net.eval()
        report = evaluate(net, projection, ds, selected, seed=17, repeats=1)['repeats'][0]
        successes = sum(r['error'] is None and r['translation_cm'] <= 25 and
                        r['rotation_deg'] <= 10 for r in report['rows'])
        result['results'][method] = {
            'overall': report['overall'],
            'accuracy_25cm_10deg': successes / len(report['rows']),
            'per_sequence': report['per_sequence'],
            'rows': report['rows']}
        print(f"{method}: 5cm/5deg={report['overall']['accuracy_5cm_5deg']:.3f}, "
              f"25cm/10deg={successes/len(report['rows']):.3f}", flush=True)
    with destination.open('x') as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(f'Saved: {destination}')


if __name__ == '__main__':
    main()
