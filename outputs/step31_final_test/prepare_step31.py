#!/usr/bin/env python3
"""Lock and audit the official Chess held-out test pilot before any inference."""
import hashlib, json, math, re
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent
DATA=ROOT/'external/dsacstar/datasets'
CHESS=DATA/'7scenes_chess'
SOURCE=DATA/'7scenes_source/chess'

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def idsha(items):return hashlib.sha256(('\n'.join(sorted(items))+'\n').encode()).hexdigest()

def main():
    manifest=OUT/'test_manifest.json';config=OUT/'evaluation_config.json'
    for p in (manifest,config):
        if p.exists():raise FileExistsError(p)
    train_seq=[int(s.strip()[8:]) for s in (SOURCE/'TrainSplit.txt').read_text().splitlines()]
    test_seq=[int(s.strip()[8:]) for s in (SOURCE/'TestSplit.txt').read_text().splitlines()]
    assert train_seq==[1,2,4,6] and test_seq==[3,5]
    assert not set(train_seq)&set(test_seq)
    split_files={}
    for split in ('train','test'):
        root=CHESS/split
        names={}
        for kind,suffix in (('rgb','.color.png'),('poses','.pose.txt'),('calibration','.calibration.txt')):
            files=sorted(p for p in (root/kind).iterdir() if p.name.endswith(suffix))
            assert all(p.is_file() and p.exists() for p in files)
            names[kind]=[p.name for p in files]
        assert len(names['rgb'])==(4000 if split=='train' else 2000)
        stems=[n[:-len('.color.png')] for n in names['rgb']]
        assert names['poses']==[s+'.pose.txt' for s in stems]
        assert names['calibration']==[s+'.calibration.txt' for s in stems]
        expected=train_seq if split=='train' else test_seq
        assert set(int(re.fullmatch(r'seq-(\d{2})-frame-\d{6}',s).group(1)) for s in stems)==set(expected)
        for seq in expected:
            subset=sorted(s for s in stems if s.startswith(f'seq-{seq:02d}-'))
            assert len(subset)==1000
            assert subset==[f'seq-{seq:02d}-frame-{i:06d}' for i in range(1000)]
        split_files[split]={'images':names['rgb'],'image_ids_sha256':idsha(names['rgb'])}
    assert not set(split_files['train']['images'])&set(split_files['test']['images'])
    validation=json.loads((ROOT/'outputs/chess_phase5_1/split_manifest.json').read_text())
    valids={r['image'] for r in validation['records'] if r['split']=='validation'}
    training={r['image'] for r in validation['records'] if r['split']=='train'}
    assert len(valids)==200 and len(training)==3400
    assert not valids&set(split_files['test']['images'])
    assert not training&set(split_files['test']['images'])
    assert all(p.resolve().is_relative_to((SOURCE/f'seq-{seq:02d}').resolve())
               for seq in test_seq for p in (CHESS/'test/rgb').glob(f'seq-{seq:02d}-*.color.png'))
    records=[]
    for seq in test_seq:
        files=sorted((CHESS/'test/rgb').glob(f'seq-{seq:02d}-*.color.png'))
        assert len(files)==1000
        # Central frame in each of 50 nonoverlapping, 20-frame bins.
        chosen=[files[10+20*k] for k in range(50)]
        for k,path in enumerate(chosen):
            stem=path.name[:-len('.color.png')]
            pose=CHESS/'test/poses'/(stem+'.pose.txt')
            calibration=CHESS/'test/calibration'/(stem+'.calibration.txt')
            assert pose.is_file() and calibration.is_file()
            p=np.loadtxt(pose);f=float(np.loadtxt(calibration))
            assert p.shape==(4,4) and np.isfinite(p).all() and f>0 and math.isfinite(f)
            assert np.allclose(p[3],[0,0,0,1],atol=1e-4,rtol=0)
            records.append({'sequence':f'{seq:02d}','bin':k,'image':path.name,
                            'pose':pose.name,'calibration':calibration.name})
    assert len(records)==100 and len({r['image'] for r in records})==100
    manifest_data={'evaluation_scope':'held-out pilot, not full 7-Scenes benchmark',
                   'dataset':'official Microsoft 7-Scenes Chess split as linked by upstream setup_7scenes.py',
                   'source_train_split_sha256':sha(SOURCE/'TrainSplit.txt'),
                   'source_test_split_sha256':sha(SOURCE/'TestSplit.txt'),
                   'full_train_image_ids_sha256':split_files['train']['image_ids_sha256'],
                   'full_test_image_ids_sha256':split_files['test']['image_ids_sha256'],
                   'training_manifest_sha256':sha(ROOT/'outputs/chess_phase5_1/split_manifest.json'),
                   'selection_rule':'sort filenames per official test sequence; select zero-based indices 10+20*k for k=0..49',
                   'full_test_images_per_sequence':1000,'selected_images_per_sequence':50,
                   'train_sequences':[f'{s:02d}' for s in train_seq],
                   'test_sequences':[f'{s:02d}' for s in test_seq],
                   'train_validation_test_image_overlap':0,'records':records}
    with manifest.open('x') as f:json.dump(manifest_data,f,indent=2,allow_nan=False)
    manifest_sha=sha(manifest)
    (OUT/'test_manifest.json.sha256').write_text(manifest_sha+'\n')
    step30=ROOT/'outputs/step30_photometric_robustness/evaluation_config.json'
    step30_data=json.loads(step30.read_text())
    assert sha(step30)==(step30.parent/'evaluation_config.json.sha256').read_text().strip()
    conditions=[{'id':'clean','kind':'clean'}]+step30_data['conditions']
    assert [c['id'] for c in conditions]==['clean','brightness_0.7','brightness_1.3',
        'contrast_0.7','contrast_1.3','channel_gain_warm','channel_gain_cool']
    ck_paths={'Initial':ROOT/'outputs/chess_initialization_20000/step15000/checkpoint_00015000.pt',
              'C_1e-3':ROOT/'outputs/cd_pilot_15k_lr1e3_100/C/checkpoint_00000100.pt',
              'D_1e-3':ROOT/'outputs/cd_pilot_15k_lr1e3_100/D/checkpoint_00000100.pt'}
    checkpoints={}
    for name,path in ck_paths.items():
        digest=sha(path)
        assert Path(str(path)+'.sha256').read_text().strip()==digest
        checkpoints[name]={'path':str(path.relative_to(ROOT)),'sha256':digest}
    config_data={'test_manifest':'outputs/step31_final_test/test_manifest.json',
                 'test_manifest_sha256':manifest_sha,
                 'step30_evaluation_config_sha256':sha(step30),
                 'selection_basis':'post hoc validation-based LR selection: mean of six STEP30 perturbation 25cm/10deg accuracies within C and within D; test not used',
                 'models':['Initial','C_1e-3','D_1e-3'],
                 'checkpoints':checkpoints,
                 'seed':17,'repeats':1,'conditions':conditions,
                 'application_order':step30_data['application_order'],
                 'brightness_formula':step30_data['brightness_formula'],
                 'contrast_formula':step30_data['contrast_formula'],
                 'channel_gain_formula':step30_data['channel_gain_formula'],
                 'pose_configuration':'same chess_pose_eval.estimate and error_metrics as STEP29/30: DSAC* forward_rgb(64, 10px, 100px, 8 refinement steps), fresh worker per pose',
                 'frames':100,'new_pose_inferences':2100,
                 'scope':'held-out pilot; not full benchmark; one training seed; no new methods or tuning'}
    with config.open('x') as f:json.dump(config_data,f,indent=2,allow_nan=False)
    config_sha=sha(config)
    (OUT/'evaluation_config.json.sha256').write_text(config_sha+'\n')
    print(f'PASS split: train {train_seq}, test {test_seq}, overlap 0; pilot 100 frames')
    print(f'Test manifest SHA256 {manifest_sha}')
    print(f'Config SHA256 {config_sha}')
    print('NEW INFERENCES: 3 models × 7 conditions × 100 frames = 2100')

if __name__=='__main__':main()
