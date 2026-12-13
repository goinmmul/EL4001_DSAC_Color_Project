#!/usr/bin/env python3
"""Final locked held-out Chess pilot; 2100 pose inferences, resumable by frame."""
import hashlib, json, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT),str(ROOT/'external/dsacstar'),str(ROOT/'external/dsacstar-build-abi1'),
              str(ROOT/'outputs/step30_photometric_robustness')]
from chess_rgb_init import setup
from network import Network
from src.color_projection import LearnedLinearProjection
from src.rgb_dataset import RGBDataset
from run_step30 import perturb,pose_job

CONFIG=OUT/'evaluation_config.json'
MANIFEST=OUT/'test_manifest.json'
PROGRESS=OUT/'pose_rows.jsonl'

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def verify():
    cfg=json.loads(CONFIG.read_text());man=json.loads(MANIFEST.read_text())
    assert sha(CONFIG)==(OUT/'evaluation_config.json.sha256').read_text().strip()
    assert sha(MANIFEST)==(OUT/'test_manifest.json.sha256').read_text().strip()==cfg['test_manifest_sha256']
    assert sha(ROOT/'outputs/step30_photometric_robustness/evaluation_config.json')==cfg['step30_evaluation_config_sha256']
    assert sha(ROOT/'outputs/chess_phase5_1/split_manifest.json')==man['training_manifest_sha256']
    assert len(man['records'])==100 and cfg['new_pose_inferences']==2100
    assert man['train_validation_test_image_overlap']==0
    assert cfg['models']==['Initial','C_1e-3','D_1e-3']
    for label,meta in cfg['checkpoints'].items():
        path=ROOT/meta['path'];digest=sha(path)
        assert digest==meta['sha256']==Path(str(path)+'.sha256').read_text().strip()
    # Recheck that the two LR choices were made on STEP 30 validation only.
    s=json.loads((ROOT/'outputs/step30_photometric_robustness/robustness_comparison.json').read_text())
    conditions=[c['id'] for c in cfg['conditions'][1:]]
    for method in ('C','D'):
        low=np.mean([s['summaries'][c][method+'_1e-3']['accuracy_25cm_10deg'] for c in conditions])
        high=np.mean([s['summaries'][c][method+'_1e-2']['accuracy_25cm_10deg'] for c in conditions])
        assert low>high,(method,low,high)
    return cfg,man

def models(cfg):
    initial=torch.load(ROOT/cfg['checkpoints']['Initial']['path'],map_location='cpu',weights_only=False)
    states={}
    for label in cfg['models']:
        net=Network(torch.zeros(3),False).cuda().eval()
        net.load_state_dict(initial['model'],strict=True)
        projection=LearnedLinearProjection().cuda().eval()
        if label!='Initial':
            ck=torch.load(ROOT/cfg['checkpoints'][label]['path'],map_location='cpu',weights_only=False)
            conf=ck['provenance']['config']
            assert ck['step']==100 and conf['experiment']==label[0] and conf['lr']==0.001
            assert conf['seed']==17 and conf['train_network'] is False
            assert ck['provenance']['initialization_sha256']==cfg['checkpoints']['Initial']['sha256']
            assert all(torch.equal(ck['network'][k],v) for k,v in initial['model'].items())
            projection.load_state_dict(ck['projection'],strict=True)
        states[label]=(net,projection)
    return states

def done_frames(cfg,records):
    if not PROGRESS.exists():return 0
    lines=PROGRESS.read_text().splitlines()
    assert len(lines)%3==0
    for j,line in enumerate(lines):
        r=json.loads(line);condition=cfg['conditions'][j//300]['id'];frame=j//3%100
        assert (r['condition'],r['frame_index'],r['model'],r['file'])==(
            condition,frame,cfg['models'][j%3],records[frame]['image'])
    return len(lines)//3

def main():
    if (OUT/'final_test_results.json').exists():raise FileExistsError('final result already exists')
    cfg,man=verify();setup(17)
    dataset=RGBDataset(ROOT/'external/dsacstar/datasets/7scenes_chess/test')
    index={Path(p).name:i for i,p in enumerate(dataset.rgb_files)}
    records=man['records']
    assert all(r['image'] in index for r in records)
    state=models(cfg)
    done=done_frames(cfg,records)
    print(f"FINAL TEST INFERENCE PLAN: 2100 total, {done*3} complete, {2100-done*3} remaining",flush=True)
    with ThreadPoolExecutor(max_workers=3) as pool, PROGRESS.open('a' if PROGRESS.exists() else 'x') as log:
        for ci,condition in enumerate(cfg['conditions']):
            torch.manual_seed(17);np.random.seed(17)
            for fi,record in enumerate(records):
                if ci*100+fi<done:continue
                image,gt,_,focal,path=dataset[index[record['image']]]
                assert Path(path).name==record['image']
                rgb=image if condition['kind']=='clean' else perturb(image,condition)
                futures=[]
                with torch.no_grad():
                    for label in cfg['models']:
                        net,projection=state[label]
                        sc=net(projection(rgb[None].cuda())).cpu()
                        futures.append(pool.submit(pose_job,sc,gt.numpy(),float(focal),rgb.shape[-1],rgb.shape[-2]))
                batch=[]
                for label,future in zip(cfg['models'],futures):
                    error,metrics=future.result()
                    batch.append({'condition':condition['id'],'frame_index':fi,'model':label,
                                  'file':record['image'],'sequence':record['sequence'],
                                  'error':error,'translation_cm':metrics[0] if metrics else None,
                                  'rotation_deg':metrics[1] if metrics else None})
                log.write(''.join(json.dumps(r,allow_nan=False)+'\n' for r in batch))
                log.flush()
                if (fi+1)%25==0:print(f"PROGRESS {condition['id']} {fi+1}/100",flush=True)
    assert len(PROGRESS.read_text().splitlines())==2100
    print('PASS: 2100 final Test pose rows complete',flush=True)

if __name__=='__main__':main()
