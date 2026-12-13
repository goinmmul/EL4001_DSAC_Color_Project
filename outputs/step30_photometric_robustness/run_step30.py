#!/usr/bin/env python3
"""Precommitted STEP 30 photometric validation, with resumable per-frame results."""
import hashlib, json, math, os, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT),str(ROOT/'external/dsacstar'),str(ROOT/'external/dsacstar-build-abi1')]
from chess_rgb_init import get_data, setup
from chess_pose_eval import estimate, error_metrics
from network import Network
from src.color_projection import LearnedLinearProjection
from src.rgb_dataset import RGBDataset

OUT=ROOT/'outputs/step30_photometric_robustness'
CONFIG=OUT/'evaluation_config.json'
PROGRESS=OUT/'pose_rows.jsonl'

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def perturb(rgb,condition):
    kind=condition['kind']
    if kind=='brightness':return (condition['factor']*rgb).clamp(0,1)
    if kind=='contrast':return (0.5+condition['factor']*(rgb-0.5)).clamp(0,1)
    if kind=='channel_gain':
        gain=torch.tensor(condition['gain'],dtype=rgb.dtype,device=rgb.device).view(3,1,1)
        return (gain*rgb).clamp(0,1)
    raise ValueError(kind)

def pose_job(sc,gt,focal,width,height):
    pose,reason=estimate(sc,focal,width,height)
    errors,error=error_metrics(pose,gt) if reason is None else (None,reason)
    return error,errors

def load_models(cfg,manifest_sha,stat_sha):
    init=torch.load(ROOT/cfg['paths']['initial'],map_location='cpu',weights_only=False)
    models={}
    for label in cfg['models']:
        net=Network(torch.zeros(3),False).cuda().eval()
        net.load_state_dict(init['model'],strict=True)
        proj=LearnedLinearProjection().cuda().eval()
        if label!='Initial':
            ck=torch.load(ROOT/cfg['paths'][label],map_location='cpu',weights_only=False)
            method=label[0];lr=0.001 if label.endswith('1e-3') else 0.01
            conf=ck['provenance']['config']
            assert ck['step']==100 and conf['experiment']==method and conf['lr']==lr
            assert conf['seed']==17 and conf['updates']==100 and conf['train_network'] is False
            assert ck['provenance']['manifest_sha256']==manifest_sha
            assert ck['provenance']['dataset_stat_sha256']==stat_sha
            assert ck['provenance']['initialization_sha256']==cfg['sha256']['initial']
            assert all(torch.equal(ck['network'][k],v) for k,v in init['model'].items())
            net.load_state_dict(ck['network'],strict=True)
            proj.load_state_dict(ck['projection'],strict=True)
        models[label]=(net,proj)
    return models

def verify_config():
    cfg=json.loads(CONFIG.read_text())
    assert sha(CONFIG)==(OUT/'evaluation_config.json.sha256').read_text().strip()
    assert cfg['new_pose_inferences']==6000 and len(cfg['conditions'])==6 and len(cfg['models'])==5
    for name,path in cfg['paths'].items():
        assert sha(ROOT/path)==cfg['sha256'][name],f'SHA256 mismatch: {name}'
        if name in ('initial','C_1e-3','C_1e-2','D_1e-3','D_1e-2'):
            assert Path(str(ROOT/path)+'.sha256').read_text().strip()==cfg['sha256'][name]
    return cfg

def verify_clean(cfg,names):
    source=json.loads((ROOT/cfg['paths']['clean_source']).read_text())
    assert source['manifest_sha256']==cfg['sha256']['manifest']
    assert source['initial_sha256']==cfg['sha256']['initial']
    for label in cfg['models']:
        key='Initial_STEP27' if label=='Initial' else label.replace('1e-3','1e-3_STEP27').replace('1e-2','1e-2_STEP28')
        rows=source['results'][key]['rows']
        assert len(rows)==200 and [r['file'] for r in rows]==names
    return source

def read_progress(cfg,names):
    if not PROGRESS.exists():return 0
    lines=PROGRESS.read_text().splitlines()
    assert len(lines)%5==0
    parsed=[json.loads(x) for x in lines]
    for j,row in enumerate(parsed):
        condition=cfg['conditions'][j//(5*200)]['id']
        frame=j//5%200
        model=cfg['models'][j%5]
        assert (row['condition'],row['frame_index'],row['model'],row['file'])==(condition,frame,model,names[frame])
    return len(lines)//5

def main():
    if (OUT/'robustness_comparison.json').exists():raise FileExistsError('final result exists')
    cfg=verify_config()
    setup(cfg['seed'])
    _,_,_,indices,manifest_sha,stat_sha=get_data(ROOT/cfg['paths']['manifest'])
    assert manifest_sha==cfg['sha256']['manifest'] and len(indices)==200
    ds=RGBDataset(ROOT/'external/dsacstar/datasets/7scenes_chess/train')
    names=[Path(ds.rgb_files[i]).name for i in indices]
    assert len(set(names))==200
    verify_clean(cfg,names)
    models=load_models(cfg,manifest_sha,stat_sha)
    done=read_progress(cfg,names)
    print(f"NEW INFERENCE PLAN: {cfg['new_pose_inferences']} total, {done*5} completed, {cfg['new_pose_inferences']-done*5} remaining",flush=True)
    with ThreadPoolExecutor(max_workers=5) as pool, PROGRESS.open('a' if PROGRESS.exists() else 'x') as log:
        for condition_index,condition in enumerate(cfg['conditions']):
            torch.manual_seed(cfg['seed']);np.random.seed(cfg['seed'])
            for frame_index,idx in enumerate(indices):
                if condition_index*200+frame_index<done:continue
                image,gt,_,focal,path=ds[idx]
                rgb=perturb(image,condition)
                futures=[]
                with torch.no_grad():
                    for label in cfg['models']:
                        net,proj=models[label]
                        sc=net(proj(rgb[None].cuda())).cpu()
                        futures.append(pool.submit(pose_job,sc,gt.numpy(),float(focal),rgb.shape[-1],rgb.shape[-2]))
                rows=[]
                for label,future in zip(cfg['models'],futures):
                    error,metrics=future.result()
                    rows.append({'condition':condition['id'],'frame_index':frame_index,
                                 'model':label,'file':Path(path).name,'sequence':Path(path).name[4:6],
                                 'error':error,'translation_cm':metrics[0] if metrics else None,
                                 'rotation_deg':metrics[1] if metrics else None})
                log.write(''.join(json.dumps(row,allow_nan=False)+'\n' for row in rows))
                log.flush()
                if (frame_index+1)%25==0:print(f"PROGRESS {condition['id']} {frame_index+1}/200",flush=True)
    assert len(PROGRESS.read_text().splitlines())==6000
    print('PASS: 6000 perturbation pose rows complete',flush=True)

if __name__=='__main__':main()
