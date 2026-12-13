#!/usr/bin/env python3
"""STEP35.1 validation-only E0/E pose inference; ordered resumable rows."""
import hashlib,json,math,sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
BASE=Path(__file__).resolve().parent
OUT=BASE/'step35_1'
sys.path[:0]=[str(BASE),str(ROOT/'scripts'),str(ROOT),str(ROOT/'external/dsacstar'),str(ROOT/'external/dsacstar-build-abi1')]
from chess_rgb_init import get_data,setup
from chess_pose_eval import estimate,error_metrics
from network import Network
from src.rgb_dataset import RGBDataset
from loglinear_projection import LogLinearProjection

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(path,obj):
    with path.open('x') as f:json.dump(obj,f,indent=2,allow_nan=False);f.write('\n')
def perturb(rgb,c):
    if c=='clean':return rgb
    if c['kind']=='brightness':return (c['factor']*rgb).clamp(0,1)
    if c['kind']=='contrast':return (0.5+c['factor']*(rgb-0.5)).clamp(0,1)
    if c['kind']=='channel_gain':return (torch.tensor(c['gain'],dtype=rgb.dtype).view(3,1,1)*rgb).clamp(0,1)
    raise ValueError(c)
def pose_job(sc,gt,focal,width,height):
    pose,reason=estimate(sc,focal,width,height)
    errors,error=error_metrics(pose,gt) if reason is None else (None,reason)
    return errors,error

def main():
    cfgpath=BASE/'evaluation_config.json';stats_path=BASE/'calibration_stats.json'
    train_path=OUT/'training_audit.json';pre_path=OUT/'preflight_audit.json'
    cfg=json.loads(cfgpath.read_text());stats=json.loads(stats_path.read_text())
    audit=json.loads(train_path.read_text());pre=json.loads(pre_path.read_text())
    assert pre['status']=='PASS' and audit['completed_updates']==100 and audit['cnn_state_entries_changed']==0
    assert audit['nan_inf_count']==0 and audit['image_order_matched_D'] and audit['D_code_unchanged']
    assert sha(cfgpath)==audit['config_sha256']==stats['config_sha256']
    assert sha(stats_path)==audit['calibration_sha256']
    ckpath=OUT/'checkpoint_00000100.pt'
    assert sha(ckpath)==audit['checkpoint_sha256']==Path(str(ckpath)+'.sha256').read_text().strip()
    for k,p in cfg['paths'].items():assert sha(ROOT/p)==cfg['sha256'][k],k
    setup(17)
    _,_,_,val,manifest_sha,stat_sha=get_data(ROOT/cfg['paths']['manifest'])
    assert len(val)==200 and manifest_sha==cfg['manifest_sha256']
    assert stat_sha==cfg['dataset_stat_sha256']
    ds=RGBDataset(ROOT/'external/dsacstar/datasets/7scenes_chess/train')
    names=[Path(ds.rgb_files[i]).name for i in val]
    assert len(set(names))==200
    net=Network(torch.zeros(3),False).cuda().eval()
    init=torch.load(ROOT/cfg['paths']['initial'],map_location='cpu',weights_only=False)
    net.load_state_dict(init['model'],strict=True)
    checkpoint=torch.load(ckpath,map_location='cpu',weights_only=False)
    assert checkpoint['step']==100 and checkpoint['method']=='E'
    assert checkpoint['config_sha256']==sha(cfgpath) and checkpoint['calibration_sha256']==sha(stats_path)
    assert all(torch.equal(v.cpu(),init['model'][k]) for k,v in checkpoint['network'].items())
    projections={m:LogLinearProjection(stats['mu_D'],stats['sigma_D'],stats['mu_E'],stats['sigma_E']).cuda().eval() for m in ('E0','E')}
    projections['E'].load_state_dict(checkpoint['projection'],strict=True)
    conditions=[('clean','E0'),('clean','E')]+[(c,'E') for c in cfg['photometric_conditions']]
    jobs=[(c,m,k,i) for c,m in conditions for k,i in enumerate(val)]
    assert len(jobs)==cfg['validation']['new_inferences']==1600
    run_cfg={'status':'fixed before first STEP35.1 pose inference','parent_config_sha256':sha(cfgpath),
             'calibration_sha256':sha(stats_path),'checkpoint_sha256':sha(ckpath),
             'preflight_audit_sha256':sha(pre_path),'training_audit_sha256':sha(train_path),
             'manifest_sha256':manifest_sha,'source_step34_sha256':sha(ROOT/'outputs/step34_fixed_color_ablation/fixed_color_comparison.json'),
             'source_step30_sha256':sha(ROOT/'outputs/step30_photometric_robustness/robustness_comparison.json'),
             'jobs':1600,'seed':17,'pose':'fresh chess_pose_eval.estimate worker per image; same 64/10px/100px/8 settings as D',
             'order':['E0 clean 200','E clean 200']+[f"E {c['id']} 200" for c in cfg['photometric_conditions']]}
    run_cfg_path=OUT/'evaluation_run_config.json'
    if not run_cfg_path.exists():save(run_cfg_path,run_cfg)
    else:assert json.loads(run_cfg_path.read_text())==run_cfg
    rows_path=OUT/'pose_rows.jsonl'
    existing=[json.loads(x) for x in rows_path.read_text().splitlines()] if rows_path.exists() else []
    assert len(existing)<=1600
    for j,row in enumerate(existing):
        c,m,k,_=jobs[j]
        cid='clean' if c=='clean' else c['id']
        assert (row['condition'],row['model'],row['frame_index'],row['file'])==(cid,m,k,names[k])
    print(f'NEW INFERENCE PLAN: 1600 total, {len(existing)} completed, {1600-len(existing)} remaining',flush=True)
    if len(existing)==1600:return
    with ThreadPoolExecutor(max_workers=5) as pool,rows_path.open('a' if rows_path.exists() else 'x') as log:
        for start in range(len(existing),1600,5):
            active=[]
            for j in range(start,min(1600,start+5)):
                c,m,k,i=jobs[j]
                image,gt,_,focal,path=ds[i]
                rgb=perturb(image,c)
                with torch.no_grad():sc=net(projections[m](rgb[None].cuda())).cpu()
                future=pool.submit(pose_job,sc,gt.numpy(),float(focal),rgb.shape[-1],rgb.shape[-2])
                active.append((j,c,m,k,path,future))
            for j,c,m,k,path,future in active:
                errors,error=future.result()
                name=Path(path).name
                row={'condition':'clean' if c=='clean' else c['id'],'model':m,'frame_index':k,
                     'file':name,'sequence':name[4:6],'error':error,
                     'translation_cm':errors[0] if errors else None,'rotation_deg':errors[1] if errors else None}
                log.write(json.dumps(row,allow_nan=False)+'\n')
            log.flush()
            if (start+5)%100==0:print(f'E pose progress {start+5}/1600',flush=True)
    assert len(rows_path.read_text().splitlines())==1600
    print('PASS 1600 E0/E validation pose rows complete',flush=True)

if __name__=='__main__':main()
