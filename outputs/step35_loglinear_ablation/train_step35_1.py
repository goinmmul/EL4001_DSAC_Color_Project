#!/usr/bin/env python3
"""STEP35.1: resume the same fixed E setting after the audit-only device fix."""
import hashlib,json,math,random,sys
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT),str(ROOT/'external/dsacstar'),str(ROOT/'external/dsacstar-build-abi1')]
from ae_runner import load_initialization,pose_backward
from chess_rgb_init import get_data,setup,rng_state,save_unique
from rgb_init_objective import rgb_init_loss
from network import Network
from src.rgb_dataset import RGBDataset
from loglinear_projection import LogLinearProjection

BASE=Path(__file__).resolve().parent
OUT=BASE/'step35_1'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(path,obj):
    with path.open('x') as f:json.dump(obj,f,indent=2,allow_nan=False);f.write('\n')

def exact_state_equal(actual,reference):
    """Require equal dtype and exact tensor values on the reference device."""
    if actual.dtype != reference.dtype:
        return False
    moved=actual.detach().to(device=reference.device)
    assert moved.device==reference.device and moved.dtype==reference.dtype
    return torch.equal(moved,reference)

def main():
    config_path=BASE/'evaluation_config.json';stat_path=BASE/'calibration_stats.json'
    cfg=json.loads(config_path.read_text());stats=json.loads(stat_path.read_text())
    OUT.mkdir(exist_ok=True)
    if (OUT/'events.jsonl').exists() or (OUT/'checkpoint_00000100.pt').exists() or (OUT/'training_audit.json').exists():
        raise FileExistsError('E run already started or completed; one training run only')
    for k,path in cfg['paths'].items():assert sha(ROOT/path)==cfg['sha256'][k],k
    assert sha(config_path)==stats['config_sha256']
    assert stats['frames']==3400 and math.isfinite(stats['projection_gradient_norm']) and stats['projection_gradient_norm']>0
    setup(17)
    _,_,train,val,manifest_sha,stat_sha=get_data(ROOT/cfg['paths']['manifest'])
    assert manifest_sha==cfg['manifest_sha256']==stats['manifest_sha256']
    assert stat_sha==cfg['dataset_stat_sha256']
    ds=RGBDataset(ROOT/'external/dsacstar/datasets/7scenes_chess/train')
    ckpath=ROOT/cfg['paths']['initial']
    net=Network(torch.zeros(3),False).cuda()
    initial=load_initialization(ckpath,net,manifest_sha,stat_sha)
    original={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
    proj=LogLinearProjection(stats['mu_D'],stats['sigma_D'],stats['mu_E'],stats['sigma_E']).cuda()
    for p in net.parameters():p.requires_grad_(False)
    assert all(not p.requires_grad for p in net.parameters())
    assert [name for name,p in proj.named_parameters() if p.requires_grad]==['logits']
    optimizer=torch.optim.Adam([proj.logits],lr=0.001)
    assert len(optimizer.param_groups)==1 and len(optimizer.param_groups[0]['params'])==1
    assert optimizer.param_groups[0]['params'][0] is proj.logits
    # Network-backprop preflight checks the exact E path without an optimizer step.
    im,_,_,_,_=ds[train[0]]
    net.zero_grad(set_to_none=True);proj.zero_grad(set_to_none=True)
    sc=net(proj(im[None].cuda()))
    sc.square().mean().backward()
    preflight_grad=float(proj.logits.grad.norm())
    assert math.isfinite(preflight_grad) and preflight_grad>0
    assert all(p.grad is None for p in net.parameters())
    assert all(exact_state_equal(v,original[k]) for k,v in net.state_dict().items())
    proj.zero_grad(set_to_none=True)
    setup(17)  # reset all training RNG after preflight

    d_events=[json.loads(x) for x in (ROOT/cfg['paths']['D_log']).read_text().splitlines()]
    d_images=[e['image'] for e in d_events if e['type']=='train']
    assert len(d_images)==100
    generator=torch.Generator().manual_seed(17)
    permutation=[];position=0;events=[]
    start={'type':'start','method':'E','config_sha256':sha(config_path),'calibration_sha256':sha(stat_path),
           'initial_sha256':sha(ckpath),'manifest_sha256':manifest_sha,'preflight_cnn_gradient_norm':preflight_grad}
    with (OUT/'events.jsonl').open('x') as f:f.write(json.dumps(start,allow_nan=False)+'\n')
    for step in range(1,101):
        if position==len(permutation):
            permutation=torch.randperm(len(train),generator=generator).tolist();position=0
        idx=train[permutation[position]];position+=1
        image,pose,_,focal,path=ds[idx]
        name=Path(path).name
        assert name==d_images[step-1],f'D image order mismatch at update {step}'
        optimizer.zero_grad(set_to_none=True)
        scene=net(proj(image[None].cuda()))
        if not torch.isfinite(scene).all():raise FloatingPointError('nonfinite scene coordinate')
        native_seed=random.randint(0,1000000)
        loss=pose_backward(scene,pose,float(focal),image.shape[-2:],native_seed)
        grad=float(proj.logits.grad.norm())
        if not math.isfinite(loss) or not math.isfinite(grad) or grad<=0 or not torch.isfinite(proj.logits.grad).all():
            raise FloatingPointError(f'invalid loss/gradient at update {step}')
        optimizer.step()
        if not torch.isfinite(proj.logits).all():raise FloatingPointError('nonfinite projection weights')
        event={'type':'train','step':step,'image':name,'loss':loss,'gradient_norm':grad,
               'native_seed':native_seed,'projection_weights':proj.weights.detach().cpu().tolist()}
        with (OUT/'events.jsonl').open('a') as f:f.write(json.dumps(event,allow_nan=False)+'\n')
        events.append(event)
        if step%20==0:print(f'E training {step}/100',flush=True)
    net.eval();proj.eval();losses=[]
    with torch.no_grad():
        for idx in val:
            image,pose,_,focal,_=ds[idx]
            value,_,_=rgb_init_loss(net(proj(image[None].cuda())),pose,float(focal),image.shape[-2:])
            if not torch.isfinite(value):raise FloatingPointError('nonfinite validation loss')
            losses.append(float(value))
    validation_loss=float(np.mean(losses))
    with (OUT/'events.jsonl').open('a') as f:f.write(json.dumps({'type':'validation','step':100,'mean_reprojection_loss':validation_loss})+'\n')
    save_unique(OUT/'checkpoint_00000100.pt',{'format':1,'method':'E','config_sha256':sha(config_path),'calibration_sha256':sha(stat_path),
        'initialization_sha256':sha(ckpath),'manifest_sha256':manifest_sha,'dataset_stat_sha256':stat_sha,
        'network':net.state_dict(),'projection':proj.state_dict(),'optimizer':optimizer.state_dict(),
        'step':100,'permutation':permutation,'position':position,'sampler_rng':generator.get_state(),'rng':rng_state()})
    changed=sum(not exact_state_equal(v,original[k]) for k,v in net.state_dict().items())
    if changed:raise ValueError('CNN changed')
    weights=proj.weights.detach().cpu().tolist()
    audit={'completed_updates':100,'initial_rgb_weights':[.299,.587,.114],'final_rgb_weights':weights,
        'rgb_weight_l1_change':sum(abs(a-b) for a,b in zip(weights,(.299,.587,.114))),
        'cnn_state_entries_changed':changed,'first_training_loss':events[0]['loss'],'last_training_loss':events[-1]['loss'],
        'training_loss_min':min(e['loss'] for e in events),'training_loss_max':max(e['loss'] for e in events),
        'nan_inf_count':0,'gradient_norm_min':min(e['gradient_norm'] for e in events),
        'gradient_norm_max':max(e['gradient_norm'] for e in events),
        'gradient_norm_mean':float(np.mean([e['gradient_norm'] for e in events])),
        'validation_loss_gt_pose_objective':validation_loss,'image_order_matched_D':True,
        'preflight_cnn_gradient_norm':preflight_grad,
        'checkpoint_sha256':sha(OUT/'checkpoint_00000100.pt'),
        'config_sha256':sha(config_path),'calibration_sha256':sha(stat_path),
        'D_code_unchanged':all(sha(ROOT/cfg['paths'][k])==cfg['sha256'][k] for k in ('D_runner','D_projection','D_pose_eval','D_photometric'))}
    assert audit['checkpoint_sha256']==(OUT/'checkpoint_00000100.pt.sha256').read_text().strip()
    assert audit['D_code_unchanged']
    save(OUT/'training_audit.json',audit)
    print('PASS E training and checkpoint integrity',flush=True)

if __name__=='__main__':main()
