#!/usr/bin/env python3
"""Read-only full STEP35.1 preflight; reuse the locked calibration values."""
import hashlib,json,math,sys
from pathlib import Path
import torch

ROOT=Path(__file__).resolve().parents[2]
BASE=Path(__file__).resolve().parent
OUT=BASE/'step35_1'
sys.path[:0]=[str(BASE),str(ROOT/'scripts'),str(ROOT),str(ROOT/'external/dsacstar'),str(ROOT/'external/dsacstar-build-abi1')]
from chess_rgb_init import get_data,setup
from network import Network
from src.rgb_dataset import RGBDataset
from src.color_projection import LearnedLinearProjection
from loglinear_projection import LogLinearProjection,EPSILON
from train_step35_1 import exact_state_equal

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def moments(s,q,n):
    m=s/n
    return m,math.sqrt(max(0.,q/n-m*m))

def main():
    if (OUT/'preflight_audit.json').exists():raise FileExistsError('preflight audit already exists')
    cfgpath=BASE/'evaluation_config.json';statpath=BASE/'calibration_stats.json'
    cfg=json.loads(cfgpath.read_text());stats=json.loads(statpath.read_text())
    old=json.loads((BASE/'training_audit.json').read_text())
    assert old['status']=='HOLD' and old['completed_updates']==0
    assert sha(cfgpath)==stats['config_sha256']==old['evaluation_config_sha256']
    assert sha(statpath)==old['calibration_stats_sha256']
    assert cfg['epsilon']==EPSILON and cfg['training']=={'seed':17,'updates':100,'lr':0.001,'optimizer':'Adam','batch_size':1,'cnn_frozen':True,'sampler':'same torch.randperm generator and train-index order as STEP26 D','objective':'native DSAC* pose backward_rgb'}
    assert stats['frames']==3400 and stats['pixel_count']==1044480000
    for k,p in cfg['paths'].items():
        assert sha(ROOT/p)==cfg['sha256'][k],k
    for k in ('initial','D_checkpoint'):
        path=ROOT/cfg['paths'][k]
        assert Path(str(path)+'.sha256').read_text().strip()==sha(path)
    setup(17)
    _,_,train,val,manifest_sha,stat_sha=get_data(ROOT/cfg['paths']['manifest'])
    assert len(train)==3400 and len(val)==200 and manifest_sha==cfg['manifest_sha256']
    assert stat_sha==cfg['dataset_stat_sha256']
    ds=RGBDataset(ROOT/'external/dsacstar/datasets/7scenes_chess/train')
    d=LearnedLinearProjection().eval()
    e=LogLinearProjection(stats['mu_D'],stats['sigma_D'],stats['mu_E'],stats['sigma_E']).eval()
    assert torch.equal(d.weights,e.weights)
    assert torch.equal(d.weights,torch.tensor(cfg['initial_weights']).log().softmax(0))
    boundary={}
    for name,value in [('zero',0.),('black',0.),('white',1.),('constant',.5)]:
        x=torch.full((1,3,8,9),value)
        f,pre,gray=e.components(x);y=e(x)
        assert f.shape==pre.shape==gray.shape==y.shape==(1,1,8,9)
        assert torch.isfinite(f).all() and torch.isfinite(pre).all() and torch.isfinite(gray).all() and torch.isfinite(y).all()
        assert 0<=float(gray.min())<=float(gray.max())<=1
        boundary[name]={'normalized_min':float(y.min()),'normalized_max':float(y.max()),'gray_min':float(gray.min()),'gray_max':float(gray.max())}
    n=0;dsum=dsq=fsum=fsq=esum=esq=mae=0.;clipped=0
    for count,i in enumerate(train,1):
        rgb,_,_,_,_=ds[i]
        dg=(rgb*d.weights.detach().view(3,1,1)).sum(0,keepdim=True)
        f,pre,eg=e.components(rgb[None]);f=f[0];pre=pre[0];eg=eg[0]
        n+=dg.numel()
        dsum+=float(dg.double().sum());dsq+=float(dg.double().square().sum())
        fsum+=float(f.double().sum());fsq+=float(f.double().square().sum())
        esum+=float(eg.double().sum());esq+=float(eg.double().square().sum())
        mae+=float((eg-dg).double().abs().sum())
        clipped+=int(((pre<=0)|(pre>=1)).sum())
        if count%1000==0:print(f'preflight train pixels {count}/3400',flush=True)
    dm,dsd=moments(dsum,dsq,n);fm,fsd=moments(fsum,fsq,n);em,esd=moments(esum,esq,n)
    checks={'mu_D':dm,'sigma_D':dsd,'mu_E':fm,'sigma_E':fsd,
            'initial_E_gray_mean_after_clip':em,'initial_E_gray_std_after_clip':esd,
            'initial_D_vs_E_gray_mae':mae/n,'initial_E_clipping_ratio':clipped/n}
    for k,value in checks.items():
        target=stats[k]
        assert math.isfinite(value) and abs(value-target)<1e-7,(k,value,target)
    assert fsd>0 and dsd>0
    sample,_,_,_,_=ds[train[0]]
    e.zero_grad(set_to_none=True)
    y=e(sample[None]);y.square().mean().backward()
    g=float(e.logits.grad.norm())
    assert math.isfinite(g) and g>0 and torch.isfinite(e.logits.grad).all()
    assert abs(g-stats['projection_gradient_norm'])<1e-5
    net=Network(torch.zeros(3),False).cuda()
    ck=torch.load(ROOT/cfg['paths']['initial'],map_location='cpu',weights_only=False)
    assert ck['step']==15000 and ck['config']['manifest_sha256']==manifest_sha
    net.load_state_dict(ck['model'],strict=True)
    reference={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
    for p in net.parameters():p.requires_grad_(False)
    e=e.cuda()
    optimizer=torch.optim.Adam([e.logits],lr=0.001)
    assert len(optimizer.param_groups)==1 and len(optimizer.param_groups[0]['params'])==1
    assert optimizer.param_groups[0]['params'][0] is e.logits
    assert all(not p.requires_grad for p in net.parameters())
    net.zero_grad(set_to_none=True);e.zero_grad(set_to_none=True)
    sc=net(e(sample[None].cuda()))
    sc.square().mean().backward()
    cnn_grad=float(e.logits.grad.norm())
    assert math.isfinite(cnn_grad) and cnn_grad>0 and all(p.grad is None for p in net.parameters())
    state=net.state_dict()
    assert all(v.dtype==reference[k].dtype for k,v in state.items())
    assert all(exact_state_equal(v,reference[k]) for k,v in state.items())
    OUT.mkdir(exist_ok=True)
    audit={'status':'PASS','old_hold_audit_sha256':sha(BASE/'training_audit.json'),
           'evaluation_config_sha256':sha(cfgpath),'calibration_stats_sha256':sha(statpath),
           'manifest_sha256':manifest_sha,'initial_checkpoint_sha256':sha(ROOT/cfg['paths']['initial']),
           'training_frames':3400,'validation_frames_used_for_calibration':0,'test_frames_used':0,
           'epsilon':EPSILON,'recomputed_training_moments':checks,'synthetic_inputs':boundary,
           'projection_gradient_norm':g,'cnn_to_projection_gradient_norm':cnn_grad,
           'cnn_frozen':True,'optimizer_parameters':['E.logits'],
           'cnn_state_dtype_equal':True,'cnn_state_device_after_move_equal':True,'cnn_state_exact_equal':True,
           'D_code_sha256_unchanged':{k:cfg['sha256'][k] for k in ('D_runner','D_projection','D_pose_eval','D_photometric')}}
    with (OUT/'preflight_audit.json').open('x') as f:json.dump(audit,f,indent=2,allow_nan=False);f.write('\n')
    print('PASS full STEP35.1 preflight',flush=True)

if __name__=='__main__':main()
