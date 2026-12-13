#!/usr/bin/env python3
"""One-time, training-only, all-pixel calibration and projection preflight."""
import hashlib, json, math, sys
from pathlib import Path
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT),str(ROOT/'external/dsacstar')]
from chess_rgb_init import get_data, setup
from src.rgb_dataset import RGBDataset
from src.color_projection import LearnedLinearProjection
from loglinear_projection import LogLinearProjection, EPSILON

OUT=Path(__file__).resolve().parent
MANIFEST=ROOT/'outputs/chess_phase5_1/split_manifest.json'
INITIAL=ROOT/'outputs/chess_initialization_20000/step15000/checkpoint_00015000.pt'
D=ROOT/'outputs/cd_pilot_15k_lr1e3_100/D/checkpoint_00000100.pt'
STEP30=ROOT/'outputs/step30_photometric_robustness/evaluation_config.json'

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(path,obj):
    with path.open('x') as f:json.dump(obj,f,indent=2,allow_nan=False);f.write('\n')

def main():
    if (OUT/'evaluation_config.json').exists() or (OUT/'calibration_stats.json').exists():
        raise FileExistsError('STEP35 configuration or calibration already exists')
    setup(17)
    _,_,train,val,manifest_sha,stat_sha=get_data(MANIFEST)
    assert len(train)==3400 and len(val)==200
    assert sha(INITIAL)==Path(str(INITIAL)+'.sha256').read_text().strip()
    assert sha(D)==Path(str(D)+'.sha256').read_text().strip()
    old=json.loads((ROOT/'outputs/cd_pilot_15k_lr1e3_100/D/events.jsonl').read_text().splitlines()[0])
    cfg_d=old['provenance']['config']
    assert (cfg_d['updates'],cfg_d['seed'],cfg_d['lr'],cfg_d['train_network'])==(100,17,0.001,False)
    assert old['provenance']['manifest_sha256']==manifest_sha
    assert old['provenance']['dataset_stat_sha256']==stat_sha
    assert old['provenance']['initialization_sha256']==sha(INITIAL)
    step30=json.loads(STEP30.read_text());assert step30['seed']==17 and len(step30['conditions'])==6
    config={
        'status':'fixed before E training and inference; post-Test validation supplement',
        'method':'E','formula':'F=sum(softmax(logits)_c * log(RGB_c + 1/255)); gray=clip(mu_D+(F-mu_E)*sigma_D/sigma_E,0,1); output=(gray-0.4)/0.25',
        'epsilon':EPSILON,'initial_weights':[.299,.587,.114],
        'calibration':'all pixels of 3400 locked training frames only; resized RGB [0,1]; unperturbed; fixed before training',
        'training':{'seed':17,'updates':100,'lr':0.001,'optimizer':'Adam','batch_size':1,'cnn_frozen':True,'sampler':'same torch.randperm generator and train-index order as STEP26 D','objective':'native DSAC* pose backward_rgb'},
        'validation':{'sequences':['01','02','04','06'],'frames_per_sequence':50,'total_frames':200,'E0':['clean'],'E':['clean']+[x['id'] for x in step30['conditions']],'new_inferences':1600},
        'photometric_conditions':step30['conditions'],
        'paths':{'manifest':str(MANIFEST.relative_to(ROOT)),'initial':str(INITIAL.relative_to(ROOT)),'D_checkpoint':str(D.relative_to(ROOT)),
                 'D_log':'outputs/cd_pilot_15k_lr1e3_100/D/events.jsonl','step30_config':str(STEP30.relative_to(ROOT)),
                 'D_runner':'scripts/ae_runner.py','D_projection':'src/color_projection.py','D_pose_eval':'scripts/chess_pose_eval.py',
                 'D_photometric':'outputs/step30_photometric_robustness/run_step30.py'},
    }
    config['sha256']={key:sha(ROOT/path) for key,path in config['paths'].items()}
    config['manifest_sha256']=manifest_sha;config['dataset_stat_sha256']=stat_sha
    save(OUT/'evaluation_config.json',config)
    ds=RGBDataset(ROOT/'external/dsacstar/datasets/7scenes_chess/train')
    initial_weights=LearnedLinearProjection().weights.detach().cpu()
    count=0;d_sum=d_sq=f_sum=f_sq=0.
    for n,i in enumerate(train,1):
        rgb,_,_,_,_=ds[i]
        d=(rgb*initial_weights.view(3,1,1)).sum(0)
        f=(torch.log(rgb+EPSILON)*initial_weights.view(3,1,1)).sum(0)
        count+=d.numel();d_sum+=float(d.double().sum());d_sq+=float(d.double().square().sum())
        f_sum+=float(f.double().sum());f_sq+=float(f.double().square().sum())
        if n%500==0:print(f'calibration first pass {n}/3400',flush=True)
    mu_d=d_sum/count;mu_e=f_sum/count
    sigma_d=math.sqrt(max(0.,d_sq/count-mu_d**2));sigma_e=math.sqrt(max(0.,f_sq/count-mu_e**2))
    if not all(math.isfinite(x) for x in (mu_d,mu_e,sigma_d,sigma_e)) or sigma_d<=0 or sigma_e<=0:
        raise ValueError('invalid calibration standard deviation')
    proj=LogLinearProjection(mu_d,sigma_d,mu_e,sigma_e).eval()
    assert torch.allclose(proj.weights,initial_weights,atol=0,rtol=0)
    e_sum=e_sq=mae_sum=clip_count=0.
    for n,i in enumerate(train,1):
        rgb,_,_,_,_=ds[i]
        d=(rgb*initial_weights.view(3,1,1)).sum(0,keepdim=True)
        _,adjusted,e=proj.components(rgb[None]);e=e[0];adjusted=adjusted[0]
        e_sum+=float(e.double().sum());e_sq+=float(e.double().square().sum())
        mae_sum+=float((e-d).double().abs().sum())
        clip_count+=int(((adjusted<=0)|(adjusted>=1)).sum())
        if n%500==0:print(f'calibration second pass {n}/3400',flush=True)
    e_mean=e_sum/count;e_std=math.sqrt(max(0.,e_sq/count-e_mean**2))
    # Boundary and gradient checks on synthetic and one actual training image.
    boundary={}
    for name,value in [('zero',0.),('black',0.),('white',1.),('constant',.5)]:
        x=torch.full((1,3,8,9),value)
        y=proj(x);_,_,gray=proj.components(x)
        assert y.shape==(1,1,8,9) and torch.isfinite(y).all() and torch.isfinite(gray).all()
        assert gray.min()>=0 and gray.max()<=1
        boundary[name]={'output_min':float(y.min()),'output_max':float(y.max()),'finite':True}
    rgb,_,_,_,_=ds[train[0]]
    proj.zero_grad(set_to_none=True)
    y=proj(rgb[None]);y.square().mean().backward()
    gradient=float(proj.logits.grad.norm())
    assert math.isfinite(gradient) and gradient>0
    stats={'manifest_sha256':manifest_sha,'config_sha256':sha(OUT/'evaluation_config.json'),
           'frames':3400,'pixel_count':count,'mu_D':mu_d,'sigma_D':sigma_d,'mu_E':mu_e,'sigma_E':sigma_e,
           'initial_D_gray_mean':mu_d,'initial_D_gray_std':sigma_d,'initial_E_gray_mean_after_clip':e_mean,
           'initial_E_gray_std_after_clip':e_std,'initial_D_vs_E_gray_mae':mae_sum/count,
           'initial_D_vs_E_normalized_mae':4*mae_sum/count,'initial_E_clipping_ratio':clip_count/count,
           'synthetic_preflight':boundary,'projection_gradient_norm':gradient,
           'd_code_unchanged_sha256':{k:config['sha256'][k] for k in ('D_runner','D_projection','D_pose_eval','D_photometric')}}
    save(OUT/'calibration_stats.json',stats)
    print('PASS calibration and projection preflight',flush=True)

if __name__=='__main__':main()
