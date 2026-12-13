#!/usr/bin/env python3
"""Controlled A-E runner. E is deliberately unavailable until its formula is approved."""
import argparse, copy, hashlib, json, math, os, random, sys, multiprocessing as mp
from dataclasses import dataclass, asdict
from pathlib import Path
import numpy as np
import torch
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'), str(ROOT), str(ROOT/'external/dsacstar'), str(ROOT/'external/dsacstar-build-abi1')]
from src.color_projection import FixedProjection, LearnedLinearProjection, CHANNEL_WEIGHTS
from src.rgb_dataset import RGBDataset
from chess_rgb_init import get_data, setup, rng_state, restore_rng, save_unique
from rgb_init_objective import rgb_init_loss
from network import Network

IDS = ('A','B-R','B-G','B-B','C','D','E')
OBJECTIVES = {'A':'reprojection','B-R':'reprojection','B-G':'reprojection','B-B':'reprojection','C':'reprojection','D':'pose','E':'pose'}

@dataclass(frozen=True)
class Config:
    experiment: str
    initialization: str
    manifest: str
    output_dir: str
    updates: int
    seed: int = 17
    lr: float = 1e-6
    save_every: int = 100
    validate_every: int = 100
    train_network: bool = True
    scheduler: str = 'constant'
    objective: str = ''
    def check(self):
        if self.experiment not in IDS: raise ValueError('unknown experiment')
        if self.experiment == 'E': raise ValueError('E HOLD: log-linear formula and normalization are undefined in protocol')
        if self.objective and self.objective != OBJECTIVES[self.experiment]: raise ValueError('objective conflicts with experiment')
        if self.updates < 1 or self.lr <= 0 or self.save_every < 1 or self.validate_every < 1 or self.scheduler != 'constant': raise ValueError('invalid budget, optimizer or scheduler')
        if not self.initialization or not self.manifest: raise ValueError('initialization and locked manifest required')

def projection_for(experiment):
    if experiment == 'A': return None  # upstream PIL 8-bit grayscale path
    if experiment.startswith('B-'):
        name={'B-R':'red','B-G':'green','B-B':'blue'}[experiment]
        return FixedProjection(CHANNEL_WEIGHTS[name])
    if experiment in ('C','D'): return LearnedLinearProjection()
    raise ValueError('unsupported experiment')

def load_initialization(path, net, expected_manifest, expected_stat):
    path=Path(path); side=Path(str(path)+'.sha256')
    if not side.exists() or hashlib.sha256(path.read_bytes()).hexdigest()!=side.read_text().strip(): raise ValueError('checkpoint checksum mismatch')
    ck=torch.load(path,map_location='cpu',weights_only=False) # trusted local project artifact only
    cfg=ck.get('config',{})
    if cfg.get('manifest_sha256')!=expected_manifest or cfg.get('dataset_stat_sha256')!=expected_stat: raise ValueError('initialization dataset mismatch')
    if cfg.get('full_network') is not True: raise ValueError('full-network architecture required')
    net.load_state_dict(ck['model'],strict=True)
    return ck

def _pose_worker(queue, scene, pose, focal, image_size, seed):
    try:
        import dsacstar
        coords=torch.from_numpy(scene).contiguous();gradient=torch.zeros_like(coords)
        height,width=image_size
        loss=dsacstar.backward_rgb(coords,gradient,torch.from_numpy(pose),64,10.,float(focal),width/2,height/2,1.,100.,100.,100.,100.,8,int(seed))
        queue.put((float(loss),gradient.numpy(),None))
    except BaseException as error:
        queue.put((None,None,repr(error)))

def pose_backward(sc, pose, focal, image_size, seed):
    # Upstream ThreadRand::init seeds only its first call and retains process-global
    # C++ RNG state. A fresh process per update makes a saved Python RNG seed
    # sufficient for exact replay without changing upstream DSAC*.
    ctx=mp.get_context('spawn');queue=ctx.Queue()
    process=ctx.Process(target=_pose_worker,args=(queue,sc.detach().cpu().contiguous().numpy(),pose.cpu().numpy(),focal,image_size,seed))
    process.start()
    try:
        loss,gradient,error=queue.get(timeout=120)
    except Exception:
        process.terminate();process.join();queue.close();raise RuntimeError('DSAC* pose worker timed out or failed')
    process.join(timeout=5);queue.close()
    if process.exitcode!=0 or error is not None:raise RuntimeError(f'DSAC* pose worker failed: {error}, exit={process.exitcode}')
    grad=torch.from_numpy(gradient)
    if not math.isfinite(loss) or not torch.isfinite(grad).all(): raise FloatingPointError('nonfinite DSAC* pose loss or gradient')
    torch.autograd.backward(sc,grad.to(sc.device))
    return loss

def main():
    p=argparse.ArgumentParser();p.add_argument('--experiment',choices=IDS,required=True);p.add_argument('--initialization',required=True);p.add_argument('--manifest',default=str(ROOT/'outputs/chess_phase5_1/split_manifest.json'));p.add_argument('--output-dir',required=True);p.add_argument('--updates',type=int,required=True);p.add_argument('--seed',type=int,default=17);p.add_argument('--lr',type=float,default=1e-6);p.add_argument('--save-every',type=int,default=100);p.add_argument('--validate-every',type=int,default=100);p.add_argument('--resume');p.add_argument('--freeze-network',action='store_true');a=p.parse_args()
    cfg=Config(a.experiment,a.initialization,a.manifest,a.output_dir,a.updates,a.seed,a.lr,a.save_every,a.validate_every,not a.freeze_network);cfg.check()
    if not torch.cuda.is_available():raise RuntimeError('CUDA required for official Network')
    out=Path(cfg.output_dir);out.mkdir(parents=True,exist_ok=True);log=out/'events.jsonl'
    if log.exists():raise FileExistsError('output log exists; resume into a new directory')
    setup(cfg.seed)
    upstream_train,upstream_val,train,valid,manifest_sha,stat_sha=get_data(Path(cfg.manifest))
    rgb_train=RGBDataset(ROOT/'external/dsacstar/datasets/7scenes_chess/train') if cfg.experiment!='A' else None
    rgb_val=RGBDataset(ROOT/'external/dsacstar/datasets/7scenes_chess/train') if cfg.experiment!='A' else None
    net=Network(torch.zeros(3),False).cuda();init=load_initialization(cfg.initialization,net,manifest_sha,stat_sha)
    proj=projection_for(cfg.experiment);proj=proj.cuda() if proj is not None else None
    if not cfg.train_network:
        for par in net.parameters():par.requires_grad_(False)
    params=[p for p in net.parameters() if p.requires_grad]+([p for p in proj.parameters() if p.requires_grad] if proj else [])
    if not params:raise ValueError('no trainable parameters')
    optimizer=torch.optim.Adam(params,lr=cfg.lr)
    provenance={'config':asdict(cfg),'manifest_sha256':manifest_sha,'dataset_stat_sha256':stat_sha,'initialization_sha256':hashlib.sha256(Path(cfg.initialization).read_bytes()).hexdigest(),'initialization_step':init.get('step'),'runner_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'torch':torch.__version__,'upstream_commit':'308775fa2210c29a3f3e6beab418ed48c8fdc30a'}
    generator=torch.Generator().manual_seed(cfg.seed);permutation=[];position=0;step=0
    if a.resume:
        source=Path(a.resume);side=Path(str(source)+'.sha256')
        if hashlib.sha256(source.read_bytes()).hexdigest()!=side.read_text().strip():raise ValueError('resume checksum mismatch')
        ck=torch.load(source,map_location='cpu',weights_only=False)
        old=copy.deepcopy(provenance);old['config']['updates']=ck['provenance']['config']['updates'];old['config']['output_dir']=ck['provenance']['config']['output_dir']
        if ck['provenance']!=old:raise ValueError('resume configuration or data mismatch')
        net.load_state_dict(ck['network'],strict=True)
        if proj is not None:proj.load_state_dict(ck['projection'],strict=True)
        optimizer.load_state_dict(ck['optimizer']);step=ck['step'];permutation=ck['permutation'];position=ck['position'];generator.set_state(ck['sampler_rng']);restore_rng(ck['rng'])
        if cfg.updates<=step:raise ValueError('updates must exceed checkpoint step')
        with log.open('x') as f:f.write(json.dumps({'type':'resume','step':step,'source':str(source)})+'\n')
    else:
        with log.open('x') as f:f.write(json.dumps({'type':'start','provenance':provenance})+'\n')
    ds=upstream_train if cfg.experiment=='A' else rgb_train
    vds=upstream_val if cfg.experiment=='A' else rgb_val
    def forward(image):return net(image[None].cuda() if proj is None else proj(image[None].cuda()))
    while step<cfg.updates:
        if position==len(permutation):permutation=torch.randperm(len(train),generator=generator).tolist();position=0
        idx=train[permutation[position]];position+=1
        image,pose,_,focal,path=ds[idx];optimizer.zero_grad(set_to_none=True)
        sc=forward(image)
        if OBJECTIVES[cfg.experiment]=='pose':loss=pose_backward(sc,pose,float(focal),image.shape[-2:],random.randint(0,1000000));valid_count=None
        else:
            value,valid_count,_=rgb_init_loss(sc,pose,float(focal),image.shape[-2:]);value.backward();loss=float(value.detach())
        for par in params:
            if par.grad is not None and not torch.isfinite(par.grad).all():raise FloatingPointError('nonfinite gradient')
        gradient_norm=math.sqrt(sum(float(torch.sum(par.grad.detach().double().square())) for par in params if par.grad is not None))
        if not math.isfinite(gradient_norm):raise FloatingPointError('nonfinite gradient norm')
        optimizer.step();step+=1
        event={'type':'train','step':step,'image':Path(path).name,'loss':loss,'valid':valid_count,'gradient_norm':gradient_norm,'projection_weights':proj.weights.detach().cpu().tolist() if proj is not None else None}
        with log.open('a') as f:f.write(json.dumps(event,allow_nan=False)+'\n')
        if step%cfg.validate_every==0 or step==cfg.updates:
            net.eval();losses=[]
            with torch.no_grad():
                for idx in valid:
                    image,pose,_,focal,_=vds[idx];value,_,_=rgb_init_loss(forward(image),pose,float(focal),image.shape[-2:]);losses.append(float(value))
            net.train()
            with log.open('a') as f:f.write(json.dumps({'type':'validation','step':step,'mean_reprojection_loss':float(np.mean(losses))})+'\n')
        if step%cfg.save_every==0 or step==cfg.updates:
            save_unique(out/f'checkpoint_{step:08d}.pt',{'format':1,'provenance':provenance,'network':net.state_dict(),'projection':proj.state_dict() if proj else None,'optimizer':optimizer.state_dict(),'step':step,'permutation':permutation,'position':position,'sampler_rng':generator.get_state(),'rng':rng_state()})
if __name__=='__main__':main()
