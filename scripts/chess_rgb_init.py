#!/usr/bin/env python3
"""Manifest-locked DSAC* RGB-only initialization; checkpoints are trusted local files."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse, hashlib, json, random, re, sys, time, tempfile, ctypes
from pathlib import Path
import numpy as np
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'external/dsacstar'))
from dataset import CamLocDataset
from network import Network
from rgb_init_objective import rgb_init_loss
MANIFEST_SHA = '3b8addb5cbf97b45b3a38b74aa14bf69c799a88248dac54f3886b34474a6e8d2'

def setup(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(4); torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True

def get_data(manifest):
    raw=manifest.read_bytes(); digest=hashlib.sha256(raw).hexdigest()
    if digest != MANIFEST_SHA: raise ValueError('manifest does not match frozen blocked phase 5.1 manifest')
    records=json.loads(raw)['records']; root=ROOT/'external/dsacstar/datasets/7scenes_chess/train'
    train=CamLocDataset(str(root),mode=0,augment=True); valid=CamLocDataset(str(root),mode=0,augment=False)
    if len(records)!=4000 or len(train)!=4000: raise ValueError('unexpected dataset size')
    seen=set(); training=[]; validation=[]; embargo=[]; file_fingerprint=hashlib.sha256()
    for i,r in enumerate(records):
        names=[Path(train.rgb_files[i]).name,Path(train.pose_files[i]).name,Path(train.calibration_files[i]).name]
        if names != [r['image'],r['pose'],r['calibration']]: raise ValueError('manifest and upstream loader files differ')
        m=re.fullmatch(r'seq-(01|02|04|06)-frame-(\d{6})\.color\.png',names[0])
        if not m or names[0] in seen: raise ValueError('invalid, duplicate or test sequence')
        seq, frame=m.group(1),int(m.group(2)); key=f'seq-{seq}-frame-{frame:06d}'
        if names[1:] != [key+'.pose.txt',key+'.calibration.txt']: raise ValueError('file key mismatch')
        if frame >= 1000: raise ValueError('unexpected frame')
        split='validation' if 400<=frame<=449 else 'embargo' if 350<=frame<=499 else 'train'
        if r['split']!=split: raise ValueError('split violation')
        seen.add(names[0]); ({'validation':validation,'train':training,'embargo':embargo}[split]).append(i)
        for path in (train.rgb_files[i],train.pose_files[i],train.calibration_files[i]):
            f=Path(path); st=f.stat(); file_fingerprint.update(f'{f.name}\0{st.st_size}\0{st.st_mtime_ns}\n'.encode())
    if len(training)!=3400 or len(validation)!=200 or len(embargo)!=400: raise ValueError('unexpected split counts')
    return train,valid,training,validation,digest,file_fingerprint.hexdigest()

def rng_state():
    return {'python':random.getstate(),'numpy':np.random.get_state(),'torch':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state_all()}
def restore_rng(s):
    random.setstate(s['python']);np.random.set_state(s['numpy']);torch.set_rng_state(s['torch']);torch.cuda.set_rng_state_all(s['cuda'])

def save_unique(path,payload):
    # A same-directory temporary file is published atomically without replacement.
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.checkpoint-', delete=False) as f:
            tmp = Path(f.name); torch.save(payload,f); f.flush(); os.fsync(f.fileno())
        digest = hashlib.sha256(tmp.read_bytes()).hexdigest()
        sidecar = path.with_suffix(path.suffix + '.sha256')
        with sidecar.open('x') as h:
            h.write(digest+'\n'); h.flush(); os.fsync(h.fileno())
        # renameat2(RENAME_NOREPLACE): atomic and cannot overwrite.
        libc=ctypes.CDLL(None, use_errno=True)
        if libc.renameat2(-100, os.fsencode(tmp), -100, os.fsencode(path), 1) != 0:
            error=ctypes.get_errno(); sidecar.unlink(missing_ok=True); raise OSError(error,os.strerror(error))
        directory = os.open(path.parent, os.O_RDONLY)
        try: os.fsync(directory)
        finally: os.close(directory)
    finally:
        if tmp is not None: tmp.unlink(missing_ok=True)

def validate(net, ds, indices):
    net.eval(); losses=[]; valid_count=total=0
    with torch.no_grad():
        for i in indices:
            im,pose,_,focal,_=ds[i]; sc=net(im[None].cuda())
            loss,n,t=rgb_init_loss(sc,pose,float(focal),im.shape[-2:])
            if not torch.isfinite(loss): raise ValueError('nonfinite validation loss')
            losses.append(loss.item()); valid_count+=n; total+=t
    net.train()
    return {'validation_images':len(indices),'validation_mean_full_loss':float(np.mean(losses)),
            'validation_valid':valid_count,'validation_total':total,'validation_valid_ratio':valid_count/total,
            'pose_quality':'NOT_MEASURED','quality_gate':'HOLD'}

def main():
    p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path,default=ROOT/'outputs/chess_phase5_1/split_manifest.json')
    p.add_argument('--output-dir',type=Path,required=True);p.add_argument('--stop-step',type=int,required=True)
    p.add_argument('--seed',type=int,default=17);p.add_argument('--lr',type=float,default=1e-4)
    p.add_argument('--save-every',type=int,default=38000);p.add_argument('--validate-every',type=int,default=38000)
    p.add_argument('--resume',type=Path);p.add_argument('--warmup-steps',type=int,default=5000);p.add_argument('--test-pause-after-save',type=int,default=0,help=argparse.SUPPRESS);a=p.parse_args()
    if not torch.cuda.is_available(): raise RuntimeError('CUDA required')
    if a.stop_step<=0 or a.save_every<=0 or a.validate_every<=0 or a.lr<=0: raise ValueError('invalid arguments')
    a.output_dir.mkdir(parents=True,exist_ok=True); logpath=a.output_dir/'events.jsonl'
    setup(a.seed);ds,vds,train,val,manifest_hash,files_hash=get_data(a.manifest)
    cfg={'seed':a.seed,'lr':a.lr,'full_network':True,'batch_size':1,'augment':'upstream mode0 defaults','num_workers':0,
         'save_every':a.save_every,'validate_every':a.validate_every,'warmup_steps':a.warmup_steps,'manifest_sha256':manifest_hash,'dataset_stat_sha256':files_hash,
         'torch_version':str(torch.__version__),'cuda_version':torch.version.cuda,'gpu':torch.cuda.get_device_name(),
         'runner_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
         'objective_sha256':hashlib.sha256((ROOT/'scripts/rgb_init_objective.py').read_bytes()).hexdigest(),
         'upstream_files_sha256':{name:hashlib.sha256((ROOT/'external/dsacstar'/name).read_bytes()).hexdigest() for name in ('network.py','dataset.py','train_init.py')},
         'upstream_commit':'308775fa2210c29a3f3e6beab418ed48c8fdc30a'}
    mean=torch.tensor(np.mean([np.loadtxt(ds.pose_files[i])[:3,3] for i in train],axis=0),dtype=torch.float32)
    net=Network(mean,False).cuda().train();optimizer=torch.optim.Adam(net.parameters(),lr=a.lr)
    generator=torch.Generator().manual_seed(a.seed); permutation=[];pos=0;step=0;epoch_zero=0;epoch_count=0
    if a.resume:
        sidecar=a.resume.with_suffix(a.resume.suffix+'.sha256')
        if hashlib.sha256(a.resume.read_bytes()).hexdigest()!=sidecar.read_text().strip(): raise ValueError('checkpoint integrity mismatch')
        checkpoint=torch.load(a.resume,map_location='cpu',weights_only=False)
        if checkpoint['config']!=cfg: raise ValueError('checkpoint configuration or data identity mismatch')
        net.load_state_dict(checkpoint['model'],strict=True);optimizer.load_state_dict(checkpoint['optimizer'])
        step=checkpoint['step'];permutation=checkpoint['permutation'];pos=checkpoint['position'];epoch_zero=checkpoint['epoch_zero'];epoch_count=checkpoint['epoch_count'];generator.set_state(checkpoint['sampler_rng']);restore_rng(checkpoint['rng'])
        # Keep the crashed log untouched. A fresh recovery directory receives
        # only its committed prefix, discarding records after the checkpoint.
        if logpath.exists(): raise FileExistsError('resume requires a fresh output directory')
        source_log=a.resume.parent/'events.jsonl'
        events=[]
        for line in source_log.read_text().splitlines():
            try: event=json.loads(line)
            except json.JSONDecodeError: break  # incomplete final crash record
            if event['step']<=step and event.get('type') not in ('test_pause','failure'):events.append(event)
        training=[event['step'] for event in events if event.get('type')=='train']
        if training!=list(range(1,step+1)):raise ValueError('source log does not contain one committed event per step')
        with logpath.open('x') as f:
            for event in events:f.write(json.dumps(event,allow_nan=False)+'\n')
            f.write(json.dumps({'type':'recovery','step':step,'source_checkpoint':str(a.resume),'discard_after_step':step})+'\n')
            f.flush();os.fsync(f.fileno())

    elif logpath.exists(): raise FileExistsError('output directory already has a training log')
    if a.stop_step<=step: raise ValueError('stop step must exceed checkpoint step')
    torch.cuda.reset_peak_memory_stats(); start=time.perf_counter(); startstep=step
    def emit(event):
        event['step']=step
        with logpath.open('a') as f: f.write(json.dumps(event,allow_nan=False)+'\n')
    try:
        while step<a.stop_step:
            if pos==len(permutation): permutation=torch.randperm(len(train),generator=generator).tolist();pos=0
            i=train[permutation[pos]]; pos+=1
            image,pose,_,focal,path=ds[i];optimizer.zero_grad(set_to_none=True)
            loss,n,total=rgb_init_loss(net(image[None].cuda()),pose,float(focal),image.shape[-2:])
            if not torch.isfinite(loss): raise FloatingPointError('nonfinite loss')
            loss.backward()
            if not all(p.grad is None or torch.isfinite(p.grad).all() for p in net.parameters()): raise FloatingPointError('nonfinite gradient')
            optimizer.step();step+=1;epoch_count+=1;epoch_zero+=int(n==0)
            if not all(torch.isfinite(p).all() for p in net.parameters()): raise FloatingPointError('nonfinite parameter')
            torch.cuda.synchronize(); elapsed=time.perf_counter()-start
            emit({'type':'train','image':Path(path).name,'loss':loss.item(),'valid':n,'total':total,'valid_ratio':n/total,
                  'elapsed_s':elapsed,'updates_per_second':(step-startstep)/elapsed,'peak_allocated':torch.cuda.max_memory_allocated(),
                  'peak_reserved':torch.cuda.max_memory_reserved(),'nonfinite':False})
            if pos==len(permutation):
                emit({'type':'epoch','updates':epoch_count,'zero_valid_updates':epoch_zero,'zero_valid_rate':epoch_zero/epoch_count,'warmup_steps':a.warmup_steps})
                if step-epoch_count >= a.warmup_steps and epoch_zero==epoch_count: raise RuntimeError('all predictions invalid across a complete post-warmup epoch')
                epoch_zero=0;epoch_count=0
            if step%a.validate_every==0 or step==a.stop_step:
                emit({'type':'validation',**validate(net,vds,val)})
            if step%a.save_every==0 or step==a.stop_step:
                save_unique(a.output_dir/f'checkpoint_{step:08d}.pt',{'format':1,'config':cfg,'model':net.state_dict(),
                    'optimizer':optimizer.state_dict(),'step':step,'permutation':permutation,'position':pos,'epoch_zero':epoch_zero,'epoch_count':epoch_count,'sampler_rng':generator.get_state(),'rng':rng_state()})
                if step==a.test_pause_after_save:
                    emit({'type':'test_pause','checkpoint_complete':True});
                    while True: time.sleep(1)
    except Exception as e:
        emit({'type':'failure','error':repr(e),'nonfinite':isinstance(e,FloatingPointError) or 'nonfinite' in str(e).lower()})
        raise
if __name__=='__main__':main()
