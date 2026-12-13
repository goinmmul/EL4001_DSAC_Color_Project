#!/usr/bin/env python3
"""Read-only DSAC* validation; each native call isolated with a timeout."""
import os
os.environ.setdefault('OMP_NUM_THREADS','1')
import argparse,json,math,multiprocessing as mp,sys,hashlib
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'external/dsacstar'))
sys.path.insert(0,str(ROOT/'external/dsacstar-build-abi1'))
from chess_rgb_init import get_data, MANIFEST_SHA
from network import Network

def _worker(q,coords,focal,width,height):
    try:
        import dsacstar
        out=torch.full((4,4),float('nan'),dtype=torch.float32)
        dsacstar.forward_rgb(coords.contiguous(),out,64,10.,float(focal),width/2.,height/2.,100.,100.,8)
        q.put(('ok',out.numpy().tolist()))
    except BaseException as e:q.put(('exception',repr(e)))

def estimate(coords,focal,width,height,timeout=10):
    if not torch.isfinite(coords).all() or not math.isfinite(float(focal)) or focal<=0:return None,'invalid_input'
    ctx=mp.get_context('spawn');q=ctx.Queue();p=ctx.Process(target=_worker,args=(q,coords.cpu(),focal,width,height));p.start();p.join(timeout)
    if p.is_alive():p.terminate();p.join();q.close();return None,'timeout'
    if p.exitcode!=0:q.close();return None,'native_failure'
    try:status,data=q.get(timeout=1)
    except Exception:q.close();return None,'no_result'
    q.close()
    if status!='ok':return None,'native_exception'
    pose=np.array(data,dtype=np.float64)
    if not pose_valid(pose):return None,'invalid_pose'
    # The native API exposes no RANSAC success flag. Check at least four
    # finite scene-coordinate reprojections agree with the returned pose.
    if inliers(coords.numpy(),pose,focal,width,height)<4:return None,'insufficient_inliers'
    return pose,None

def rotation_so3(p):
    """Project only near-SO(3) poses; report Frobenius defects and correction."""
    p=np.asarray(p,dtype=np.float64)
    if p.shape!=(4,4) or not np.isfinite(p).all() or not np.allclose(p[3],[0,0,0,1],atol=1e-4,rtol=0):
        raise ValueError('invalid homogeneous pose')
    r=p[:3,:3]; determinant=float(np.linalg.det(r)); defect=float(np.linalg.norm(r.T@r-np.eye(3),ord='fro'))
    if determinant<=0 or abs(determinant-1)>0.005 or defect>0.005:
        raise ValueError('rotation is not close to SO(3)')
    u,_,vt=np.linalg.svd(r); sign=np.linalg.det(u@vt); correction=np.diag([1.,1.,sign]); projected=u@correction@vt
    return projected, {'determinant':determinant,'orthogonality_frobenius':defect,'correction_frobenius':float(np.linalg.norm(projected-r,ord='fro'))}

def pose_valid(p):
    try: rotation_so3(p);return True
    except (ValueError,np.linalg.LinAlgError):return False

def inliers(sc,pose,focal,width,height):
    h,w=sc.shape[-2:];y,x=np.mgrid[:h,:w];xy=np.stack((x*8+4,y*8+4)).reshape(2,-1)
    c=np.linalg.inv(pose)[:3]@np.vstack((sc.reshape(3,-1),np.ones(h*w)));z=c[2];mask=z>0
    z=np.where(mask,z,1);pred=np.stack((focal*c[0]/z+width/2,focal*c[1]/z+height/2))
    return int(np.count_nonzero(mask & (np.linalg.norm(pred-xy,axis=0)<10)))

def error_metrics(pred,gt):
    if not pose_valid(gt):return None,'invalid_ground_truth'
    if pred is None or not pose_valid(pred):return None,'invalid_estimate'
    # Both inputs are camera-to-world transforms. Relative orientation is Rp Rg^T.
    rp,_=rotation_so3(pred);rg,_=rotation_so3(gt);delta=rp@rg.T
    cos=float(np.clip((np.trace(delta)-1)/2,-1,1))
    sin=float(np.linalg.norm([delta[2,1]-delta[1,2],delta[0,2]-delta[2,0],delta[1,0]-delta[0,1]])/2)
    angle=float(np.degrees(np.arctan2(sin,cos)))
    return (float(np.linalg.norm(pred[:3,3]-gt[:3,3])*100),angle),None

def aggregate(rows):
    good=[r for r in rows if r['error'] is None];ts=sorted([r['translation_cm'] for r in good]+[float('inf')]*(len(rows)-len(good)));rs=sorted([r['rotation_deg'] for r in good]+[float('inf')]*(len(rows)-len(good)))
    def med(a):
        x=float(np.median(a)) if a else float('nan');return x if math.isfinite(x) else None
    return {'total':len(rows),'valid':len(good),'failed':len(rows)-len(good),'valid_rate':len(good)/len(rows) if rows else None,
            'median_translation_cm_failure_as_infinity':med(ts),'median_rotation_deg_failure_as_infinity':med(rs),
            'median_translation_cm_valid_only':med([r['translation_cm'] for r in good]),'median_rotation_deg_valid_only':med([r['rotation_deg'] for r in good]),
            'accuracy_5cm_5deg':sum(r['translation_cm']<=5 and r['rotation_deg']<=5 for r in good)/len(rows) if rows else None}

def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--manifest',type=Path,default=ROOT/'outputs/chess_phase5_1/split_manifest.json');p.add_argument('--output',type=Path,required=True);p.add_argument('--timeout',type=float,default=10);a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    _,ds,_,indices,digest,stat=get_data(a.manifest)
    sidecar=a.checkpoint.with_suffix(a.checkpoint.suffix+'.sha256')
    if hashlib.sha256(a.checkpoint.read_bytes()).hexdigest()!=sidecar.read_text().strip():raise ValueError('checkpoint integrity mismatch')
    ck=torch.load(a.checkpoint,map_location='cpu',weights_only=False)
    if ck['config']['manifest_sha256']!=digest or ck['config']['dataset_stat_sha256']!=stat:raise ValueError('checkpoint data mismatch')
    net=Network(torch.zeros(3),False).cuda();net.load_state_dict(ck['model'],strict=True);net.eval();rows=[]
    with torch.no_grad():
        for i in indices:
            im,gt,_,f,path=ds[i];sc=net(im[None].cuda()).cpu(); pose,err=estimate(sc,float(f),im.shape[-1],im.shape[-2],a.timeout)
            errs,e=error_metrics(pose,gt.numpy()) if err is None else (None,err)
            rows.append({'file':Path(path).name,'sequence':Path(path).name[4:6],'error':e,'translation_cm':errs[0] if errs else None,'rotation_deg':errs[1] if errs else None,'gt_rotation_diagnostics':rotation_so3(gt.numpy())[1] if pose_valid(gt.numpy()) else None,'prediction_rotation_diagnostics':rotation_so3(pose)[1] if pose is not None and pose_valid(pose) else None})
    result={'manifest_sha256':digest,'checkpoint_step':ck['step'],'overall':aggregate(rows),'per_sequence':{seq:aggregate([r for r in rows if r['sequence']==seq]) for seq in ('01','02','04','06')},'rows':rows,'note':'failures count in accuracy denominator and as infinity for failure-adjusted medians; forward_rgb has no success flag'}
    with a.output.open('x') as f:json.dump(result,f,indent=2,allow_nan=False)
if __name__=='__main__':main()
