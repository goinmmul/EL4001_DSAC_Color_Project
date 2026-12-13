#!/usr/bin/env python3
"""STEP 29: reuse verified STEP 27 poses; evaluate STEP 28 and available mechanisms."""
import hashlib, json, math, statistics, sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'), str(ROOT), str(ROOT/'external/dsacstar'), str(ROOT/'external/dsacstar-build-abi1')]
from ae_runner import load_initialization
from chess_rgb_init import get_data, setup
from chess_pose_eval import estimate, error_metrics, aggregate, inliers
from rgb_init_objective import rgb_init_loss
from network import Network
from src.color_projection import LearnedLinearProjection, LUMA
from src.rgb_dataset import RGBDataset

OUT = ROOT/'outputs/step29_final_lr_analysis'
OLD = ROOT/'outputs/cd_pilot_15k_lr1e3_100'
NEW = ROOT/'outputs/cd_pilot_15k_lr1e2_100'
INITIAL = ROOT/'outputs/chess_initialization_20000/step15000/checkpoint_00015000.pt'
MANIFEST = ROOT/'outputs/chess_phase5_1/split_manifest.json'
SOURCE = OLD/'pose_comparison_50x4.json'

def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()

def verified(path):
    digest=sha(path); side=Path(str(path)+'.sha256')
    if not side.is_file() or side.read_text().strip()!=digest: raise ValueError(f'SHA256 mismatch: {path}')
    return digest

def check_prior(source, indices, ds, init_sha, manifest_sha, old_sha):
    assert source['initial_sha256']==init_sha and source['manifest_sha256']==manifest_sha
    assert source['checkpoints_sha256']==old_sha and source['frames_per_sequence']==50
    names=[Path(ds.rgb_files[i]).name for i in indices]
    assert len(names)==200 and len(set(names))==200
    for method in ('Initial','C','D'):
        result=source['results'][method]
        assert [r['file'] for r in result['rows']]==names
        assert result['overall']['total']==200
        assert sum(r['error'] is None for r in result['rows'])==result['overall']['valid']
    return names

def load_method(method, base, initial_network, init_sha, manifest_sha, stat_sha):
    net=Network(torch.zeros(3),False).cuda().eval()
    net.load_state_dict(initial_network,strict=True)
    proj=LearnedLinearProjection().cuda().eval()
    if method!='Initial':
        ckpath=(OLD if base=='STEP26' else NEW)/method/'checkpoint_00000100.pt'
        verified(ckpath)
        ck=torch.load(ckpath,map_location='cpu',weights_only=False)
        cfg=ck['provenance']['config']
        assert ck['step']==100 and cfg['experiment']==method and cfg['seed']==17
        assert cfg['lr']==(0.001 if base=='STEP26' else 0.01)
        assert cfg['train_network'] is False and cfg['updates']==100
        assert ck['provenance']['initialization_sha256']==init_sha
        assert ck['provenance']['manifest_sha256']==manifest_sha
        assert ck['provenance']['dataset_stat_sha256']==stat_sha
        assert all(torch.equal(ck['network'][k],v) for k,v in initial_network.items())
        proj.load_state_dict(ck['projection'],strict=True)
    return net,proj

def summarize(rows):
    good=[r for r in rows if r['error'] is None]
    result=aggregate(rows)
    result['mean_translation_cm_valid_only']=statistics.mean(r['translation_cm'] for r in good) if good else None
    result['mean_rotation_deg_valid_only']=statistics.mean(r['rotation_deg'] for r in good) if good else None
    result['accuracy_25cm_10deg']=sum(r['translation_cm']<=25 and r['rotation_deg']<=10 for r in good)/len(rows)
    result['failure_rate']=result['failed']/len(rows)
    return result

def pose_new(method, net, proj, ds, indices):
    # Exactly the ae_eval.evaluate loop: seed reset per method, one clean repeat,
    # same estimate/error_metrics/aggregate implementation and frame order.
    torch.manual_seed(17); np.random.seed(17)
    rows=[]; mechanism=[]
    for i in indices:
        image,gt,_,focal,path=ds[i]
        with torch.no_grad():
            sc=net(proj(image[None].cuda())).cpu()
        pose,reason=estimate(sc,float(focal),image.shape[-1],image.shape[-2])
        errors,error=error_metrics(pose,gt.numpy()) if reason is None else (None,reason)
        name=Path(path).name
        rows.append({'file':name,'sequence':name[4:6],'error':error,
                     'translation_cm':errors[0] if errors else None,
                     'rotation_deg':errors[1] if errors else None})
        count=inliers(sc.numpy(),pose,float(focal),image.shape[-1],image.shape[-2]) if error is None else None
        mechanism.append({'file':name,'estimated_pose_inlier_count':count,
                          'estimated_pose_inlier_ratio':count/sc.shape[-2]/sc.shape[-1] if count is not None else None})
    return {'overall':summarize(rows),'per_sequence':{s:summarize([r for r in rows if r['sequence']==s]) for s in ('01','02','04','06')},
            'rows':rows,'seed':17,'clean':True,'repeats':1}, mechanism

def mechanism_forward(method, base, net, proj, ds, indices, reference=None):
    weights=proj.weights.detach().cpu().tolist()
    records=[]
    with torch.no_grad():
        for i in indices:
            image,gt,_,focal,path=ds[i]
            rgb=image[None].cuda()
            projected=proj(rgb)
            sc=net(projected)
            objective,valid,total=rgb_init_loss(sc,gt,float(focal),image.shape[-2:])
            original=((rgb*torch.tensor(LUMA,device=rgb.device).view(1,3,1,1)).sum(1,keepdim=True)-.4)/.25
            input_delta=(projected-original).abs()
            row={'file':Path(path).name,'sequence':Path(path).name[4:6],
                 'projection_input_mean_abs_change':float(input_delta.mean()),
                 'projection_input_max_abs_change':float(input_delta.max()),
                 'gt_pose_reprojection_objective':float(objective),
                 'gt_pose_valid_count':valid,'gt_pose_valid_ratio':valid/total}
            if reference is not None:
                ref=reference[i]
                d=(sc-ref).norm(dim=1)
                row['scene_coordinate_l2_mean_m']=float(d.mean())
                row['scene_coordinate_l2_median_m']=float(d.median())
                row['scene_coordinate_l2_max_m']=float(d.max())
            records.append(row)
    return weights, records

def main():
    for dest in ('pose_comparison.json','mechanism_analysis.json','STEP29_REPORT.md'):
        if (OUT/dest).exists():raise FileExistsError(OUT/dest)
    setup(17)
    _,_,_,indices,manifest_sha,stat_sha=get_data(MANIFEST)
    ds=RGBDataset(ROOT/'external/dsacstar/datasets/7scenes_chess/train')
    initial_sha=verified(INITIAL)
    old_sha={m:verified(OLD/m/'checkpoint_00000100.pt') for m in ('C','D')}
    new_sha={m:verified(NEW/m/'checkpoint_00000100.pt') for m in ('C','D')}
    source=json.loads(SOURCE.read_text())
    names=check_prior(source,indices,ds,initial_sha,manifest_sha,old_sha)
    initial=torch.load(INITIAL,map_location='cpu',weights_only=False)['model']
    poses={'Initial_STEP27':source['results']['Initial'],
           'C_1e-3_STEP27':source['results']['C'], 'D_1e-3_STEP27':source['results']['D']}
    new_mechanism={}
    for method in ('C','D'):
        net,proj=load_method(method,'STEP28',initial,initial_sha,manifest_sha,stat_sha)
        pose,extra=pose_new(method,net,proj,ds,indices)
        assert [r['file'] for r in pose['rows']]==names
        poses[f'{method}_1e-2_STEP28']=pose
        new_mechanism[method]={r['file']:r for r in extra}
    # Reference scene predictions use the same initial CNN and luma projection.
    net,proj=load_method('Initial','STEP26',initial,initial_sha,manifest_sha,stat_sha)
    reference={}
    with torch.no_grad():
        for i in indices:
            image,_,_,_,_=ds[i]
            reference[i]=net(proj(image[None].cuda())).detach()
    mech={}
    for label,method,base in (('Initial_STEP27','Initial','STEP26'),('C_1e-3_STEP27','C','STEP26'),
                              ('D_1e-3_STEP27','D','STEP26'),('C_1e-2_STEP28','C','STEP28'),
                              ('D_1e-2_STEP28','D','STEP28')):
        net,proj=load_method(method,base,initial,initial_sha,manifest_sha,stat_sha)
        weights,rows=mechanism_forward(method,base,net,proj,ds,indices,None if method=='Initial' else reference)
        if base=='STEP28':
            for row in rows:row.update(new_mechanism[method][row['file']])
        mech[label]={'projection_weights':weights,
                     'projection_weight_l1_change':sum(abs(x-y) for x,y in zip(weights,LUMA)),
                     'rows':rows}
    pose_result={'source_step27':str(SOURCE.relative_to(ROOT)),'source_step27_sha256':sha(SOURCE),
                 'initial_sha256':initial_sha,'manifest_sha256':manifest_sha,
                 'checkpoints_sha256':{'STEP26':old_sha,'STEP28':new_sha},
                 'frames_per_sequence':50,'sequence_ids':['01','02','04','06'],
                 'inference':'clean, one repeat, seed 17 reset per method, DSAC* forward_rgb(64 hypotheses, 10 px inlier threshold, 100 px max reprojection error, 8 refinement steps)',
                 'results':poses}
    mechanism_result={'definitions':{
        'scene_coordinate_l2_m':'mean/median/max Euclidean distance per predicted output-grid point versus Initial; metres; same frame and frozen CNN',
        'projection_input_change':'absolute difference after RGB mixing and (gray-0.4)/0.25 normalization versus Initial',
        'gt_pose_reprojection_objective':'rgb_init_loss using GT camera-to-world pose: robust valid-pixel reprojection plus invalid-point fallback, divided by all output-grid points; pixel-equivalent objective, not raw mean pixel error',
        'gt_pose_valid_ratio':'rgb_init_loss valid count / total output-grid points; depth 0.1–1000 m and reprojection <=1000 px',
        'estimated_pose_inlier':'chess_pose_eval.inliers: positive-depth predictions with <10 px reprojection error under the returned estimated pose; ratio denominator all output-grid points; available only for new STEP28 inference',
        'gt_scene_coordinate_error':'NOT AVAILABLE: validation dataset has no depth/init/eye GT coordinate directory',
        'estimated_pose_reprojection_error':'NOT AVAILABLE: STEP27 result does not retain estimated poses or coordinates; no old pose inference repeated'},
        'results':mech}
    with (OUT/'pose_comparison.json').open('x') as f:json.dump(pose_result,f,indent=2,allow_nan=False)
    with (OUT/'mechanism_analysis.json').open('x') as f:json.dump(mechanism_result,f,indent=2,allow_nan=False)
    print('Pose and mechanism JSON saved')

if __name__=='__main__':main()
