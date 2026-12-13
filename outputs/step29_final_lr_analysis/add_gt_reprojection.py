#!/usr/bin/env python3
"""Add the existing valid-point GT-pose reprojection metric without pose inference."""
import json, os, tempfile
from pathlib import Path
import torch

from run_step29 import (OUT, ROOT, INITIAL, MANIFEST, setup, get_data, RGBDataset,
                        verified, load_method)
from src.reprojection import reprojection_loss

def main():
    target=OUT/'mechanism_analysis.json'
    data=json.loads(target.read_text())
    setup(17)
    _,_,_,indices,manifest_sha,stat_sha=get_data(MANIFEST)
    ds=RGBDataset(ROOT/'external/dsacstar/datasets/7scenes_chess/train')
    init_sha=verified(INITIAL)
    initial=torch.load(INITIAL,map_location='cpu',weights_only=False)['model']
    labels=(('Initial_STEP27','Initial','STEP26'),('C_1e-3_STEP27','C','STEP26'),
            ('D_1e-3_STEP27','D','STEP26'),('C_1e-2_STEP28','C','STEP28'),
            ('D_1e-2_STEP28','D','STEP28'))
    for label,method,base in labels:
        net,proj=load_method(method,base,initial,init_sha,manifest_sha,stat_sha)
        rows=data['results'][label]['rows']
        with torch.no_grad():
            for idx,row in zip(indices,rows):
                image,pose,_,focal,path=ds[idx]
                assert Path(path).name==row['file']
                sc=net(proj(image[None].cuda()))
                loss,valid,total=reprojection_loss(sc,pose,float(focal),image.shape[-2:])
                assert valid==row['gt_pose_valid_count'] and valid/total==row['gt_pose_valid_ratio']
                row['gt_pose_valid_robust_reprojection_loss']=float(loss)
    data['definitions']['gt_pose_valid_robust_reprojection_loss']=(
        'src.reprojection.reprojection_loss: robust pixel reprojection error on valid predictions '
        'under GT pose, summed then divided by all output-grid points; invalid predictions contribute zero, '
        'so this is not mean raw pixel error over valid points and not estimated-pose error')
    fd,tmp=tempfile.mkstemp(dir=target.parent,prefix='.mechanism-reproj-',suffix='.json')
    with os.fdopen(fd,'w') as f:json.dump(data,f,indent=2,allow_nan=False)
    os.replace(tmp,target)
    print('PASS: GT-pose valid-point robust reprojection loss added')

if __name__=='__main__':main()
