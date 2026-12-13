"""Read-only A-E evaluation on an explicitly selected, non-test manifest split."""
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from chess_pose_eval import estimate, error_metrics, aggregate


def photometric(rgb, kind='clean', severity=0.):
    """Intensity-only perturbation; caller keeps GT pose and focal unchanged."""
    if kind == 'clean': return rgb
    if kind == 'brightness': return (rgb + severity).clamp(0,1)
    if kind == 'contrast': return ((rgb-.5)*(1+severity)+.5).clamp(0,1)
    if kind == 'gamma':
        if severity <= 0: raise ValueError('gamma exponent must be positive')
        return rgb.clamp(0,1).pow(severity)
    if kind == 'channel_gain':
        if len(severity)!=3:raise ValueError('three channel gains required')
        return (rgb*torch.as_tensor(severity,device=rgb.device,dtype=rgb.dtype).view(3,1,1)).clamp(0,1)
    raise ValueError('unknown perturbation')


def evaluate(net, projection, dataset, indices, seed=17, perturbation='clean', severity=0., repeats=1):
    if repeats<1:raise ValueError('repeats must be positive')
    if perturbation!='clean' and projection is None:raise ValueError('A requires PIL grayscale; perturb RGB before upstream conversion in a dedicated adapter')
    reports=[]
    for repeat in range(repeats):
        rows=[];torch.manual_seed(seed+repeat);np.random.seed(seed+repeat)
        for idx in indices:
            image,gt,_,focal,path=dataset[idx]
            if projection is not None:image=photometric(image,perturbation,severity)
            with torch.no_grad():
                device=next(net.parameters()).device
                image=image[None].to(device)
                sc=net(image if projection is None else projection(image)).cpu()
            pose,reason=estimate(sc,float(focal),image.shape[-1],image.shape[-2:][0])
            errors,error=error_metrics(pose,gt.numpy()) if reason is None else (None,reason)
            rows.append({'file':Path(path).name,'sequence':Path(path).name[4:6],'error':error,'translation_cm':errors[0] if errors else None,'rotation_deg':errors[1] if errors else None})
        per={key:aggregate([r for r in rows if r['sequence']==key]) for key in sorted({r['sequence'] for r in rows})}
        valid=[r for r in rows if r['error'] is None]
        summary={'translation_cm_quantiles_valid_only':np.quantile([r['translation_cm'] for r in valid],[.1,.25,.5,.75,.9]).tolist() if valid else None,'rotation_deg_quantiles_valid_only':np.quantile([r['rotation_deg'] for r in valid],[.1,.25,.5,.75,.9]).tolist() if valid else None}
        reports.append({'seed':seed+repeat,'overall':aggregate(rows),'per_sequence':per,'distribution':summary,'rows':rows})
    return {'perturbation':perturbation,'severity':severity,'repeats':reports}
