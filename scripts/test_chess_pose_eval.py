import sys,torch,numpy as np,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent));from chess_pose_eval import estimate,error_metrics,aggregate,pose_valid

def main():
 torch.manual_seed(4);h,w=30,40;f=300.;cx=160.;cy=120.;y,x=torch.meshgrid(torch.arange(h)*8+4,torch.arange(w)*8+4,indexing='ij');z=2+torch.rand(h,w)*3
 sc=torch.stack(((x-cx)*z/f,(y-cy)*z/f,z))[None].float();pose,err=estimate(sc,f,320,240,20);assert err is None,(err,pose)
 errors,bad=error_metrics(pose,np.eye(4));assert bad is None and errors[0]<.1 and errors[1]<.1,errors
 invalid,reason=estimate(torch.full((1,3,1,1),float('nan')),f,8,8,1);assert invalid is None and reason=='invalid_input'
 assert not pose_valid(np.zeros((4,4)))
 timed_out,timeout_reason=estimate(sc,f,320,240,.01);assert timed_out is None and timeout_reason=='timeout'
 rows=[{'error':None,'translation_cm':1.,'rotation_deg':1.},{'error':'timeout','translation_cm':None,'rotation_deg':None}]; agg=aggregate(rows);assert agg['failed']==1 and agg['accuracy_5cm_5deg']==.5 and agg['median_translation_cm_failure_as_infinity'] is None
 print('RESULT '+json.dumps({'known_pose_translation_cm':errors[0],'known_pose_rotation_deg':errors[1],'controlled_invalid_input':reason,'failed_accuracy':agg['accuracy_5cm_5deg'],'failed_count':agg['failed'],'controlled_timeout':timeout_reason}))
if __name__=='__main__':main()
