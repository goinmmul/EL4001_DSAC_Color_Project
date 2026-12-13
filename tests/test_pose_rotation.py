import sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from chess_pose_eval import error_metrics, rotation_so3
class RotationTest(unittest.TestCase):
 def test_identity_and_known(self):
  p=np.eye(4);self.assertLess(error_metrics(p,p)[0][1],1e-10)
  theta=np.pi/3;q=p.copy();q[:3,:3]=[[np.cos(theta),-np.sin(theta),0],[np.sin(theta),np.cos(theta),0],[0,0,1]]
  self.assertAlmostEqual(error_metrics(q,p)[0][1],60.,places=8)
 def test_near_rotation_and_invalid(self):
  p=np.eye(4);p[0,0]=.9999;r,d=rotation_so3(p);self.assertGreater(d['correction_frobenius'],0);self.assertLess(error_metrics(p,p)[0][1],1e-8)
  for matrix in [np.diag([-1.,1.,1.,1.]),np.diag([2.,1.,1.,1.]),np.full((4,4),np.nan),np.zeros((4,4))]:
   self.assertFalse(error_metrics(matrix,np.eye(4))[1] is None)
  self.assertEqual(error_metrics(None,np.eye(4))[1],'invalid_estimate')
if __name__=='__main__':unittest.main()
