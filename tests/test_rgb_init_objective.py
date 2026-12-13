import sys, unittest
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from rgb_init_objective import rgb_init_loss

class RGBInitObjectiveTests(unittest.TestCase):
    def test_zero_error_finite_gradient(self):
        p=torch.tensor([[[[0.]],[[0.]],[[2.]]]],requires_grad=True)
        loss,n,total=rgb_init_loss(p,torch.eye(4),50.,(8,8));loss.backward()
        self.assertEqual((n,total,loss.item()),(1,1,0.))
        self.assertTrue(torch.isfinite(p.grad).all())
    def test_invalid_depth_uses_official_fallback(self):
        p=torch.tensor([[[[0.]],[[0.]],[[0.]]]],requires_grad=True)
        loss,n,total=rgb_init_loss(p,torch.eye(4),50.,(8,8));loss.backward()
        self.assertEqual((n,total,loss.item()),(0,1,1.))
        self.assertEqual(p.grad[0,2,0,0].item(),-1.)
    def test_reject_nonfinite(self):
        with self.assertRaisesRegex(ValueError,'nonfinite'):
            rgb_init_loss(torch.full((1,3,1,1),float('nan')),torch.eye(4),50.,(8,8))
if __name__=='__main__':unittest.main()
