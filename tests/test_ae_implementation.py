import sys, unittest
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from ae_runner import Config, projection_for, OBJECTIVES
from ae_eval import photometric
from src.color_projection import LearnedLinearProjection

class AEImplementation(unittest.TestCase):
    def config(self,exp):return Config(exp,'mock.pt','locked.json','new_run',2)
    def test_configs_and_hold(self):
        for exp in OBJECTIVES:
            if exp=='E':
                with self.assertRaisesRegex(ValueError,'HOLD'):self.config(exp).check()
            else:self.config(exp).check()
        with self.assertRaises(ValueError):Config('D','mock.pt','locked.json','new_run',2,objective='reprojection').check()
    def test_cd_initialization(self):
        x=torch.rand(1,3,3,4)
        c,d=projection_for('C'),projection_for('D')
        self.assertTrue(torch.equal(c(x),d(x)))
        self.assertEqual(c.state_dict().keys(),d.state_dict().keys())
    def test_fixed_channels(self):
        x=torch.rand(1,3,3,4)
        for exp,n in [('B-R',0),('B-G',1),('B-B',2)]:
            p=projection_for(exp)
            self.assertEqual(len(list(p.parameters())),0)
            self.assertTrue(torch.allclose(p(x),(x[:,n:n+1]-.4)/.25))
    def test_reprojection_gradient(self):
        from rgb_init_objective import rgb_init_loss
        p=LearnedLinearProjection();x=torch.rand(1,3,32,32)
        y=p(x).mean();sc=torch.ones(1,3,4,4)*2+y*.01
        loss,_,_=rgb_init_loss(sc,torch.eye(4),100,(32,32));loss.backward()
        self.assertTrue(torch.isfinite(p.logits.grad).all())
        self.assertGreater(p.logits.grad.norm().item(),0)
    def test_photometric_edges(self):
        x=torch.tensor([0.,1e-9,1.]).reshape(1,3,1)
        y=photometric(x,'gamma',2.)
        self.assertTrue(torch.isfinite(y).all())
        self.assertTrue(torch.equal(photometric(x,'clean'),x))
if __name__=='__main__':unittest.main()

class CheckpointContract(unittest.TestCase):
    def test_mock_initialization_integrity_and_state(self):
        import hashlib, tempfile
        from ae_runner import load_initialization
        from torch import nn
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'mock.pt';model=nn.Linear(2,3)
            torch.save({'config':{'manifest_sha256':'m','dataset_stat_sha256':'s','full_network':True},'model':model.state_dict(),'step':4},path)
            Path(str(path)+'.sha256').write_text(hashlib.sha256(path.read_bytes()).hexdigest())
            target=nn.Linear(2,3)
            load_initialization(path,target,'m','s')
            self.assertTrue(torch.equal(target.weight,model.weight))
            with self.assertRaisesRegex(ValueError,'dataset mismatch'):load_initialization(path,target,'wrong','s')
            with self.assertRaises(RuntimeError):load_initialization(path,nn.Linear(2,4),'m','s')
            Path(str(path)+'.sha256').write_text('bad')
            with self.assertRaisesRegex(ValueError,'checksum'):load_initialization(path,target,'m','s')
