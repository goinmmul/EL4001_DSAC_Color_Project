import unittest
import torch
from src.reprojection import reprojection_loss


class ReprojectionTests(unittest.TestCase):
    def test_pixel_projection_and_gradient(self):
        # 2x2 grid, 8px stride, focal 4, principal point (8,8), z=2.
        p = torch.tensor([[[[-2., 2.], [-2., 2.]], [[-2., -2.], [2., 2.]], [[2., 2.], [2., 2.]]]], requires_grad=True)
        with torch.no_grad(): p[0, 0, 0, 0] += .1
        loss, n, total = reprojection_loss(p, torch.eye(4), 4., (16, 16))
        self.assertEqual((n, total), (4, 4))
        self.assertAlmostEqual(loss.item(), .05, places=5)
        loss.backward()
        self.assertTrue(torch.isfinite(p.grad).all())
        self.assertGreater(p.grad.abs().sum().item(), 0)

    def test_invalid_points_rejected(self):
        with self.assertRaisesRegex(RuntimeError, 'no valid'):
            reprojection_loss(torch.zeros(1, 3, 1, 1), torch.eye(4), 4., (8, 8))
