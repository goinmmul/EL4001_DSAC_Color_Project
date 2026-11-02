import unittest
import torch
from src.color_projection import FixedProjection, LearnedLinearProjection, LUMA, CHANNEL_WEIGHTS


class ProjectionTest(unittest.TestCase):
    def test_fixed_shape_range(self):
        x = torch.rand(2, 3, 9, 11)
        y = FixedProjection(dsac_normalize=False)(x)
        self.assertEqual(tuple(y.shape), (2, 1, 9, 11))
        self.assertGreaterEqual(y.min().item(), 0.)
        self.assertLessEqual(y.max().item(), 1.)

    def test_learned_initialization(self):
        m = LearnedLinearProjection(dsac_normalize=False)
        self.assertTrue(torch.allclose(m.weights, torch.tensor(LUMA), atol=1e-7))
        self.assertTrue(torch.allclose(m.weights.sum(), torch.tensor(1.), atol=1e-7))

    def test_fixed_vs_learned_identical_initial(self):
        x = torch.rand(2, 3, 5, 7)
        self.assertTrue(torch.allclose(FixedProjection()(x), LearnedLinearProjection()(x), atol=1e-6))

    def test_gradients_nonzero_finite(self):
        x = torch.rand(4, 3, 8, 8)
        m = LearnedLinearProjection(dsac_normalize=False)
        loss = (m(x) ** 2).mean()
        loss.backward()
        self.assertIsNotNone(m.logits.grad)
        self.assertTrue(torch.isfinite(m.logits.grad).all().item())
        self.assertGreater(m.logits.grad.abs().sum().item(), 1e-9)
        # Local synthetic gradient test; NOT a DSAC* pose gradient validation.

    def test_single_channel(self):
        x = torch.rand(1, 3, 6, 6)
        for name, idx in (("red", 0), ("green", 1), ("blue", 2)):
            y = FixedProjection(CHANNEL_WEIGHTS[name], dsac_normalize=False)(x)
            self.assertTrue(torch.allclose(y[:, 0], x[:, idx]))

    def test_bad_shape(self):
        with self.assertRaises(ValueError):
            FixedProjection()(torch.rand(1, 1, 8, 8))


if __name__ == "__main__":
    unittest.main()
