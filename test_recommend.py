import unittest
import torch
from recommend import combine, rank, f1, train_graph, calibrate


class Tests(unittest.TestCase):
    def test_gate(self):
        b = torch.zeros(2, 6)
        g = torch.ones_like(b)
        out = combine(b, g, torch.tensor([1, 2]))
        self.assertTrue(torch.equal(out[0], b[0]))
        self.assertTrue(torch.equal(out[1], g[1] * 0.25))

    def test_ties(self):
        b = torch.ones(1, 6)
        self.assertEqual(rank(b).tolist(), [[0, 1, 2, 3, 4]])
        self.assertAlmostEqual(
            float(f1(b, torch.tensor([[1, 0, 0, 0, 0, 1]]))[0]), 2 / 7
        )
        self.assertAlmostEqual(calibrate(b, b).sum().item(), 1, places=5)

    def test_graph(self):
        torch.manual_seed(3)
        x = torch.tensor([[1.0, 0], [0, 1], [1, 1]])
        y = torch.eye(6)[:3]
        scores = train_graph(
            x, y, torch.randn(2, 8), torch.randn(6, 8), x, epochs=(1,), seeds=(1,)
        )
        self.assertEqual(scores.shape, y.shape)
        self.assertTrue(torch.allclose(scores.sum(1), torch.ones(3)))


if __name__ == "__main__":
    unittest.main()
