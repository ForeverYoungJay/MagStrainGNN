import unittest

import torch

from fcda_gat.losses import curve_loss


class CurveLossTests(unittest.TestCase):
    def test_monotonic_penalty_only_counts_decreases(self):
        pred = torch.tensor([0.0, 2.0, 1.0, 3.0])
        target = pred.clone()
        _, parts = curve_loss(pred, target, torch.tensor([0, 4]), 1.0)
        self.assertAlmostEqual(float(parts["monotonic"]), 1.0 / 3.0, places=6)


if __name__ == "__main__":
    unittest.main()

