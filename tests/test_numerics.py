import unittest

import numpy as np
import torch

from burgers.experiment import load_model
from burgers.solver import initial_fields, step


class PeriodicFlowTests(unittest.TestCase):
    def test_constant_state_and_spatial_mean(self):
        fields = initial_fields(3, 4)
        constant = np.full_like(fields, .7)
        np.testing.assert_array_equal(step(constant, 25), constant)
        np.testing.assert_allclose(step(fields, 25).mean(1), fields.mean(1), atol=1e-12)

    def test_periodic_solver_is_shift_equivariant(self):
        fields = initial_fields(3, 4)
        shifted = step(np.roll(fields, 7, axis=1), 25)
        np.testing.assert_allclose(shifted, np.roll(step(fields, 25), 7, axis=1), atol=1e-12)

    @torch.inference_mode()
    def test_checkpoint_size_periodicity_and_rollout_mean(self):
        model, _ = load_model()
        self.assertEqual(sum(p.numel() for p in model.parameters()), 6109)
        u = torch.from_numpy(initial_fields(7, 4).reshape(4, 64, 2).mean(2)).float()
        torch.testing.assert_close(model(u.roll(5, 1)), model(u).roll(5, 1), atol=2e-6, rtol=1e-5)
        initial_mean = u.mean(1)
        for _ in range(8):
            u = model(u)
        torch.testing.assert_close(u.mean(1), initial_mean, atol=1e-6, rtol=0)
