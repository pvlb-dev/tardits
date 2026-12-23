"""SGraDeMom: momentum-only SGD, no weight decay, no second moment."""

import os
import sys
import unittest

import torch

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _REPO_ROOT)
sys.path.insert(0, os.path.join(_REPO_ROOT, "src"))

from tardits.modules import SGraDeMom  # noqa: E402


class TestSGraDeMom(unittest.TestCase):
    def test_matches_torch_sgd_momentum_without_weight_decay(self):
        torch.manual_seed(0)
        a = torch.nn.Parameter(torch.randn(4, 4))
        b = torch.nn.Parameter(a.detach().clone())
        new = SGraDeMom([a], lr=0.1, momentum=0.9)
        ref = torch.optim.SGD([b], lr=0.1, momentum=0.9, weight_decay=0.0)
        for _ in range(5):
            ga = torch.randn(4, 4)
            a.grad = ga
            b.grad = ga.clone()
            new.step()
            ref.step()
        self.assertTrue(torch.allclose(a.detach(), b.detach(), atol=1e-6))

    def test_complex_parameter_matches_torch_sgd(self):
        torch.manual_seed(0)
        a = torch.nn.Parameter(torch.randn(4, dtype=torch.complex64))
        b = torch.nn.Parameter(a.detach().clone())
        new = SGraDeMom([a], lr=0.1, momentum=0.9)
        ref = torch.optim.SGD([b], lr=0.1, momentum=0.9, weight_decay=0.0)
        for _ in range(3):
            ga = torch.randn(4, dtype=torch.complex64)
            a.grad = ga
            b.grad = ga.clone()
            new.step()
            ref.step()
        self.assertTrue(torch.allclose(a.detach(), b.detach(), atol=1e-6))

    def test_no_momentum_has_no_state_and_no_weight_decay(self):
        a = torch.nn.Parameter(torch.zeros(8))
        opt = SGraDeMom([a], lr=0.1, momentum=0.0)
        a.grad = torch.ones(8)
        opt.step()
        self.assertEqual(dict(opt.state), {})
        self.assertNotIn("weight_decay", opt.param_groups[0])

    def test_momentum_uses_one_buffer_not_second_moment(self):
        a = torch.nn.Parameter(torch.zeros(8))
        opt = SGraDeMom([a], lr=0.1, momentum=0.9)
        a.grad = torch.ones(8)
        opt.step()
        self.assertEqual(set(opt.state[a]), {"momentum_buffer"})


if __name__ == "__main__":
    unittest.main()
