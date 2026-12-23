"""Context-length deep-eval: causal protocol, guard, mode restore."""

import os
import sys
import unittest
from types import SimpleNamespace

import torch

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _REPO_ROOT)
sys.path.insert(0, os.path.join(_REPO_ROOT, "src"))

import tardits.modules.logging as logging_mod  # noqa: E402
from tardits.modules.logging import MLFlowConfig, MLFlowLogger  # noqa: E402


class _FakeModel:
    """Minimal causal LM stand-in for the context eval."""

    def __init__(self, block_size=8, bidirectional=False, training=True):
        self.config = SimpleNamespace(block_size=block_size, bidirectional=bidirectional)
        self.training = training
        self.eval_calls = 0
        self.train_calls = []
        self.seen_lengths = []
        self.fail = False

    def eval(self):
        self.training = False
        self.eval_calls += 1

    def train(self, mode=True):
        self.training = bool(mode)
        self.train_calls.append(bool(mode))

    def __call__(self, inp):
        self.seen_lengths.append(int(inp.shape[1]))
        if self.fail:
            raise RuntimeError("boom")
        return torch.zeros(1, inp.shape[1], 512)


class _FakeMLflow:
    def __init__(self):
        self.metrics = {}

    def log_metric(self, key, value, step=None):
        self.metrics[key] = (float(value), step)


class TestContextEval(unittest.TestCase):
    def setUp(self):
        self._old_mlflow = logging_mod.mlflow
        self.fake = _FakeMLflow()
        logging_mod.mlflow = self.fake

    def tearDown(self):
        logging_mod.mlflow = self._old_mlflow

    def _config(self, **overrides):
        cfg = MLFlowConfig(
            context_eval_target=4,
            context_eval_lengths=(0, 2, 4),
            context_eval_windows=2,
            deep_log_interval=0,
        )
        for key, value in overrides.items():
            setattr(cfg, key, value)
        return cfg

    def _logger(self, **overrides):
        logger = MLFlowLogger.__new__(MLFlowLogger)
        logger.config = self._config(**overrides)
        return logger

    def _trainer(self, model, step=7):
        return SimpleNamespace(
            model=model,
            val_data=torch.arange(64, dtype=torch.long),
            device="cpu",
            step=step,
        )

    def test_defaults(self):
        cfg = MLFlowConfig()
        self.assertEqual(cfg.context_eval_target, 128)
        self.assertEqual(cfg.context_eval_interval, 0)
        self.assertEqual(cfg.context_eval_windows, 8)

    def test_same_targets_and_metrics(self):
        model = _FakeModel()
        self._logger()._log_context_eval(self._trainer(model))
        self.assertEqual(
            set(self.fake.metrics),
            {
                "context_eval/k_0/ce",
                "context_eval/k_2/ce",
                "context_eval/k_4/ce",
                "context_eval/gain_0_to_max",
            },
        )
        self.assertTrue(all(step == 7 for _, step in self.fake.metrics.values()))
        # k=0 -> target[:-1] = 3 tokens; k=4 -> 4 context + 3 = 7 tokens.
        self.assertEqual(model.seen_lengths[:3], [3, 5, 7])
        self.assertTrue(model.training)
        self.assertEqual(model.train_calls, [True])

    def test_bidirectional_is_skipped(self):
        model = _FakeModel(bidirectional=True)
        self._logger()._log_context_eval(self._trainer(model))
        self.assertEqual(self.fake.metrics, {})
        self.assertEqual(model.eval_calls, 0)
        self.assertEqual(model.train_calls, [])

    def test_mode_restored_after_exception(self):
        model = _FakeModel()
        model.fail = True
        with self.assertRaises(RuntimeError):
            self._logger()._log_context_eval(self._trainer(model))
        self.assertTrue(model.training)
        self.assertEqual(model.train_calls, [True])

    def test_target_clipped_to_block_half(self):
        model = _FakeModel(block_size=128)
        trainer = SimpleNamespace(
            model=model,
            val_data=torch.arange(512, dtype=torch.long),
            device="cpu",
            step=1,
        )
        logger = MLFlowLogger.__new__(MLFlowLogger)
        logger.config = MLFlowConfig()
        logger._log_context_eval(trainer)
        self.assertIn("context_eval/k_64/ce", self.fake.metrics)
        self.assertNotIn("context_eval/k_96/ce", self.fake.metrics)
        self.assertEqual(max(model.seen_lengths), 127)

    def test_own_interval_triggers_context_eval(self):
        model = _FakeModel()
        trainer = self._trainer(model, step=500)
        logger = self._logger(context_eval_interval=500)
        logger.on_step(trainer, torch.tensor(0.0))
        self.assertIn("context_eval/k_0/ce", self.fake.metrics)
        self.assertEqual(model.seen_lengths[:3], [3, 5, 7])

    def test_own_interval_off_by_default(self):
        model = _FakeModel()
        trainer = self._trainer(model, step=500)
        logger = self._logger()
        logger.on_step(trainer, torch.tensor(0.0))
        self.assertFalse(any(k.startswith("context_eval/") for k in self.fake.metrics))
        self.assertEqual(model.seen_lengths, [])


if __name__ == "__main__":
    unittest.main()
