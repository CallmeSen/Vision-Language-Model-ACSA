import importlib.util
from pathlib import Path
import unittest

import torch
import torch.nn.functional as F

_LOSSES_PATH = Path(__file__).resolve().parents[1] / "src" / "losses.py"
_LOSSES_SPEC = importlib.util.spec_from_file_location("losses_under_test", _LOSSES_PATH)
losses = importlib.util.module_from_spec(_LOSSES_SPEC)
_LOSSES_SPEC.loader.exec_module(losses)

NUM_SENTIMENT_CLASSES = losses.NUM_SENTIMENT_CLASSES
compute_auto_alpha = losses.compute_auto_alpha
focal_cross_entropy = losses.focal_cross_entropy
validate_alpha = losses.validate_alpha


class LossesTest(unittest.TestCase):
    def test_sentiment_class_count_is_four(self):
        self.assertEqual(NUM_SENTIMENT_CLASSES, 4)

    def test_gamma_zero_matches_cross_entropy(self):
        logits = torch.tensor([[2.0, -1.0, 0.5, 1.0], [-0.5, 1.5, 0.0, 0.25]])
        targets = torch.tensor([0, 1])
        self.assertTrue(torch.allclose(focal_cross_entropy(logits, targets, gamma=0.0), F.cross_entropy(logits, targets)))

    def test_compute_auto_alpha_returns_normalized_inverse_frequency(self):
        actual = compute_auto_alpha(torch.tensor([10, 1, 2, 5]))
        expected = torch.tensor([0.33333333, 1.83333333, 1.22222222, 0.61111111])
        self.assertEqual(actual.dtype, torch.float32)
        self.assertTrue(torch.allclose(actual, expected, atol=1e-6))

    def test_validate_alpha_accepts_none_and_four_positive_finite_values(self):
        self.assertIsNone(validate_alpha(None))
        self.assertTrue(torch.equal(validate_alpha([1, 2, 3, 4]), torch.tensor([1.0, 2.0, 3.0, 4.0])))

    def test_validate_alpha_rejects_invalid_values(self):
        for alpha in ([1, 2, 3], [1, 2, 3, 0], [1, 2, 3, float("nan")]):
            with self.subTest(alpha=alpha):
                with self.assertRaisesRegex(ValueError, "four positive finite values"):
                    validate_alpha(alpha)

    def test_focal_cross_entropy_ignores_rows_without_alpha(self):
        logits = torch.tensor([[2.0, -1.0, 0.5, 1.0], [-4.0, 3.0, 1.0, 0.0], [-0.5, 1.5, 0.0, 0.25]])
        targets = torch.tensor([0, -100, 1])
        actual = focal_cross_entropy(logits, targets, gamma=2.0)
        ce = F.cross_entropy(logits[[0, 2]], targets[[0, 2]], reduction="none")
        expected = ((1.0 - torch.exp(-ce)).pow(2.0) * ce).mean()
        self.assertTrue(torch.allclose(actual, expected))

    def test_focal_cross_entropy_ignores_rows_before_alpha_lookup(self):
        logits = torch.tensor([[2.0, -1.0, 0.5, 1.0], [-4.0, 3.0, 1.0, 0.0], [-0.5, 1.5, 0.0, 0.25]])
        targets = torch.tensor([0, -100, 1])
        alpha = torch.tensor([0.25, 2.0, 1.0, 1.0])
        actual = focal_cross_entropy(logits, targets, gamma=2.0, alpha=alpha)
        ce = F.cross_entropy(logits[[0, 2]], targets[[0, 2]], reduction="none")
        expected = (alpha[targets[[0, 2]]] * (1.0 - torch.exp(-ce)).pow(2.0) * ce).mean()
        self.assertTrue(torch.allclose(actual, expected))

    def test_gamma_zero_without_alpha_delegates_ignore_index_to_cross_entropy(self):
        logits = torch.tensor([[2.0, -1.0, 0.5, 1.0], [-4.0, 3.0, 1.0, 0.0], [-0.5, 1.5, 0.0, 0.25]])
        targets = torch.tensor([0, -100, 1])
        self.assertTrue(torch.allclose(focal_cross_entropy(logits, targets, gamma=0.0), F.cross_entropy(logits, targets, ignore_index=-100)))

    def test_all_ignored_rows_return_differentiable_zero(self):
        logits = torch.randn(2, NUM_SENTIMENT_CLASSES, requires_grad=True)
        loss = focal_cross_entropy(logits, torch.tensor([-100, -100]), gamma=0.0)
        loss.backward()
        self.assertEqual(loss.item(), 0.0)
        self.assertTrue(torch.equal(logits.grad, torch.zeros_like(logits)))

    def test_focal_cross_entropy_rejects_non_flat_logits(self):
        with self.assertRaisesRegex(ValueError, r"logits must have shape \[N, 4\]"):
            focal_cross_entropy(torch.randn(2, 3, NUM_SENTIMENT_CLASSES), torch.zeros(2, 3, dtype=torch.long))

    def test_focal_cross_entropy_rejects_malformed_all_ignored_targets(self):
        logits = torch.randn(2, NUM_SENTIMENT_CLASSES)
        for targets in (torch.tensor([-100, -100, -100]), torch.tensor([[-100, -100]])):
            with self.subTest(targets=targets):
                with self.assertRaisesRegex(ValueError, r"targets must have shape \[N\]"):
                    focal_cross_entropy(logits, targets)

    def test_focal_cross_entropy_applies_alpha_weights(self):
        logits = torch.tensor([[2.0, -1.0, 0.5, 1.0], [-0.5, 1.5, 0.0, 0.25]])
        targets = torch.tensor([0, 1])
        alpha = torch.tensor([0.25, 2.0, 1.0, 1.0])
        actual = focal_cross_entropy(logits, targets, gamma=2.0, alpha=alpha)
        ce = F.cross_entropy(logits, targets, reduction="none")
        self.assertTrue(torch.allclose(actual, (alpha[targets] * (1.0 - torch.exp(-ce)).pow(2.0) * ce).mean()))

    def test_module_does_not_expose_alternative_public_names(self):
        self.assertFalse(hasattr(losses, "FocalLoss"))
        self.assertFalse(hasattr(losses, "compute_class_weights"))


if __name__ == "__main__":
    unittest.main()
