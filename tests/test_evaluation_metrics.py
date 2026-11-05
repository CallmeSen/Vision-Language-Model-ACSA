import unittest

import torch

from src.config import ASPECT_LABELS
from src.metrics import (
    METRIC_CONFIG,
    SELECTION_METRIC,
    checkpoint_selection_score,
    compute_multiaspect_metrics,
    reshape_sample_major,
)


class MultiAspectMetricTests(unittest.TestCase):
    def test_flattened_outputs_restore_sample_major_aspect_order(self):
        targets = torch.arange(12, dtype=torch.long)
        logits = torch.full((12, 4), -10.0)
        logits[torch.arange(12), targets % 4] = 10.0

        logits_view, targets_view = reshape_sample_major(logits, targets, batch_size=2)

        self.assertEqual(tuple(logits_view.shape), (2, len(ASPECT_LABELS), 4))
        self.assertTrue(torch.equal(targets_view[0], targets[:6]))
        self.assertTrue(torch.equal(targets_view[1], targets[6:]))
        self.assertTrue(torch.equal(logits_view.argmax(dim=-1), targets_view % 4))

        with self.assertRaises(ValueError):
            reshape_sample_major(torch.zeros(12, 3), targets, batch_size=2)
        with self.assertRaises(ValueError):
            reshape_sample_major(logits, targets.reshape(2, 6), batch_size=2)

    def test_reports_pooled_and_mean_aspect_f1_with_fixed_per_class_schema(self):
        targets = [[0] * len(ASPECT_LABELS) for _ in range(4)]
        predictions = [[0] * len(ASPECT_LABELS) for _ in range(4)]
        for row, label in enumerate((0, 1, 2, 3)):
            targets[row][0] = label
            predictions[row][0] = 0

        metrics = compute_multiaspect_metrics(predictions, targets)

        self.assertEqual(checkpoint_selection_score(metrics), metrics["mean_aspect_macro_f1"])
        self.assertNotEqual(
            checkpoint_selection_score(metrics), metrics["pooled_macro_f1"]
        )
        self.assertEqual(metrics["selection_metric"], SELECTION_METRIC)
        self.assertAlmostEqual(
            metrics["mean_aspect_macro_f1"],
            sum(value["f1_macro"] for value in metrics["per_aspect"].values()) / 6,
        )
        self.assertNotAlmostEqual(
            metrics["pooled_macro_f1"], metrics["mean_aspect_macro_f1"]
        )
        self.assertEqual(metrics["per_aspect_per_class_f1"]["Facilities"], [0.4, 0.0, 0.0, 0.0])
        for aspect in ASPECT_LABELS[1:]:
            self.assertEqual(metrics["per_aspect"][aspect]["f1_macro"], 1.0)
            self.assertEqual(
                metrics["per_aspect"][aspect]["per_class"]["Neutral"]["support"],
                0,
            )
            self.assertEqual(
                len(metrics["per_aspect"][aspect]["confusion_matrix"]), 4
            )
            self.assertTrue(
                all(len(row) == 4 for row in metrics["per_aspect"][aspect]["confusion_matrix"])
            )
        self.assertEqual(METRIC_CONFIG["class_ids"], [0, 1, 2, 3])

    def test_rejects_shape_mismatch_and_empty_evaluation(self):
        with self.assertRaises(ValueError):
            compute_multiaspect_metrics([[0]], [[0]])
        with self.assertRaises(ValueError):
            compute_multiaspect_metrics([], [])


if __name__ == "__main__":
    unittest.main()
