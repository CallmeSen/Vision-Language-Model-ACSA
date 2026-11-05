"""Unit tests for pure ROI telemetry helpers without importing training dependencies."""

import ast
from pathlib import Path
import unittest


TRAINING_PATH = Path(__file__).resolve().parents[1] / "training.py"


def load_training_helpers(*names):
    """Compile selected pure functions from training.py without HF imports."""
    tree = ast.parse(TRAINING_PATH.read_text(encoding="utf-8"), filename=str(TRAINING_PATH))
    selected = [
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in names
    ]
    namespace = {"METRIC_CONFIG": {"selection_metric": "mean_aspect_macro_f1"}}
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(TRAINING_PATH), "exec"), namespace)
    return [namespace[name] for name in names]


class RoiTelemetryHelperTests(unittest.TestCase):
    def setUp(self):
        (
            self.merge_roi_telemetry,
            self.build_result_metadata,
            self.checkpoint_config_matches,
        ) = load_training_helpers(
            "merge_roi_telemetry",
            "build_result_metadata",
            "checkpoint_config_matches",
        )
        self.checkpoint_config_matches.__globals__["modality_configs_match"] = (
            lambda left, right: left["enabled"] == right["enabled"]
        )

    def test_merge_roi_telemetry_combines_counters_and_calculates_rates(self):
        merged = self.merge_roi_telemetry(
            {"image_references": 8, "filename_matches": 6, "boxes_seen": 10},
            {"valid_crops": 7, "dropped_boxes": 3},
        )

        self.assertEqual(
            merged,
            {
                "image_references": 8,
                "filename_matches": 6,
                "filename_unmatched": 0,
                "images_with_boxes": 0,
                "boxes_supplied": 0,
                "boxes_seen": 10,
                "valid_crops": 7,
                "dropped_boxes": 3,
                "filename_match_rate": 0.75,
                "valid_crop_rate": 0.7,
            },
        )

    def test_merge_roi_telemetry_uses_zero_rates_for_zero_denominators(self):
        merged = self.merge_roi_telemetry({}, {})

        self.assertEqual(merged["image_references"], 0)
        self.assertEqual(merged["filename_matches"], 0)
        self.assertEqual(merged["boxes_seen"], 0)
        self.assertEqual(merged["valid_crops"], 0)
        self.assertEqual(merged["filename_match_rate"], 0.0)
        self.assertEqual(merged["valid_crop_rate"], 0.0)

    def test_build_result_metadata_has_exact_schema(self):
        loss_config = {"name": "focal", "gamma": 2.0}
        roi_coverage = {"boxes_seen": 4, "valid_crop_rate": 1.0}
        modality_config = {"enabled": ("text", "patch"), "preset": "text,patch"}

        metadata = self.build_result_metadata(loss_config, roi_coverage, modality_config)

        self.assertEqual(
            set(metadata),
            {"loss_config", "roi_coverage", "modality_config", "metric_config"},
        )
        self.assertIs(metadata["loss_config"], loss_config)
        self.assertIs(metadata["roi_coverage"], roi_coverage)
        self.assertIs(metadata["modality_config"], modality_config)
        self.assertEqual(
            metadata["metric_config"]["selection_metric"],
            "mean_aspect_macro_f1",
        )

    def test_checkpoint_config_requires_identical_enabled_modalities(self):
        current = {"enabled": ("text", "patch")}
        self.assertTrue(self.checkpoint_config_matches(current, current))
        self.assertFalse(self.checkpoint_config_matches(
            current, {"enabled": ("text", "image", "patch")}
        ))


if __name__ == "__main__":
    unittest.main()
