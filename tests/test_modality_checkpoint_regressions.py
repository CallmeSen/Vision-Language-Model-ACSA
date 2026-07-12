"""Regression coverage for modality-aware checkpoint persistence."""

import ast
from pathlib import Path
import unittest


TRAINING_PATH = Path(__file__).resolve().parents[1] / "training.py"


class ModalityCheckpointRegressionTests(unittest.TestCase):
    def setUp(self):
        self.source = TRAINING_PATH.read_text(encoding="utf-8")
        self.tree = ast.parse(self.source, filename=str(TRAINING_PATH))

    def _function(self, name):
        return next(
            node for node in self.tree.body
            if isinstance(node, ast.FunctionDef) and node.name == name
        )

    def test_save_checkpoint_only_serializes_modules_present_for_selected_modalities(self):
        source = ast.get_source_segment(self.source, self._function("save_checkpoint"))

        self.assertIn("module = getattr(model, attribute, None)", source)
        self.assertIn("if module is not None:", source)
        self.assertNotIn("model.text_retriever.state_dict()", source)
        self.assertNotIn("model.img_retriever.state_dict()", source)
        self.assertNotIn("model.patch_retriever.state_dict()", source)
        self.assertNotIn("model.roi_retriever.state_dict()", source)

    def test_load_model_weights_only_loads_modules_present_for_selected_modalities(self):
        source = ast.get_source_segment(self.source, self._function("load_model_weights"))

        self.assertIn("module = getattr(model, attribute, None)", source)
        self.assertIn("if module is not None and state:", source)
        self.assertNotIn("model.text_retriever.load_state_dict", source)
        self.assertNotIn("model.img_retriever.load_state_dict", source)
        self.assertNotIn("model.patch_retriever.load_state_dict", source)
        self.assertNotIn("model.roi_retriever.load_state_dict", source)

    def test_roi_telemetry_schema_has_required_dropped_box_fields(self):
        telemetry_assignment = next(
            node for node in self.tree.body
            if isinstance(node, ast.Assign)
            and any(
                isinstance(target, ast.Name) and target.id == "ROI_TELEMETRY_FIELDS"
                for target in node.targets
            )
        )
        fields = {element.value for element in telemetry_assignment.value.elts}

        self.assertTrue({
            "image_references", "filename_matches", "filename_unmatched",
            "images_with_boxes", "boxes_supplied", "boxes_seen", "valid_crops",
            "dropped_boxes",
        }.issubset(fields))


if __name__ == "__main__":
    unittest.main()
