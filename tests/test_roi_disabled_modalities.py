import ast
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


DATA_PATH = Path(__file__).resolve().parents[1] / "src" / "data.py"


def load_dataset_class_without_hf():
    source = DATA_PATH.read_text(encoding="utf-8")
    module = ast.parse(source)
    namespace = {
        "os": __import__("os"),
        "json": json,
        "Optional": __import__("typing").Optional,
        "Dict": __import__("typing").Dict,
        "Any": __import__("typing").Any,
        "List": __import__("typing").List,
        "DATA_DIR": "datasets",
    }
    class_node = next(node for node in module.body if isinstance(node, ast.ClassDef) and node.name == "MultimodalSentimentDataset")
    methods = [
        node for node in class_node.body
        if isinstance(node, ast.FunctionDef) and node.name in {
            "__init__", "_build_roi_dict", "_get_image_names", "_find_roi_for_image",
            "_get_roi_for_image", "get_roi_coverage",
        }
    ]
    class_def = ast.fix_missing_locations(ast.ClassDef(
        name="MultimodalSentimentDataset",
        bases=[], keywords=[], decorator_list=[], body=methods,
    ))
    exec(compile(ast.Module(body=[class_def], type_ignores=[]), str(DATA_PATH), "exec"), namespace)
    return namespace["MultimodalSentimentDataset"]


class RoiDisabledCoverageTests(unittest.TestCase):
    def test_disabled_roi_does_not_open_csv_and_returns_zero_coverage(self):
        dataset_class = load_dataset_class_without_hf()
        with TemporaryDirectory() as temp_dir:
            data_dir = Path(temp_dir)
            (data_dir / "train.json").write_text(
                json.dumps([{"list_img": ["one.jpg", "two.png"]}]), encoding="utf-8"
            )
            with patch("os.path.exists", side_effect=lambda path: str(path).endswith("train.json")):
                dataset = dataset_class("train", str(data_dir), load_roi=False)

            self.assertEqual(dataset.get_roi_coverage(), {
                "image_references": 0,
                "filename_matches": 0,
                "filename_unmatched": 0,
                "images_with_boxes": 0,
                "boxes_supplied": 0,
            })
            self.assertEqual(dataset._get_roi_for_image("one.jpg"), {"boxes": [], "labels": []})


if __name__ == "__main__":
    unittest.main()
