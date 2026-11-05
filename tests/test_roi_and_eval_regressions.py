import importlib.util
import sys
import types
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
ASPECT_LABELS = ["Facilities", "Public_area", "Location", "Food", "Room", "Service"]
NUM_ASPECTS = 6
_MISSING = object()
_STUBBED_MODULES = (
    "src",
    "src.config",
    "src.data",
    "src.vit_encoder",
    "src.aspect_model",
    "src.metrics",
    "pandas",
    "sklearn",
    "sklearn.metrics",
    "transformers",
    "test_eval",
)


def preserve_stubbed_modules(test_case):
    originals = {name: sys.modules.get(name, _MISSING) for name in _STUBBED_MODULES}

    def restore():
        for name in _STUBBED_MODULES:
            sys.modules.pop(name, None)
            if originals[name] is not _MISSING:
                sys.modules[name] = originals[name]

    test_case.addCleanup(restore)


def load_module(module_name, relative_path):
    spec = importlib.util.spec_from_file_location(module_name, ROOT / relative_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def install_lightweight_src_stubs():
    src_pkg = types.ModuleType("src")
    src_pkg.__path__ = [str(ROOT / "src")]
    sys.modules["src"] = src_pkg

    config = types.ModuleType("src.config")
    config.DATA_DIR = "datasets"
    config.IMAGE_SIZE = 256
    config.MAX_IMAGES = 7
    config.MAX_TEXT_LEN = 256
    config.ASPECT_LABELS = ASPECT_LABELS
    config.NUM_ASPECTS = NUM_ASPECTS
    config.VIT_NAME = "fake-vit"
    config.VIT_HIDDEN = 1152
    config.LLM_NAME = "fake-llm"
    config.BATCH_SIZE = 8
    config.OUTPUT_DIR = "output_model"
    sys.modules["src.config"] = config

    pandas = types.ModuleType("pandas")
    pandas.read_csv = lambda *args, **kwargs: None
    pandas.DataFrame = type("DataFrame", (), {})
    sys.modules["pandas"] = pandas
    return config


class RoiRegressionTests(unittest.TestCase):
    def setUp(self):
        preserve_stubbed_modules(self)
        install_lightweight_src_stubs()

    def test_roi_lookup_matches_png_image_names_to_stem_csv_keys(self):
        data_module = load_module("src.data", "src/data.py")
        dataset = data_module.MultimodalSentimentDataset.__new__(
            data_module.MultimodalSentimentDataset
        )
        dataset._roi_dict = {
            "image_1_2": {
                "boxes": [[321.0, 0.0, 338.0, 26.0]],
                "labels": ["public_area"],
            }
        }

        roi = dataset._get_roi_for_image("image_1_2.png")

        self.assertEqual(roi["boxes"], [[321.0, 0.0, 338.0, 26.0]])
        self.assertEqual(roi["labels"], ["public_area"])

    def test_roi_crop_accepts_absolute_512_space_boxes_on_resized_images(self):
        vit_module = load_module("src.vit_encoder", "src/vit_encoder.py")
        encoder = vit_module.SigLIPEncoder.__new__(vit_module.SigLIPEncoder)

        class FakeProcessor:
            def __call__(self, images, return_tensors):
                return {
                    "pixel_values": torch.ones(
                        1, 3, vit_module.ROI_CROP_SIZE, vit_module.ROI_CROP_SIZE,
                        dtype=torch.float32,
                    )
                }

        encoder.processor = FakeProcessor()
        resized_image = Image.new("RGB", (256, 256), color="white")

        crops = encoder._process_roi_crops(
            resized_image,
            [[321.0, 0.0, 338.0, 26.0]],
        )

        self.assertEqual(
            tuple(crops.shape),
            (1, 3, vit_module.ROI_CROP_SIZE, vit_module.ROI_CROP_SIZE),
        )


class TestEvalRegressionTests(unittest.TestCase):
    def setUp(self):
        preserve_stubbed_modules(self)
        install_lightweight_src_stubs()
        sklearn = types.ModuleType("sklearn")
        metrics = types.ModuleType("sklearn.metrics")

        def accuracy_score(labels, preds):
            return sum(int(a == b) for a, b in zip(labels, preds)) / len(labels)

        def metric_stub(y_true, y_pred, average="macro", zero_division=0, **kwargs):
            if average is None:
                return torch.zeros(4).numpy()
            return accuracy_score(y_true, y_pred)

        def precision_recall_fscore_support(
            y_true, y_pred, labels=None, zero_division=0
        ):
            return (
                torch.zeros(4).numpy(),
                torch.zeros(4).numpy(),
                torch.zeros(4).numpy(),
                torch.zeros(4, dtype=torch.long).numpy(),
            )

        def confusion_matrix(y_true, y_pred, labels=None):
            return torch.zeros(4, 4, dtype=torch.long).numpy()

        metrics.f1_score = metric_stub
        metrics.precision_score = metric_stub
        metrics.recall_score = metric_stub
        metrics.precision_recall_fscore_support = precision_recall_fscore_support
        metrics.confusion_matrix = confusion_matrix
        metrics.accuracy_score = accuracy_score
        sklearn.metrics = metrics
        sys.modules["sklearn"] = sklearn
        sys.modules["sklearn.metrics"] = metrics

        aspect_model = types.ModuleType("src.aspect_model")
        aspect_model.MultimodalACSAModel = object
        sys.modules["src.aspect_model"] = aspect_model

        data = types.ModuleType("src.data")
        data.MultimodalSentimentDataset = object
        data.collate_fn = lambda batch: batch
        sys.modules["src.data"] = data

        transformers = types.ModuleType("transformers")
        transformers.AutoTokenizer = object
        sys.modules["transformers"] = transformers

    def test_test_epoch_computes_per_aspect_metrics_from_sample_major_logits(self):
        test_eval = load_module("test_eval", "test_eval.py")

        batch_size = 2
        targets_view = torch.zeros(batch_size, NUM_ASPECTS, dtype=torch.long)
        logits_view = torch.zeros(batch_size, NUM_ASPECTS, 4)
        logits_view[..., 0] = 10.0
        logits_view[1, 0, :] = 0.0
        logits_view[1, 0, 1] = 10.0  # only sample 1 / aspect 0 is wrong

        class FakeModel:
            def eval(self):
                pass

            def __call__(self, **kwargs):
                return {
                    "ce_loss": torch.tensor(0.0),
                    "logits": logits_view.reshape(batch_size * NUM_ASPECTS, 4),
                    "targets": targets_view.reshape(-1),
                }

        class FakeTokenizer:
            def __call__(self, comments, return_tensors, padding, truncation, max_length):
                return {
                    "input_ids": torch.ones(len(comments), 3, dtype=torch.long),
                    "attention_mask": torch.ones(len(comments), 3, dtype=torch.long),
                }

        dataloader = [
            {
                "comments": ["sample 0", "sample 1"],
                "pixel_values": torch.zeros(batch_size, 1, 3, 2, 2),
                "aspect_labels": [{}, {}],
                "image_names": [[], []],
                "roi_data": [[], []],
                "image_mask": torch.zeros(batch_size, 1),
                "raw_images": [[None], [None]],
            }
        ]

        with patch.object(
            test_eval.torch, "autocast", lambda *args, **kwargs: nullcontext()
        ):
            results = test_eval.test_epoch(
                FakeModel(), dataloader, FakeTokenizer(), torch.device("cpu")
            )

        self.assertEqual(results["per_aspect"][ASPECT_LABELS[0]]["accuracy"], 0.5)
        for aspect_name in ASPECT_LABELS[1:]:
            self.assertEqual(results["per_aspect"][aspect_name]["accuracy"], 1.0)


if __name__ == "__main__":
    unittest.main()
