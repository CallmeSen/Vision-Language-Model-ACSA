import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image

import inference
from src.config import ASPECT_LABELS, IMAGE_SIZE, MAX_IMAGES


class FakeSiglipProcessor:
    def __call__(self, images, return_tensors):
        pixel_values = torch.zeros(1, 3, IMAGE_SIZE, IMAGE_SIZE)
        pixel_values[:, 0].fill_(images.getpixel((0, 0))[0] / 255.0)
        return {"pixel_values": pixel_values}


class FakeTokenizer:
    def __call__(self, text, return_tensors, padding, truncation, max_length):
        batch_size = len(text) if isinstance(text, list) else 1
        return {
            "input_ids": torch.ones(batch_size, 3, dtype=torch.long),
            "attention_mask": torch.ones(batch_size, 3, dtype=torch.long),
        }


class FixedLogitModel:
    def __init__(self):
        self.calls = []

    def eval(self):
        return self

    def inference(self, **kwargs):
        self.calls.append(kwargs)
        batch_size = kwargs["input_ids"].size(0)
        aspect_logits = torch.tensor([0.0, 1.0, 2.0, 3.0]).repeat(
            batch_size * len(ASPECT_LABELS), 1
        )
        return aspect_logits


class InferenceContractTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        root = Path(self.temp_dir.name)
        self.red_path = root / "red.png"
        self.blue_path = root / "blue.png"
        Image.new("RGB", (32, 18), (255, 0, 0)).save(self.red_path)
        Image.new("RGB", (18, 32), (0, 0, 255)).save(self.blue_path)
        self.missing_path = root / "missing.png"
        self.processor_patch = patch.object(
            inference, "_get_siglip_processor", return_value=FakeSiglipProcessor()
        )
        self.processor_patch.start()
        self.addCleanup(self.processor_patch.stop)
        self.addCleanup(self.temp_dir.cleanup)

    def assert_probabilities_are_softmax(self, result):
        expected = torch.softmax(torch.tensor([0.0, 1.0, 2.0, 3.0]), dim=-1)
        for aspect in ASPECT_LABELS:
            prediction = result[aspect]
            actual = torch.tensor(
                [prediction["probabilities"][label] for label in inference.SENTIMENT_LABELS]
            )
            self.assertTrue(torch.allclose(actual, expected, atol=1e-6))
            self.assertAlmostEqual(float(actual.sum()), 1.0, places=6)
            self.assertAlmostEqual(prediction["confidence"], float(expected.max()), places=6)

    def test_single_prediction_keeps_missing_image_slots_and_returns_probabilities(self):
        model = FixedLogitModel()
        paths = [str(self.red_path), str(self.missing_path), str(self.blue_path)]
        roi_data = [
            {"boxes": [[1, 2, 3, 4]], "labels": ["a"]},
            {"boxes": [[5, 6, 7, 8]], "labels": ["b"]},
            {"boxes": [[9, 10, 11, 12]], "labels": ["c"]},
        ]

        result = inference.predict_all_aspects(
            model, FakeTokenizer(), "review", paths, roi_data=roi_data, device="cpu"
        )

        call = model.calls[0]
        self.assertEqual(
            call["aspect_labels"],
            [{aspect_idx: 0 for aspect_idx in range(len(ASPECT_LABELS))}],
        )
        self.assertEqual(tuple(call["pixel_values"].shape), (1, MAX_IMAGES, 3, IMAGE_SIZE, IMAGE_SIZE))
        self.assertEqual(call["image_mask"].tolist()[0][:3], [1.0, 0.0, 1.0])
        self.assertIsNotNone(call["raw_images"][0][0])
        self.assertIsNone(call["raw_images"][0][1])
        self.assertIsNotNone(call["raw_images"][0][2])
        self.assertEqual(len(call["roi_data"][0]), MAX_IMAGES)
        self.assertEqual(call["roi_data"][0][1]["boxes"], [[5, 6, 7, 8]])
        self.assert_probabilities_are_softmax(result)

    def test_batch_prediction_passes_masks_and_returns_probabilities(self):
        model = FixedLogitModel()
        results = inference.predict_batch(
            model,
            FakeTokenizer(),
            ["review"],
            [[str(self.red_path), str(self.missing_path)]],
            device="cpu",
            batch_size=1,
        )

        call = model.calls[0]
        self.assertEqual(call["image_mask"].tolist()[0][:2], [1.0, 0.0])
        self.assertIsNone(call["raw_images"][0][1])
        self.assertEqual(len(call["roi_data"][0]), MAX_IMAGES)
        self.assert_probabilities_are_softmax(results[0])


if __name__ == "__main__":
    unittest.main()
