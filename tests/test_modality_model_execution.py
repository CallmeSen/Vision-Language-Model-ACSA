import importlib.util
import sys
import types
import unittest
from pathlib import Path

import torch
from torch import nn


SRC_DIR = Path(__file__).resolve().parents[1] / "src"
sys.modules.setdefault("src", types.ModuleType("src"))
for module_name in ("config", "aspect_sequence", "attention"):
    spec = importlib.util.spec_from_file_location(f"src.{module_name}", SRC_DIR / f"{module_name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[f"src.{module_name}"] = module
    spec.loader.exec_module(module)

build_aspect_sequence = sys.modules["src.aspect_sequence"].build_aspect_sequence
GatedFusion = sys.modules["src.attention"].GatedFusion


class AspectSequenceModalityTests(unittest.TestCase):
    def test_fixed_positions_masks_and_zeroed_inactive_evidence(self):
        asp = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        text = torch.tensor([[5.0, 6.0], [7.0, 8.0]])
        image = torch.tensor([[9.0, 10.0], [11.0, 12.0]])
        roi = torch.tensor([[13.0, 14.0], [15.0, 16.0]])
        fuse = torch.tensor([[17.0, 18.0], [19.0, 20.0]])

        seq, mask, positions = build_aspect_sequence(
            asp, text, image, roi, fuse, torch.device("cpu"), {"text", "patch"}
        )

        self.assertEqual(seq.shape, (2, 5, 2))
        torch.testing.assert_close(seq[:, 0], asp)
        torch.testing.assert_close(seq[:, 1], text)
        torch.testing.assert_close(seq[:, 2], image)
        torch.testing.assert_close(seq[:, 3], torch.zeros_like(roi))
        torch.testing.assert_close(seq[:, 4], fuse)
        torch.testing.assert_close(mask, torch.tensor([[1, 1, 1, 0, 1], [1, 1, 1, 0, 1]]))
        torch.testing.assert_close(positions, torch.tensor([[0, 1, 2, 3, 4], [0, 1, 2, 3, 4]]))


class GatedFusionModalityTests(unittest.TestCase):
    def setUp(self):
        self.fusion = GatedFusion(d_h=2, mult=3)

    def test_empty_evidence_rejects(self):
        with self.assertRaises(ValueError):
            self.fusion({})

    def test_unknown_evidence_rejects(self):
        with self.assertRaises(ValueError):
            self.fusion({"patch": torch.ones(1, 2)})

    def test_single_evidence_returns_its_exact_tensor(self):
        evidence = torch.tensor([[2.0, -3.0]])

        result = self.fusion({"roi": evidence})

        self.assertIs(result, evidence)

    def test_absent_modality_does_not_contribute_to_multisource_fusion(self):
        self.fusion.fuse_norm = nn.Identity()
        with torch.no_grad():
            for gate in (self.fusion.gate_txt, self.fusion.gate_img, self.fusion.gate_roi):
                gate.weight.zero_()
                gate.bias.zero_()
            self.fusion.gate_bias.zero_()

        text = torch.tensor([[2.0, 4.0]])
        roi = torch.tensor([[6.0, 8.0]])

        result = self.fusion({"text": text, "roi": roi})

        torch.testing.assert_close(result, 0.5 * text + 0.5 * roi)


if __name__ == "__main__":
    unittest.main()
