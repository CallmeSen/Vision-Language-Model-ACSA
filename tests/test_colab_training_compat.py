"""Regression tests for Colab/GPU compatibility fixes in training.py."""

import ast
from pathlib import Path
import types
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
TRAINING_PATH = ROOT / "training.py"


def _load_training_ast():
    return ast.parse(TRAINING_PATH.read_text(encoding="utf-8"), filename=str(TRAINING_PATH))


def _load_function(name, namespace):
    tree = _load_training_ast()
    node = next(
        n for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == name
    )
    module = ast.Module(body=[node], type_ignores=[])
    exec(compile(module, str(TRAINING_PATH), "exec"), namespace)
    return namespace[name]


class ColabTrainingCompatibilityTests(unittest.TestCase):
    def test_training_imports_reshape_sample_major_from_metrics(self):
        tree = _load_training_ast()
        imported_from_metrics = set()
        for node in tree.body:
            if isinstance(node, ast.ImportFrom) and node.module == "src.metrics":
                imported_from_metrics.update(alias.name for alias in node.names)

        self.assertIn("reshape_sample_major", imported_from_metrics)

    def test_resolve_amp_dtype_handles_cpu_t4_and_ampere_gpus(self):
        fake_torch = types.SimpleNamespace(
            float32="fp32",
            float16="fp16",
            bfloat16="bf16",
            device=lambda s: types.SimpleNamespace(type=s),
            dtype=object,
            cuda=types.SimpleNamespace(is_bf16_supported=lambda: True),
        )
        resolve_amp_dtype = _load_function("resolve_amp_dtype", {"torch": fake_torch})

        self.assertEqual(resolve_amp_dtype(types.SimpleNamespace(type="cpu")), "fp32")
        self.assertEqual(resolve_amp_dtype(types.SimpleNamespace(type="cuda")), "bf16")

        fake_torch.cuda.is_bf16_supported = lambda: False
        self.assertEqual(resolve_amp_dtype(types.SimpleNamespace(type="cuda")), "fp16")

    def test_parse_args_accepts_gradient_checkpointing_flag(self):
        import argparse
        import sys

        namespace = {
            "argparse": argparse,
            "DATA_DIR": "datasets",
            "OUTPUT_DIR": "outputs",
            "BATCH_SIZE": 8,
            "GRADIENT_ACCUMULATION": 2,
            "MAX_EPOCHS": 15,
            "EARLY_STOPPING_PATIENCE": 4,
            "LR_LORA": 2e-5,
            "LR_OTHER": 3e-5,
            "WEIGHT_DECAY": 0.01,
            "WARMUP_RATIO": 0.1,
            "LOSS_TYPE": "focal",
            "FOCAL_GAMMA": 1.0,
            "FOCAL_ALPHA": "auto",
            "AUX_LOSS_WEIGHT": 0.1,
        }
        parse_args = _load_function("parse_args", namespace)

        with patch.object(sys, "argv", ["training.py"]):
            default_args = parse_args()
        self.assertFalse(default_args.gradient_checkpointing)

        with patch.object(sys, "argv", ["training.py", "--gradient_checkpointing"]):
            gc_args = parse_args()
        self.assertTrue(gc_args.gradient_checkpointing)


if __name__ == "__main__":
    unittest.main()
