"""Behavioral parity for serialized LoRA and task-head checkpoint weights."""

import ast
import importlib.util
import os
from pathlib import Path
import tempfile
import unittest

import torch
from torch import nn


ROOT = Path(__file__).resolve().parents[1]
TRAINING_PATH = ROOT / "training.py"


@unittest.skipUnless(importlib.util.find_spec("peft") is not None, "PEFT is required")
class CheckpointLoaderParityTests(unittest.TestCase):
    def test_saved_adapter_and_head_restore_identical_logits(self):
        from peft import LoraConfig, get_peft_model, get_peft_model_state_dict
        from safetensors.torch import save_file

        class TinyLlm(nn.Module):
            def __init__(self):
                super().__init__()
                self.q_proj = nn.Linear(4, 4)

            def forward(self, values):
                return self.q_proj(values)

        class TinyAcsModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.llm = get_peft_model(
                    TinyLlm(),
                    LoraConfig(
                        r=2,
                        lora_alpha=4,
                        target_modules=["q_proj"],
                        task_type=None,
                    ),
                )
                self.head = nn.Linear(4, 3)

            def forward(self, values):
                return self.head(self.llm(values))

        torch.manual_seed(17)
        source = TinyAcsModel().eval()
        with torch.no_grad():
            for name, parameter in source.llm.named_parameters():
                if "lora_B" in name:
                    parameter.fill_(0.25)
            source.head.weight.fill_(0.4)
            source.head.bias.fill_(-0.1)

        state = {
            f"head.{name}": value.detach().cpu().contiguous()
            for name, value in source.head.state_dict().items()
        }
        state.update({
            f"lora.{name}": value.detach().cpu().contiguous()
            for name, value in get_peft_model_state_dict(source.llm).items()
        })
        inputs = torch.tensor([[0.2, -0.5, 1.0, 0.3]])
        expected_logits = source(inputs).detach()

        torch.manual_seed(17)
        target = TinyAcsModel().eval()
        with torch.no_grad():
            target.head.weight.zero_()
            target.head.bias.fill_(1.0)
            for name, parameter in target.llm.named_parameters():
                if "lora_B" in name:
                    parameter.zero_()

        tree = ast.parse(TRAINING_PATH.read_text(encoding="utf-8"))
        loader = next(
            node for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "load_model_weights"
        )
        namespace = {
            "MultimodalACSAModel": object,
            "os": os,
            "torch": torch,
        }
        module = ast.Module(body=[loader], type_ignores=[])
        exec(compile(module, str(TRAINING_PATH), "exec"), namespace)

        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint_path = Path(temp_dir) / "best_checkpoint.pt"
            save_file(state, str(checkpoint_path).replace(".pt", "_model.safetensors"))
            namespace["load_model_weights"](
                target, str(checkpoint_path), device="cpu"
            )

        torch.testing.assert_close(target(inputs), expected_logits, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
