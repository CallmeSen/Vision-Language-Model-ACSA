"""Regression parity checks for the full ACSA modality stack at b75794e.

The harness replaces pretrained and vision dependencies with deterministic tiny torch
modules, so it exercises model construction and forward execution without network I/O.
"""

from __future__ import annotations

import contextlib
import subprocess
import sys
import types
import unittest
from pathlib import Path

import torch
import torch.nn as nn


WORKTREE = Path(__file__).resolve().parents[1]
CURRENT_MODEL = WORKTREE / "src" / "aspect_model.py"
REFERENCE = "b75794e"


class _FakeTokenizer:
    eos_token = "<eos>"
    pad_token = None


class _FakeAutoTokenizer:
    @staticmethod
    def from_pretrained(*_args, **_kwargs):
        return _FakeTokenizer()


class _FakeLLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(32, 8)
        self.decoder = nn.Linear(8, 8)

    def get_input_embeddings(self):
        return self.embed

    def forward(self, inputs_embeds, **_kwargs):
        return types.SimpleNamespace(last_hidden_state=self.decoder(inputs_embeds))


class _FakeAutoModel:
    @staticmethod
    def from_pretrained(*_args, **_kwargs):
        return _FakeLLM()


class _FakeSigLIPEncoder(nn.Module):
    def __init__(self, model_name):
        super().__init__()
        self.model_name = model_name
        self.encoder = nn.Linear(3, 4)

    def forward(self, pixel_values):
        features = self.encoder(pixel_values)
        return features, features.mean(dim=2)

    def encode_roi(self, pixel_values, roi_data, raw_images):
        del roi_data, raw_images
        return self.encoder(pixel_values[:, :, :1])


class _FakeProjector(nn.Module):
    def __init__(self, d_v=4, d_h=8):
        super().__init__()
        self.fc1 = nn.Linear(d_v, d_h)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(d_h, d_h)

    def forward(self, values):
        return self.fc2(self.act(self.fc1(values)))


class _FakeAspectQuery(nn.Module):
    def __init__(self, d_h=8, num_aspects=2):
        super().__init__()
        self.embed = nn.Embedding(num_aspects, d_h)
        nn.init.normal_(self.embed.weight, std=0.02)

    def all_queries(self):
        return self.embed.weight


class _FakeRetriever(nn.Module):
    def __init__(self, d_h=8, **_kwargs):
        super().__init__()
        self.proj = nn.Linear(d_h, d_h)

    def forward(self, query, evidence, mask):
        weights = mask.to(evidence.dtype).unsqueeze(-1)
        pooled = (evidence * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1)
        result = self.proj(query + pooled)
        return result, mask.to(evidence.dtype)


class _FakeTextRetriever(_FakeRetriever):
    def forward(self, query, evidence, mask):
        return super().forward(query, evidence, mask)[0]


class _FakeFusion(nn.Module):
    def __init__(self, d_h=8):
        super().__init__()
        self.proj = nn.Linear(d_h * 3, d_h)

    def forward(self, text, image=None, roi=None):
        if isinstance(text, dict):
            image = text["image"]
            roi = text["roi"]
            text = text["text"]
        return self.proj(torch.cat([text, image, roi], dim=-1))


def _build_aspect_sequence(asp, txt_evi, img_evi, roi_evi, fuse, device, active_evidence=None):
    del active_evidence
    sequence = torch.stack([asp, txt_evi, img_evi, roi_evi, fuse], dim=1)
    batch = sequence.size(0)
    return (
        sequence,
        torch.ones(batch, 5, dtype=torch.long, device=device),
        torch.arange(5, device=device).unsqueeze(0).expand(batch, -1),
    )


@contextlib.contextmanager
def _fake_model_dependencies():
    config = types.ModuleType("src.config")
    config.LLM_NAME = "fake-llm"
    config.VIT_NAME = "fake-vit"
    config.LLM_HIDDEN = 8
    config.VIT_HIDDEN = 4
    config.LORA_R = 2
    config.LORA_ALPHA = 2
    config.LORA_TARGET_MODULES = []
    config.NUM_ASPECTS = 2
    config.MAX_PATCH_TOKENS_PER_IMAGE = 2
    config.MAX_ROI_TOKENS_PER_IMAGE = 1
    config.PATCH_RETRIEVER_HEADS = 2
    config.AUX_LOSS_WEIGHT = 0.1

    transformers = types.ModuleType("transformers")
    transformers.AutoModel = _FakeAutoModel
    transformers.AutoTokenizer = _FakeAutoTokenizer

    vit_encoder = types.ModuleType("src.vit_encoder")
    vit_encoder.SigLIPEncoder = _FakeSigLIPEncoder
    projector = types.ModuleType("src.projector_layer")
    projector.MLPProjector = _FakeProjector
    projector.RoIProjector = _FakeProjector
    attention = types.ModuleType("src.attention")
    attention.AspectQuery = _FakeAspectQuery
    attention.TextRetriever = _FakeTextRetriever
    attention.ImageRetriever = _FakeRetriever
    attention.RoiRetriever = _FakeRetriever
    attention.PatchRetriever = _FakeRetriever
    attention.GatedFusion = _FakeFusion
    sequence = types.ModuleType("src.aspect_sequence")
    sequence.build_aspect_sequence = _build_aspect_sequence
    losses = types.ModuleType("src.losses")
    losses.focal_cross_entropy = lambda logits, targets, **_kwargs: nn.functional.cross_entropy(logits, targets)
    modalities = types.ModuleType("src.modalities")
    modalities.FULL_MODALITIES = ("text", "image", "patch", "roi")
    modalities.resolve_modality_config = lambda _value: {
        "enabled": modalities.FULL_MODALITIES,
        "preset": "full",
    }

    replacements = {
        "transformers": transformers,
        "src.config": config,
        "src.vit_encoder": vit_encoder,
        "src.projector_layer": projector,
        "src.attention": attention,
        "src.aspect_sequence": sequence,
        "src.losses": losses,
        "src.modalities": modalities,
    }
    original = {name: sys.modules.get(name) for name in replacements}
    sys.modules.update(replacements)
    try:
        yield
    finally:
        for name, module in original.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


def _load_source(name, source):
    module = types.ModuleType(name)
    module.__file__ = f"<{name}>"
    sys.modules[name] = module
    exec(compile(source, module.__file__, "exec"), module.__dict__)
    return module


def _load_models():
    reference = subprocess.run(
        ["git", "show", f"{REFERENCE}:src/aspect_model.py"],
        cwd=WORKTREE,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    current = CURRENT_MODEL.read_text(encoding="utf-8")
    with _fake_model_dependencies():
        current_module = _load_source("_parity_current_aspect_model", current)
        reference_module = _load_source("_parity_reference_aspect_model", reference)
        torch.manual_seed(1729)
        current_model = current_module.MultimodalACSAModel(
            use_lora=False, dtype=torch.float32, text_encoder_mode="embedding"
        )
        torch.manual_seed(1729)
        reference_model = reference_module.MultimodalACSAModel(use_lora=False, dtype=torch.float32)
    return current_model, reference_model


class FullModalityParityTest(unittest.TestCase):
    def test_full_non_lora_model_matches_reference_topology_state_trainability_and_forward(self):
        current, reference = _load_models()

        self.assertEqual(list(current._modules), list(reference._modules))
        self.assertEqual(list(current.state_dict()), list(reference.state_dict()))
        self.assertEqual(
            {name: parameter.requires_grad for name, parameter in current.named_parameters()},
            {name: parameter.requires_grad for name, parameter in reference.named_parameters()},
        )
        for name, tensor in current.state_dict().items():
            torch.testing.assert_close(tensor, reference.state_dict()[name], rtol=0, atol=0, msg=name)

        inputs = {
            "input_ids": torch.tensor([[1, 2, 3]]),
            "attention_mask": torch.tensor([[1, 1, 1]]),
            "pixel_values": torch.tensor([[[[1.0, 0.0, 0.5], [0.2, 1.0, -0.5]]]]),
            "roi_data": [[{}]],
            "aspect_labels": [{0: 3, 1: 1}],
            "image_mask": torch.tensor([[1.0]]),
            "raw_images": [[None]],
        }
        current.eval()
        reference.eval()
        with torch.no_grad():
            current_output = current(**inputs)
            reference_output = reference(**inputs)

        self.assertEqual(set(current_output), set(reference_output))
        for name, value in current_output.items():
            torch.testing.assert_close(value, reference_output[name], rtol=0, atol=0, msg=name)


if __name__ == "__main__":
    unittest.main()
