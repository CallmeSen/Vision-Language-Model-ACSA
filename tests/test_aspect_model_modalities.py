import importlib
import sys
import types
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn


_MISSING = object()
_MODULE_NAMES = ("transformers", "src.vit_encoder", "src.aspect_model")
_original_modules = {}
aspect_model = None


def setUpModule():
    """Import the model against test stubs without leaking module substitutions."""
    global aspect_model

    _original_modules.update(
        {name: sys.modules.get(name, _MISSING) for name in _MODULE_NAMES}
    )

    transformers = types.ModuleType("transformers")
    transformers.AutoModel = types.SimpleNamespace(from_pretrained=None)
    transformers.AutoTokenizer = types.SimpleNamespace(from_pretrained=None)

    vit_encoder = types.ModuleType("src.vit_encoder")
    vit_encoder.SigLIPEncoder = object

    sys.modules["transformers"] = transformers
    sys.modules["src.vit_encoder"] = vit_encoder
    sys.modules.pop("src.aspect_model", None)
    aspect_model = importlib.import_module("src.aspect_model")


def tearDownModule():
    """Restore the exact sys.modules entries present before this test module ran."""
    for name in _MODULE_NAMES:
        sys.modules.pop(name, None)
        original = _original_modules.get(name, _MISSING)
        if original is not _MISSING:
            sys.modules[name] = original


class _FakeLLM(nn.Module):
    def __init__(self, hidden_size=4):
        super().__init__()
        self.embedding = nn.Embedding(16, hidden_size)
        self.calls = 0
        self.contextual_calls = 0
        self.last_input_ids = None
        self.last_attention_mask = None
        self.last_use_cache = None

    def get_input_embeddings(self):
        return self.embedding

    def forward(
        self,
        inputs_embeds=None,
        input_ids=None,
        attention_mask=None,
        use_cache=None,
        **_kwargs,
    ):
        self.calls += 1
        if input_ids is not None:
            self.contextual_calls += 1
            self.last_input_ids = input_ids.detach().clone()
            self.last_attention_mask = attention_mask.detach().clone()
            self.last_use_cache = use_cache
            hidden_states = self.embedding(input_ids).cumsum(dim=1)
        else:
            hidden_states = inputs_embeds
        return SimpleNamespace(last_hidden_state=hidden_states)


class _FakeSigLIP(nn.Module):
    instances = []

    def __init__(self, *_args, **_kwargs):
        super().__init__()
        self.forward_calls = 0
        self.roi_calls = 0
        self._telemetry = {"boxes_seen": 0, "valid_crops": 0, "dropped_boxes": 0}
        self.__class__.instances.append(self)

    def forward(self, pixel_values):
        self.forward_calls += 1
        batch, images = pixel_values.shape[:2]
        return torch.ones(batch, images, 2, 4), torch.ones(batch, images, 4)

    def encode_roi(self, pixel_values, *_args):
        self.roi_calls += 1
        batch, images = pixel_values.shape[:2]
        return torch.ones(batch, images, 1, 4)

    def get_roi_telemetry(self):
        return dict(self._telemetry)

    def reset_roi_telemetry(self):
        self._telemetry = {"boxes_seen": 0, "valid_crops": 0, "dropped_boxes": 0}


class _Projector(nn.Module):
    def __init__(self, *_args, **_kwargs):
        super().__init__()
        self.calls = 0

    def forward(self, value):
        self.calls += 1
        return value


class _AspectQueries(nn.Module):
    def __init__(self, *_args, **_kwargs):
        super().__init__()
        self.query = nn.Parameter(torch.ones(6, 4))

    def all_queries(self):
        return self.query


class _Retriever(nn.Module):
    def __init__(self, *_args, **_kwargs):
        super().__init__()
        self.calls = 0

    def forward(self, query, *_args):
        self.calls += 1
        return query, torch.ones(query.size(0), 1)


class _TextRetriever(_Retriever):
    def forward(self, query, *_args):
        self.calls += 1
        return query


class _Fusion(nn.Module):
    def __init__(self, *_args, **_kwargs):
        super().__init__()
        self.calls = 0

    def forward(self, evidence):
        self.calls += 1
        return next(iter(evidence.values()))


class _Head(nn.Module):
    def __init__(self, *_args, **_kwargs):
        super().__init__()

    def forward(self, value):
        return torch.zeros(value.size(0), 4)


class _PresenceHead(nn.Module):
    def forward(self, value):
        return torch.zeros(value.size(0), 1)


class _Tokenizer:
    eos_token = "</s>"
    pad_token = None


class MultimodalACSAModelModalityExecutionTests(unittest.TestCase):
    def setUp(self):
        _FakeSigLIP.instances.clear()
        self.patches = [
            patch.object(aspect_model.AutoModel, "from_pretrained", return_value=_FakeLLM()),
            patch.object(aspect_model.AutoTokenizer, "from_pretrained", return_value=_Tokenizer()),
            patch.object(aspect_model, "SigLIPEncoder", _FakeSigLIP),
            patch.object(aspect_model, "MLPProjector", _Projector),
            patch.object(aspect_model, "RoIProjector", _Projector),
            patch.object(aspect_model.nn, "Linear", side_effect=lambda *_args: _Projector()),
            patch.object(aspect_model, "AspectQuery", _AspectQueries),
            patch.object(aspect_model, "TextRetriever", _TextRetriever),
            patch.object(aspect_model, "ImageRetriever", _Retriever),
            patch.object(aspect_model, "PatchRetriever", _Retriever),
            patch.object(aspect_model, "RoiRetriever", _Retriever),
            patch.object(aspect_model, "GatedFusion", _Fusion),
            patch.object(aspect_model, "ClassificationHead", _Head),
            patch.object(
                aspect_model.nn,
                "Sequential",
                side_effect=lambda *_args: _PresenceHead(),
            ),
        ]
        for active_patch in self.patches:
            active_patch.start()
        self.addCleanup(patch.stopall)
        self.inputs = {
            "input_ids": torch.tensor([[1, 2]]),
            "attention_mask": torch.ones(1, 2),
            "pixel_values": torch.ones(1, 1, 3, 2, 2),
            "roi_data": [[{"boxes": []}]],
            "aspect_labels": [{}],
            "image_mask": torch.ones(1, 1),
            "raw_images": [[None]],
        }

    def test_text_roi_avoids_full_image_and_patch_components_but_encodes_roi(self):
        model = aspect_model.MultimodalACSAModel(
            use_lora=False, modalities="text,roi"
        )

        result = model(**self.inputs)

        self.assertEqual(result["logits"].shape, (6, 4))
        self.assertEqual(model.llm.contextual_calls, 1)
        self.assertTrue(torch.equal(model.llm.last_input_ids, self.inputs["input_ids"]))
        self.assertTrue(
            torch.equal(model.llm.last_attention_mask, self.inputs["attention_mask"])
        )
        self.assertFalse(model.llm.last_use_cache)
        self.assertEqual(model.siglip.forward_calls, 0)
        self.assertEqual(model.siglip.roi_calls, 1)
        self.assertEqual(model.text_retriever.calls, 6)
        self.assertEqual(model.roi_retriever.calls, 6)
        self.assertFalse(hasattr(model, "img_retriever"))
        self.assertFalse(hasattr(model, "patch_retriever"))
        self.assertFalse(hasattr(model, "mlp_projector"))
        self.assertFalse(hasattr(model, "img_sum_projector"))

    def test_image_patch_roi_skips_text_and_runs_all_active_vision_branches(self):
        model = aspect_model.MultimodalACSAModel(
            use_lora=False, modalities="image,patch,roi"
        )
        with patch.object(model, "_embed_tokens", side_effect=AssertionError("text inactive")):
            result = model(**self.inputs)

        self.assertEqual(result["targets"].shape, (6,))
        self.assertEqual(model.siglip.forward_calls, 1)
        self.assertEqual(model.siglip.roi_calls, 1)
        self.assertEqual(model.img_retriever.calls, 6)
        self.assertEqual(model.patch_retriever.calls, 6)
        self.assertEqual(model.roi_retriever.calls, 6)
        self.assertFalse(hasattr(model, "text_retriever"))

    def test_inactive_roi_telemetry_is_stable_zeroes(self):
        model = aspect_model.MultimodalACSAModel(
            use_lora=False, modalities="text,patch", text_encoder_mode="embedding"
        )

        self.assertEqual(
            model.get_roi_crop_telemetry(),
            {
                "image_references": 0,
                "filename_matches": 0,
                "filename_unmatched": 0,
                "images_with_boxes": 0,
                "boxes_supplied": 0,
                "boxes_seen": 0,
                "valid_crops": 0,
                "dropped_boxes": 0,
                "filename_match_rate": 0.0,
                "valid_crop_rate": 0.0,
            },
        )
        self.assertIsNone(model.reset_roi_telemetry())


if __name__ == "__main__":
    unittest.main()
