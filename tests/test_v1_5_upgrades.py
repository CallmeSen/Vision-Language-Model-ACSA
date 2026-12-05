"""Comprehensive tests for v1.5-vision-reg upgrades."""

import importlib.machinery
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

_STUBBED = []


def _install_stubs_if_needed():
    for mod_name in ("sklearn", "sklearn.metrics", "pandas"):
        if mod_name not in sys.modules:
            try:
                __import__(mod_name)
            except Exception:
                m = types.ModuleType(mod_name)
                m.__spec__ = importlib.machinery.ModuleSpec(mod_name, loader=None)
                sys.modules[mod_name] = m
                _STUBBED.append(mod_name)
    if hasattr(sys.modules.get("sklearn.metrics"), "__spec__") and not hasattr(
        sys.modules["sklearn.metrics"], "f1_score"
    ):
        sm = sys.modules["sklearn.metrics"]
        sm.accuracy_score = lambda a, b: 1.0
        sm.confusion_matrix = lambda a, b, labels=None: np.zeros((4, 4), dtype=np.int64)
        sm.f1_score = lambda a, b, **k: 1.0
        sm.precision_score = lambda a, b, **k: 1.0
        sm.recall_score = lambda a, b, **k: 1.0
        sm.precision_recall_fscore_support = lambda a, b, **k: (
            np.zeros(4, dtype=np.float64),
            np.zeros(4, dtype=np.float64),
            np.zeros(4, dtype=np.float64),
            np.zeros(4, dtype=np.int64),
        )
        sys.modules["sklearn"].metrics = sm

    if "transformers" not in sys.modules:
        try:
            from transformers import AutoModel, AutoProcessor, AutoTokenizer  # noqa: F401
        except Exception:
            t = types.ModuleType("transformers")
            t.__spec__ = importlib.machinery.ModuleSpec("transformers", loader=None)
            t.AutoModel = types.SimpleNamespace(from_pretrained=None)
            t.AutoTokenizer = types.SimpleNamespace(from_pretrained=None)
            t.AutoProcessor = types.SimpleNamespace(from_pretrained=None)
            t.get_cosine_schedule_with_warmup = (
                lambda opt, num_warmup_steps, num_training_steps: torch.optim.lr_scheduler.LambdaLR(
                    opt, lambda s: 1.0
                )
            )
            sys.modules["transformers"] = t
            _STUBBED.append("transformers")


_install_stubs_if_needed()

import src.config as cfg  # noqa: E402
from src.aspect_model import ClassificationHead, MultimodalACSAModel  # noqa: E402
from src.attention import GatedFusion  # noqa: E402
from src.calibration import (  # noqa: E402
    _macro_f1_present_classes,
    apply_logit_calibration,
    fit_logit_calibration,
)
from src.data import _flip_roi_boxes_horizontally  # noqa: E402
from src.ema import ModelEMA  # noqa: E402
from src.losses import focal_cross_entropy  # noqa: E402
from src.projector_layer import MLPProjector, RoIProjector  # noqa: E402
from src.vit_encoder import ROI_CROP_SIZE, SigLIPEncoder  # noqa: E402
import training  # noqa: E402


def tearDownModule():
    for mod_name in _STUBBED + ["src.metrics", "training"]:
        sys.modules.pop(mod_name, None)


class _FakeVisionOut:
    def __init__(self, last_hidden_state, pooler_output):
        self.last_hidden_state = last_hidden_state
        self.pooler_output = pooler_output


class _FakeVisionModel(nn.Module):
    def __init__(self, hidden_size=32, num_patches=729, num_layers=4):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_patches = num_patches
        self.encoder = nn.Module()
        self.encoder.layers = nn.ModuleList(
            [nn.Linear(hidden_size, hidden_size) for _ in range(num_layers)]
        )
        self.post_layernorm = nn.LayerNorm(hidden_size)
        self.head = nn.Linear(hidden_size, hidden_size)
        self.stem = nn.Linear(3, hidden_size)
        self.calls = 0

    def forward(self, pixel_values):
        self.calls += 1
        N = pixel_values.size(0)
        mean_rgb = pixel_values.mean(dim=(2, 3))
        h = self.stem(mean_rgb).unsqueeze(1).expand(N, self.num_patches, self.hidden_size)
        for layer in self.encoder.layers:
            h = layer(h)
        h = self.post_layernorm(h)
        pooler = self.head(h.mean(dim=1))
        return _FakeVisionOut(h, pooler)


class _FakeSigLIP(nn.Module):
    def __init__(self, hidden_size=32, num_patches=729):
        super().__init__()
        self.config = types.SimpleNamespace(
            vision_config=types.SimpleNamespace(hidden_size=hidden_size, patch_size=14)
        )
        self.vision_model = _FakeVisionModel(hidden_size=hidden_size, num_patches=num_patches)


class _FakeProcessor:
    def __call__(self, images, return_tensors="pt"):
        return {
            "pixel_values": torch.ones(1, 3, ROI_CROP_SIZE, ROI_CROP_SIZE, dtype=torch.float32)
        }


class _FakeLLMOut:
    def __init__(self, last_hidden_state):
        self.last_hidden_state = last_hidden_state


class _FakeLLM(nn.Module):
    def __init__(self, hidden_size=2560):
        super().__init__()
        self.embed = nn.Embedding(64, hidden_size)
        self.proj = nn.Linear(hidden_size, hidden_size)

    def get_input_embeddings(self):
        return self.embed

    def forward(self, input_ids=None, inputs_embeds=None, attention_mask=None, position_ids=None, use_cache=False):
        x = self.embed(input_ids) if inputs_embeds is None else inputs_embeds
        return _FakeLLMOut(self.proj(x))


class _FakeTokenizer:
    pad_token = "<pad>"
    eos_token = "<eos>"


class V15UpgradesTests(unittest.TestCase):
    def test_v15_config_defaults(self):
        self.assertEqual(cfg.VIT_NAME, "google/siglip2-so400m-patch14-384")
        self.assertEqual(cfg.IMAGE_SIZE, 384)
        self.assertEqual(ROI_CROP_SIZE, 384)
        self.assertEqual(cfg.MAX_PATCH_TOKENS_PER_IMAGE, 36)
        self.assertEqual(cfg.VISION_UNFREEZE_LAYERS, 2)
        self.assertEqual(cfg.DROPOUT, 0.2)
        self.assertEqual(cfg.WEIGHT_DECAY, 0.05)
        self.assertEqual(cfg.LABEL_SMOOTHING, 0.05)
        self.assertEqual(cfg.IMG_ASPECT_LOSS_WEIGHT, 0.2)
        self.assertEqual(cfg.EMA_DECAY, 0.995)

    def test_siglip384_pooler_unfreeze_and_batched_roi_reuses_summaries(self):
        with (
            patch("transformers.AutoProcessor.from_pretrained", return_value=_FakeProcessor()),
            patch("transformers.AutoModel.from_pretrained", return_value=_FakeSigLIP(hidden_size=32)),
        ):
            enc = SigLIPEncoder(model_name="fake-siglip384", image_size=384, unfreeze_last_layers=2)

        self.assertEqual(enc.num_patches, 729)
        # Verify pooler_output used over patch[0]
        patches = torch.zeros(2, 729, 32)
        patches[:, 0, :] = -500.0
        pooler = torch.ones(2, 32) * 3.0
        self.assertTrue(torch.allclose(enc._extract_global_feature(_FakeVisionOut(patches, pooler)), pooler))

        # Verify sub-256 boxes scale from 512 space accurately
        self.assertEqual(enc._box_to_pixels([100.0, 50.0, 200.0, 150.0], 256, 256), (50, 25, 100, 75))

        # Verify batched ROI reuses img_summaries (1 vision call total for crops only!)
        pv = torch.ones(1, 2, 3, 384, 384)
        img_mask = torch.tensor([[1.0, 1.0]])
        summaries = torch.ones(1, 2, 32) * 9.0
        raw_img = Image.new("RGB", (640, 480), color="white")
        roi_data = [[{"boxes": [[10, 10, 200, 200]], "labels": ["public_area"]}, {"boxes": [[20, 20, 150, 150]], "labels": ["facilities"]}]]
        enc.model.vision_model.calls = 0
        roi_seq, roi_mask, roi_lbls = enc.encode_roi_batched(
            pv, roi_data, [[raw_img, raw_img]], image_mask=img_mask, img_summaries=summaries
        )
        self.assertEqual(enc.model.vision_model.calls, 1)
        self.assertTrue(torch.allclose(roi_seq[:, :, 0, :], summaries))
        self.assertEqual(roi_lbls[0, 0, 1].item(), 1)  # public_area
        self.assertEqual(roi_lbls[0, 1, 1].item(), 0)  # facilities

    def test_siglip_forward_handles_mixed_fp32_patches_and_bf16_pooler(self):
        class _MixedDtypeVision(nn.Module):
            def forward(self, x):
                n = x.size(0)
                return _FakeVisionOut(
                    last_hidden_state=torch.ones(n, 729, 32, dtype=torch.float32),
                    pooler_output=torch.ones(n, 32, dtype=torch.bfloat16),
                )

        backbone = _FakeSigLIP(hidden_size=32)
        backbone.vision_model = _MixedDtypeVision()
        with (
            patch("transformers.AutoProcessor.from_pretrained", return_value=_FakeProcessor()),
            patch("transformers.AutoModel.from_pretrained", return_value=backbone),
        ):
            enc = SigLIPEncoder(model_name="fake-siglip384", image_size=384, unfreeze_last_layers=0)

        patches, summaries = enc(torch.ones(1, 2, 3, 384, 384), image_mask=torch.tensor([[1.0, 0.0]]))
        self.assertEqual(patches.dtype, torch.float32)
        self.assertEqual(summaries.dtype, torch.bfloat16)

    def test_horizontal_flip_mirrors_roi_boxes_accurately(self):
        boxes_512 = [[100.0, 20.0, 220.0, 80.0]]
        self.assertEqual(_flip_roi_boxes_horizontally(boxes_512), [[292.0, 20.0, 412.0, 80.0]])
        boxes_norm = [[0.1, 0.2, 0.4, 0.8]]
        flipped = _flip_roi_boxes_horizontally(boxes_norm)[0]
        self.assertAlmostEqual(flipped[0], 0.6, places=5)
        self.assertAlmostEqual(flipped[2], 0.9, places=5)

    def test_dropout_label_smoothing_and_ema(self):
        # Verify Dropout layers exist
        head = ClassificationHead(d_h=32, dropout=0.2)
        fusion = GatedFusion(d_h=32, dropout=0.2)
        proj = MLPProjector(d_v=16, d_h=32, dropout=0.2)
        roi_proj = RoIProjector(d_v=16, d_h=32, dropout=0.2)
        for mod in (head, fusion, proj, roi_proj):
            self.assertTrue(any(isinstance(m, nn.Dropout) for m in mod.modules()))

        # Label-smoothed focal loss
        logits = torch.randn(8, 4, requires_grad=True)
        targets = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3])
        loss = focal_cross_entropy(logits, targets, gamma=1.0, alpha=[0.2, 2.0, 1.3, 0.3], label_smoothing=0.05)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertIsNotNone(logits.grad)

        # EMA shadow swap & restore + state_dict round-trip
        lin = nn.Linear(4, 2)
        with torch.no_grad():
            lin.weight.fill_(1.0)
        ema = ModelEMA(lin, decay=0.9)
        with torch.no_grad():
            lin.weight.fill_(3.0)
        ema.update(lin)
        with ema.apply_shadow(lin):
            self.assertLess(lin.weight.mean().item(), 3.0)
            self.assertGreater(lin.weight.mean().item(), 1.0)
        self.assertAlmostEqual(lin.weight.mean().item(), 3.0, places=5)

        state = ema.state_dict()
        ema2 = ModelEMA(lin, decay=0.5)
        ema2.load_state_dict(state)
        self.assertEqual(ema2.num_updates, 1)
        self.assertTrue(torch.allclose(ema2.shadow["weight"], ema.shadow["weight"]))

    def test_dev_logit_calibration_boosts_imbalanced_macro_f1(self):
        rng = np.random.default_rng(123)
        N = 200
        targets = rng.choice([0, 1, 2, 3], size=(N, 6), p=[0.65, 0.08, 0.07, 0.20])
        logits = rng.normal(0, 0.4, size=(N, 6, 4)).astype(np.float32)
        for i in range(N):
            for a in range(6):
                logits[i, a, targets[i, a]] += 1.2
        logits[:, :, 0] += 1.1

        raw_f1 = np.mean([_macro_f1_present_classes(targets[:, a], logits[:, a].argmax(-1)) for a in range(6)])
        bias = fit_logit_calibration(logits, targets)
        cal_logits = apply_logit_calibration(logits, bias)
        cal_f1 = np.mean([_macro_f1_present_classes(targets[:, a], cal_logits[:, a].argmax(-1)) for a in range(6)])
        self.assertGreater(cal_f1, raw_f1 + 0.05)

    def test_end_to_end_v15_model_img_aspect_loss_and_checkpoint_roundtrip(self):
        def _fake_auto(name, *args, **kwargs):
            if "siglip" in str(name):
                return _FakeSigLIP(hidden_size=32, num_patches=729)
            return _FakeLLM(hidden_size=32)

        with (
            patch("src.aspect_model.LLM_HIDDEN", 32),
            patch("src.aspect_model.VIT_HIDDEN", 32),
            patch("src.aspect_model.AutoModel.from_pretrained", side_effect=_fake_auto),
            patch("transformers.AutoModel.from_pretrained", side_effect=_fake_auto),
            patch("src.aspect_model.AutoTokenizer.from_pretrained", return_value=_FakeTokenizer()),
            patch("transformers.AutoProcessor.from_pretrained", return_value=_FakeProcessor()),
        ):
            model = MultimodalACSAModel(
                llm_name="fake-llm",
                vit_name="fake-siglip384",
                use_lora=False,
                device="cpu",
                dtype=torch.float32,
                loss_config={
                    "type": "focal",
                    "gamma": 1.0,
                    "alpha": [0.2, 2.0, 1.3, 0.3],
                    "label_smoothing": 0.05,
                    "aux_loss_weight": 0.1,
                    "img_aspect_loss_weight": 0.2,
                },
                vision_unfreeze_layers=2,
                dropout=0.2,
            )

        raw_img = Image.new("RGB", (640, 480), color="gray")
        out = model(
            input_ids=torch.randint(1, 20, (2, 6)),
            attention_mask=torch.ones(2, 6, dtype=torch.long),
            pixel_values=torch.randn(2, 2, 3, 384, 384),
            roi_data=[
                [{"boxes": [[20, 20, 200, 200]], "labels": ["public_area"]}, {"boxes": [], "labels": []}],
                [{"boxes": [[10, 10, 150, 150]], "labels": ["facilities"]}, {"boxes": [], "labels": []}],
            ],
            aspect_labels=[{0: 3, 1: 2}, {2: 1, 4: 3}],
            image_mask=torch.tensor([[1.0, 0.0], [1.0, 0.0]]),
            raw_images=[[raw_img, None], [raw_img, None]],
            image_aspect_labels=torch.tensor(
                [[[1, 1, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0]], [[0, 0, 1, 0, 1, 0], [0, 0, 0, 0, 0, 0]]],
                dtype=torch.float32,
            ),
            image_aspect_valid=torch.tensor([[1.0, 0.0], [1.0, 0.0]]),
        )
        self.assertGreater(out["img_aspect_loss"].item(), 0.0)
        out["loss"].backward()
        self.assertIsNotNone(model.img_aspect_head[2].weight.grad)
        self.assertIsNotNone(model.siglip.model.vision_model.encoder.layers[-1].weight.grad)
        self.assertIsNone(model.siglip.model.vision_model.encoder.layers[0].weight.grad)

        # Save + load round-trip including img_aspect_head & unfrozen siglip weights
        opt = training.build_optimizer(model, lr_lora=2e-5, lr_other=3e-5, weight_decay=0.05, lr_vision=1e-5)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0)
        ema = ModelEMA(model, decay=0.995)
        ema.update(model)

        with tempfile.TemporaryDirectory() as td:
            ckpt = str(Path(td) / "best_checkpoint.pt")
            with torch.no_grad():
                model.img_aspect_head[2].weight.fill_(0.33)
                model.siglip.model.vision_model.encoder.layers[-1].weight.fill_(0.77)
            training.save_checkpoint(
                model=model,
                optimizer=opt,
                scheduler=sched,
                epoch=4,
                best_f1=0.80,
                path=ckpt,
                loss_config=model.loss_config,
                modality_config=model.modality_config,
                text_encoder_mode="contextual",
                ema_state_dict=ema.state_dict(),
                calibration_bias=[[0.1, -0.1, 0.0, 0.0]] * 6,
            )
            with (
                patch("src.aspect_model.LLM_HIDDEN", 32),
                patch("src.aspect_model.VIT_HIDDEN", 32),
                patch("src.aspect_model.AutoModel.from_pretrained", side_effect=_fake_auto),
                patch("transformers.AutoModel.from_pretrained", side_effect=_fake_auto),
                patch("src.aspect_model.AutoTokenizer.from_pretrained", return_value=_FakeTokenizer()),
                patch("transformers.AutoProcessor.from_pretrained", return_value=_FakeProcessor()),
            ):
                model2 = MultimodalACSAModel(
                    llm_name="fake-llm",
                    vit_name="fake-siglip384",
                    use_lora=False,
                    device="cpu",
                    dtype=torch.float32,
                    vision_unfreeze_layers=2,
                )
            training.load_model_weights(model2, ckpt, device="cpu")
            self.assertTrue(torch.allclose(model2.img_aspect_head[2].weight, model.img_aspect_head[2].weight))
            self.assertTrue(
                torch.allclose(
                    model2.siglip.model.vision_model.encoder.layers[-1].weight,
                    model.siglip.model.vision_model.encoder.layers[-1].weight,
                )
            )


if __name__ == "__main__":
    unittest.main()
