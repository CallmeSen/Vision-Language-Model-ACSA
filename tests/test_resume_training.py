"""Tests for atomic mid-epoch checkpointing, interrupt handling, and resume on main."""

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
from torch.amp import GradScaler
from torch.utils.data import DataLoader, Dataset


_ORIGINALS = {}
_INSTALLED_STUBS = False


def _install_minimal_stubs_if_needed():
    global _INSTALLED_STUBS
    for mod_name in ("sklearn", "sklearn.metrics", "pandas"):
        if mod_name not in sys.modules:
            try:
                __import__(mod_name)
            except Exception:
                _ORIGINALS[mod_name] = None
                m = types.ModuleType(mod_name)
                m.__spec__ = importlib.machinery.ModuleSpec(mod_name, loader=None)
                sys.modules[mod_name] = m
                _INSTALLED_STUBS = True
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
            from transformers import AutoTokenizer, get_cosine_schedule_with_warmup  # noqa: F401
        except Exception:
            _ORIGINALS["transformers"] = None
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
            _INSTALLED_STUBS = True


def tearDownModule():
    if _INSTALLED_STUBS:
        for mod_name in list(_ORIGINALS) + ["src.metrics", "training"]:
            sys.modules.pop(mod_name, None)


_install_minimal_stubs_if_needed()

import training  # noqa: E402


class _TinyDataset(Dataset):
    def __init__(self, n=12):
        self.n = n

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        return {
            "comments": f"sample {idx}",
            "pixel_values": torch.full((1, 3, 2, 2), float(idx)),
            "aspect_labels": {0: idx % 4},
            "roi_data": [{"boxes": [], "labels": []}],
            "image_mask": torch.ones(1),
            "raw_images": [None],
        }


def _tiny_collate(batch):
    return {
        "comments": [b["comments"] for b in batch],
        "pixel_values": torch.stack([b["pixel_values"] for b in batch]),
        "aspect_labels": [b["aspect_labels"] for b in batch],
        "roi_data": [b["roi_data"] for b in batch],
        "image_mask": torch.stack([b["image_mask"] for b in batch]),
        "raw_images": [b["raw_images"] for b in batch],
    }


class _TinyModel(nn.Module):
    def __init__(self, interrupt_on_call=None):
        super().__init__()
        self.use_lora = False
        self.head = nn.Linear(1, 1)
        self.seen_comments = []
        self.interrupt_on_call = interrupt_on_call
        self.calls = 0

    def reset_roi_telemetry(self):
        pass

    def get_roi_crop_telemetry(self):
        return {
            "boxes_seen": 0,
            "valid_crops": 0,
            "dropped_boxes": 0,
        }

    def forward(self, input_ids, attention_mask, pixel_values, roi_data, aspect_labels, **kwargs):
        self.calls += 1
        if self.interrupt_on_call is not None and self.calls == self.interrupt_on_call:
            raise KeyboardInterrupt("simulated disconnect")
        val = pixel_values.mean(dim=(1, 2, 3, 4), keepdim=False).unsqueeze(-1)
        pred = self.head(val)
        loss = (pred - 1.0).pow(2).mean()
        return {"loss": loss, "ce_loss": loss}


class _TinyTokenizer:
    def __call__(self, comments, return_tensors, padding, truncation, max_length):
        bs = len(comments)
        return {
            "input_ids": torch.ones(bs, 4, dtype=torch.long),
            "attention_mask": torch.ones(bs, 4, dtype=torch.long),
        }


class ResumeTrainingTests(unittest.TestCase):
    def test_parse_args_supports_auto_resume_and_save_every_steps(self):
        with patch.object(sys, "argv", ["training.py"]):
            args = training.parse_args()
        self.assertFalse(args.auto_resume)
        self.assertEqual(args.save_every_steps, 50)

        with patch.object(
            sys, "argv", ["training.py", "--auto_resume", "--save_every_steps", "25"]
        ):
            args2 = training.parse_args()
        self.assertTrue(args2.auto_resume)
        self.assertEqual(args2.save_every_steps, 25)

    def test_atomic_checkpoint_save_and_validation(self):
        model = _TinyModel()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0)
        scaler = GradScaler("cuda", enabled=False)
        gen = torch.Generator().manual_seed(42)

        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "last_checkpoint.pt"
            self.assertFalse(training.is_valid_checkpoint_pair(ckpt))

            training.save_checkpoint(
                model=model,
                optimizer=opt,
                scheduler=sched,
                epoch=2,
                best_f1=0.68,
                path=str(ckpt),
                loss_config={"type": "focal", "gamma": 1.0, "alpha": None, "aux_loss_weight": 0.1},
                modality_config={"enabled": ("text", "image", "patch", "roi"), "preset": "full"},
                text_encoder_mode="contextual",
                scaler=scaler,
                patience_counter=3,
                best_epoch_num=1,
                in_epoch=True,
                completed_steps=4,
                running_loss_sum=2.5,
                epoch_order=[3, 1, 0, 2],
                train_generator=gen,
            )

            self.assertTrue(training.is_valid_checkpoint_pair(ckpt))
            # No leftover .tmp files
            self.assertFalse(Path(f"{ckpt}.tmp").exists())
            safe_path = Path(str(ckpt).replace(".pt", "_model.safetensors"))
            self.assertFalse(Path(f"{safe_path}.tmp").exists())

            state = torch.load(ckpt, map_location="cpu", weights_only=False)
            self.assertEqual(state["epoch"], 2)
            self.assertTrue(state["in_epoch"])
            self.assertEqual(state["completed_steps"], 4)
            self.assertAlmostEqual(state["running_loss_sum"], 2.5)
            self.assertEqual(state["epoch_order"], [3, 1, 0, 2])
            self.assertEqual(state["patience_counter"], 3)
            self.assertEqual(state["best_epoch_num"], 1)
            self.assertIsNotNone(state["train_generator_state"])
            self.assertIsNotNone(state["rng_state"])

            # Removing safetensors invalidates the pair
            safe_path.unlink()
            self.assertFalse(training.is_valid_checkpoint_pair(ckpt))

    def test_periodic_save_and_keyboard_interrupt_mid_epoch_resume(self):
        ds = _TinyDataset(n=12)  # batch_size=2 -> 6 batches total
        gen = torch.Generator().manual_seed(99)
        epoch_order = torch.randperm(len(ds), generator=gen).tolist()

        # Run 1: periodic save every 2 batches, interrupted at batch 5 (after step 4 completed cleanly)
        model1 = _TinyModel(interrupt_on_call=5)
        opt1 = torch.optim.AdamW(model1.parameters(), lr=1e-2)
        sched1 = torch.optim.lr_scheduler.LambdaLR(opt1, lambda s: 1.0)
        scaler1 = GradScaler("cuda", enabled=False)
        saved_events = []

        loader1 = DataLoader(ds, batch_size=2, sampler=epoch_order, collate_fn=_tiny_collate)
        training.train_epoch(
            model=model1,
            dataloader=loader1,
            optimizer=opt1,
            scheduler=sched1,
            scaler=scaler1,
            tokenizer=_TinyTokenizer(),
            gradient_accumulation=2,
            device=torch.device("cpu"),
            amp_dtype=torch.float32,
            initial_step=0,
            initial_loss_sum=0.0,
            total_epoch_batches=6,
            save_every_steps=2,
            on_step_checkpoint=lambda completed_steps, running_loss_sum: saved_events.append(
                (completed_steps, running_loss_sum)
            ),
        )

        self.assertTrue(model1.last_epoch_interrupted)
        # Periodic saves at batch 2 and batch 4, plus interrupt save at last_stepped_batch=4
        self.assertGreaterEqual(len(saved_events), 2)
        resumed_steps, resumed_loss_sum = saved_events[-1]
        self.assertEqual(resumed_steps, 4)

        # Run 2: resume from step 4 -> only 2 remaining batches (4 samples) are processed!
        remaining_indices = epoch_order[resumed_steps * 2 :]
        self.assertEqual(len(remaining_indices), 4)
        loader2 = DataLoader(ds, batch_size=2, sampler=remaining_indices, collate_fn=_tiny_collate)

        model2 = _TinyModel()
        model2.load_state_dict(model1.state_dict())
        opt2 = torch.optim.AdamW(model2.parameters(), lr=1e-2)
        opt2.load_state_dict(opt1.state_dict())
        sched2 = torch.optim.lr_scheduler.LambdaLR(opt2, lambda s: 1.0)
        scaler2 = GradScaler("cuda", enabled=False)

        avg_loss = training.train_epoch(
            model=model2,
            dataloader=loader2,
            optimizer=opt2,
            scheduler=sched2,
            scaler=scaler2,
            tokenizer=_TinyTokenizer(),
            gradient_accumulation=2,
            device=torch.device("cpu"),
            amp_dtype=torch.float32,
            initial_step=resumed_steps,
            initial_loss_sum=resumed_loss_sum,
            total_epoch_batches=6,
            save_every_steps=2,
        )
        self.assertFalse(model2.last_epoch_interrupted)
        self.assertEqual(model2.calls, 2)  # Only remaining 2 batches!
        self.assertGreater(avg_loss, 0.0)

    def test_sigterm_interrupt_flag_stops_cleanly_and_saves(self):
        ds = _TinyDataset(n=8)  # 4 batches
        loader = DataLoader(ds, batch_size=2, shuffle=False, collate_fn=_tiny_collate)
        model = _TinyModel()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0)
        scaler = GradScaler("cuda", enabled=False)

        interrupt_flag = {"requested": False}
        saved = []

        orig_forward = model.forward

        def _forward_with_sigterm(*args, **kwargs):
            res = orig_forward(*args, **kwargs)
            if model.calls == 2:
                interrupt_flag["requested"] = True
            return res

        model.forward = _forward_with_sigterm
        training.train_epoch(
            model=model,
            dataloader=loader,
            optimizer=opt,
            scheduler=sched,
            scaler=scaler,
            tokenizer=_TinyTokenizer(),
            gradient_accumulation=2,
            device=torch.device("cpu"),
            amp_dtype=torch.float32,
            total_epoch_batches=4,
            save_every_steps=0,
            on_step_checkpoint=lambda completed_steps, running_loss_sum: saved.append(
                completed_steps
            ),
            interrupt_flag=interrupt_flag,
        )
        self.assertTrue(model.last_epoch_interrupted)
        self.assertEqual(model.calls, 2)
        self.assertEqual(saved, [2])


if __name__ == "__main__":
    unittest.main()
