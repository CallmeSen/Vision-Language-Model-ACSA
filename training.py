import os
import gc
import json
import math
import argparse
import random
import signal
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.amp import GradScaler
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup
from tqdm import tqdm
from src.metrics import (
    METRIC_CONFIG,
    SENTIMENT_LABELS,
    SELECTION_METRIC,
    checkpoint_selection_score,
    compute_multiaspect_metrics,
    reshape_sample_major,
)

from src.config import (
    LLM_NAME, VIT_NAME,
    ASPECT_LABELS, NUM_ASPECTS,
    BATCH_SIZE, GRADIENT_ACCUMULATION, MAX_EPOCHS, EARLY_STOPPING_PATIENCE,
    LR_LORA, LR_OTHER, WEIGHT_DECAY, WARMUP_RATIO,
    DATA_DIR, OUTPUT_DIR,
    MAX_TEXT_LEN,
    LOSS_TYPE, FOCAL_GAMMA, FOCAL_ALPHA, AUX_LOSS_WEIGHT,
)
from src.losses import compute_auto_alpha, focal_cross_entropy, validate_alpha
from src.modalities import modality_configs_match, resolve_modality_config
from src.aspect_model import MultimodalACSAModel
from src.calibration import apply_logit_calibration, fit_logit_calibration
from src.data import MultimodalSentimentDataset, collate_fn
from src.ema import ModelEMA


def ensure_base_models_cached():
    """
    Download và cache base models 1 lần duy nhất.
    Gọi trước khi bắt đầu training để tránh download lại nhiều lần.
    """
    from huggingface_hub import snapshot_download
    import warnings
    warnings.filterwarnings("ignore", category=FutureWarning)

    print("Ensuring base models are cached...")

    print(f"  Caching LLM: {LLM_NAME}")
    snapshot_download(LLM_NAME, local_files_only=False)

    print(f"  Caching SigLIP: {VIT_NAME}")
    snapshot_download(VIT_NAME, local_files_only=False)

    print("All base models cached successfully.")


def parse_args():
    parser = argparse.ArgumentParser(description="Train MultimodalSentimentModel multi-aspect model")
    parser.add_argument("--data_dir", type=str, default=DATA_DIR)
    parser.add_argument("--output_dir", type=str, default=OUTPUT_DIR)
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE)
    parser.add_argument("--gradient_accumulation", type=int, default=GRADIENT_ACCUMULATION)
    parser.add_argument("--max_epochs", type=int, default=MAX_EPOCHS)
    parser.add_argument("--early_stopping_patience", type=int, default=EARLY_STOPPING_PATIENCE)
    parser.add_argument("--lr_lora", type=float, default=LR_LORA)
    parser.add_argument("--lr_other", type=float, default=LR_OTHER)
    parser.add_argument("--lr_vision", type=float, default=1e-5)
    parser.add_argument("--weight_decay", type=float, default=WEIGHT_DECAY)
    parser.add_argument("--warmup_ratio", type=float, default=WARMUP_RATIO)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--use_lora", action="store_true", default=True)
    parser.add_argument("--no_lora", dest="use_lora", action="store_false")
    parser.add_argument("--vision_unfreeze_layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--ema_decay", type=float, default=0.995)
    parser.add_argument("--no_augment", action="store_true", default=False)
    parser.add_argument("--calibrate", action="store_true", default=True)
    parser.add_argument("--no_calibrate", dest="calibrate", action="store_false")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume from")
    parser.add_argument(
        "--auto_resume",
        action="store_true",
        default=False,
        help="Automatically resume from <output_dir>/last_checkpoint.pt if a valid checkpoint exists.",
    )
    parser.add_argument(
        "--save_every_steps",
        type=int,
        default=50,
        help="Save an atomic mid-epoch checkpoint every N batches (0 disables periodic mid-epoch saves; interrupt save stays active).",
    )
    parser.add_argument("--test_only", action="store_true", help="Skip training and only run test evaluation")
    parser.add_argument(
        "--text_encoder_mode",
        choices=("embedding", "contextual"),
        default=None,
        help="Use static token embeddings or contextual Qwen token states; defaults to the checkpoint mode in test-only mode and contextual otherwise.",
    )
    parser.add_argument("--loss_type", choices=["ce", "focal"], default=LOSS_TYPE)
    parser.add_argument("--focal_gamma", type=float, default=FOCAL_GAMMA)
    parser.add_argument("--focal_alpha", type=str, default=FOCAL_ALPHA)
    parser.add_argument("--label_smoothing", type=float, default=0.05)
    parser.add_argument("--aux_loss_weight", type=float, default=AUX_LOSS_WEIGHT)
    parser.add_argument("--img_aspect_loss_weight", type=float, default=0.2)
    parser.add_argument("--allow_legacy_resume", action="store_true")
    parser.add_argument(
        "--gradient_checkpointing",
        action="store_true",
        help="Enable gradient checkpointing on the LLM backbone to reduce VRAM usage (recommended on T4/L4 GPUs).",
    )
    parser.add_argument(
        "--modalities",
        type=str,
        default="full",
        help="Approved modality preset: text,patch; text,image,patch; text,roi; image,patch,roi; or full.",
    )
    return parser.parse_args()


def resolve_amp_dtype(device: torch.device) -> torch.dtype:
    """Select bfloat16 on Ampere+ GPUs (L4/A100/H100), float16 on Turing (T4), float32 on CPU."""
    if device.type != "cuda":
        return torch.float32
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def count_expanded_sentiment_targets(aspect_labels):
    """Count sentiment labels after expanding sparse labels across all aspect slots."""
    class_counts = [0, 0, 0, 0]
    for labels in aspect_labels:
        for aspect_idx in range(NUM_ASPECTS):
            class_counts[labels.get(aspect_idx, 0)] += 1
    return class_counts


def resolve_loss_config(dataset, args):
    """Resolve and validate the training loss configuration from the train split."""
    if args.focal_gamma < 0:
        raise ValueError("focal_gamma must be non-negative")
    if args.aux_loss_weight < 0:
        raise ValueError("aux_loss_weight must be non-negative")

    class_counts = count_expanded_sentiment_targets(
        dataset._get_aspect_label(sample) for sample in dataset.samples
    )
    if args.focal_alpha == "auto":
        alpha = compute_auto_alpha(class_counts)
    elif args.focal_alpha == "none":
        alpha = None
    else:
        alpha = validate_alpha([float(value) for value in args.focal_alpha.split(",")])

    if alpha is not None:
        alpha = alpha.tolist() if hasattr(alpha, "tolist") else list(alpha)

    config = {
        "type": args.loss_type,
        "gamma": args.focal_gamma,
        "alpha": alpha,
        "class_counts": class_counts,
        "aux_loss_weight": args.aux_loss_weight,
    }
    if hasattr(args, "label_smoothing"):
        config["label_smoothing"] = float(args.label_smoothing)
    if hasattr(args, "img_aspect_loss_weight"):
        config["img_aspect_loss_weight"] = float(args.img_aspect_loss_weight)
    return config


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(False)


def seed_worker(worker_id: int):
    worker_seed = torch.initial_seed() % 2**32
    random.seed(worker_seed)
    np.random.seed(worker_seed)


ROI_TELEMETRY_FIELDS = (
    "image_references",
    "filename_matches",
    "filename_unmatched",
    "images_with_boxes",
    "boxes_supplied",
    "boxes_seen",
    "valid_crops",
    "dropped_boxes",
)


def zero_roi_telemetry() -> dict:
    """Return a stable empty ROI telemetry payload."""
    return {field: 0 for field in ROI_TELEMETRY_FIELDS}


def get_dataset_roi_coverage(dataloader: DataLoader) -> dict:
    """Read optional dataset ROI coverage without breaking legacy mocked loaders."""
    dataset = getattr(dataloader, "dataset", None)
    get_coverage = getattr(dataset, "get_roi_coverage", None)
    if not callable(get_coverage):
        return zero_roi_telemetry()
    return get_coverage()


def merge_roi_telemetry(dataset_telemetry: dict, crop_telemetry: dict) -> dict:
    """Combine dataset/crop counters and derive coverage rates safely."""
    dataset_telemetry = dataset_telemetry or {}
    crop_telemetry = crop_telemetry or {}
    fields = {
        "image_references",
        "filename_matches",
        "filename_unmatched",
        "images_with_boxes",
        "boxes_supplied",
        "boxes_seen",
        "valid_crops",
        "dropped_boxes",
    }
    fields.update(
        key for telemetry in (dataset_telemetry, crop_telemetry)
        for key, value in telemetry.items()
        if isinstance(value, int) and not isinstance(value, bool)
    )
    merged = {
        field: int(dataset_telemetry.get(field, 0)) + int(crop_telemetry.get(field, 0))
        for field in fields
    }
    merged["filename_match_rate"] = (
        merged["filename_matches"] / merged["image_references"]
        if merged["image_references"] else 0.0
    )
    merged["valid_crop_rate"] = (
        merged["valid_crops"] / merged["boxes_seen"]
        if merged["boxes_seen"] else 0.0
    )
    return merged


def build_result_metadata(loss_config, roi_coverage, modality_config) -> dict:
    """Build the common serializable metadata payload for result files."""
    return {
        "loss_config": loss_config,
        "roi_coverage": roi_coverage,
        "modality_config": modality_config,
        "metric_config": METRIC_CONFIG,
    }


def checkpoint_config_matches(checkpoint_config, current_config) -> bool:
    """Compare serialized checkpoint modality metadata with the requested run."""
    return modality_configs_match(checkpoint_config, current_config)


def loss_configs_match_for_resume(checkpoint_config, current_config) -> bool:
    """Compare loss settings that affect resumed optimization."""
    fields = ("type", "gamma", "alpha", "aux_loss_weight", "label_smoothing", "img_aspect_loss_weight")
    return all(checkpoint_config.get(field) == current_config.get(field) for field in fields)


def print_roi_coverage(split_name: str, coverage: dict):
    """Print concise split-level ROI coverage telemetry."""
    print(
        f"{split_name} ROI coverage: "
        f"matches={coverage['filename_matches']}/{coverage['image_references']} "
        f"({coverage['filename_match_rate']:.1%}), "
        f"crops={coverage['valid_crops']}/{coverage['boxes_seen']} "
        f"({coverage['valid_crop_rate']:.1%})"
    )


def load_tokenizer():
    """Load tokenizer."""
    tokenizer = AutoTokenizer.from_pretrained(LLM_NAME, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def _is_no_decay_param(name: str, param: torch.Tensor) -> bool:
    return (
        param.ndim <= 1
        or name.endswith(".bias")
        or "norm" in name.lower()
        or "embed" in name.lower()
    )


def build_optimizer(
    model,
    lr_lora: float,
    lr_other: float,
    weight_decay: float,
    lr_vision: float = 1e-5,
):
    """Build optimizer with separate param groups for task heads, LoRA, and unfrozen vision layers."""
    lora_params = []
    other_decay = []
    other_no_decay = []
    vision_decay = []
    vision_no_decay = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "lora_A" in name or "lora_B" in name:
            lora_params.append(param)
        elif name.startswith("siglip."):
            if _is_no_decay_param(name, param):
                vision_no_decay.append(param)
            else:
                vision_decay.append(param)
        else:
            if _is_no_decay_param(name, param):
                other_no_decay.append(param)
            else:
                other_decay.append(param)

    param_groups = []
    if other_decay:
        param_groups.append({"params": other_decay, "lr": lr_other, "weight_decay": weight_decay})
    if other_no_decay:
        param_groups.append({"params": other_no_decay, "lr": lr_other, "weight_decay": 0.0})
    if lora_params:
        param_groups.append({"params": lora_params, "lr": lr_lora, "weight_decay": 0.0})
    if vision_decay:
        param_groups.append({"params": vision_decay, "lr": lr_vision, "weight_decay": min(0.01, weight_decay)})
    if vision_no_decay:
        param_groups.append({"params": vision_no_decay, "lr": lr_vision, "weight_decay": 0.0})

    return torch.optim.AdamW(param_groups)


def build_scheduler(optimizer, num_training_steps: int, warmup_ratio: float):
    """Build linear warmup + cosine decay scheduler."""
    warmup_steps = int(num_training_steps * warmup_ratio)
    return get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=num_training_steps,
    )


def train_epoch(
    model: MultimodalACSAModel,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler,
    scaler: GradScaler,
    tokenizer,
    gradient_accumulation: int,
    device: torch.device,
    amp_dtype: torch.dtype = None,
    initial_step: int = 0,
    initial_loss_sum: float = 0.0,
    total_epoch_batches: int = None,
    save_every_steps: int = 0,
    on_step_checkpoint=None,
    interrupt_flag: dict = None,
    ema: ModelEMA = None,
) -> float:
    """Train for one epoch (supports mid-epoch resume, periodic saves, and clean interrupt handling)."""
    if amp_dtype is None:
        amp_dtype = resolve_amp_dtype(device)
    model.train()
    model.reset_roi_telemetry()
    model.last_epoch_interrupted = False
    dataset_telemetry = get_dataset_roi_coverage(dataloader)
    total_loss = float(initial_loss_sum)
    num_batches = int(initial_step)
    last_stepped_batch = int(initial_step)
    last_stepped_loss_sum = float(initial_loss_sum)
    last_saved_step = int(initial_step)
    expected_total = (
        int(total_epoch_batches)
        if total_epoch_batches is not None
        else int(initial_step) + len(dataloader)
    )
    optimizer.zero_grad()

    if len(dataloader) == 0:
        model.last_roi_coverage = merge_roi_telemetry(
            dataset_telemetry, model.get_roi_crop_telemetry()
        )
        return total_loss / max(num_batches, 1)

    pbar = tqdm(
        dataloader,
        desc="Training",
        initial=initial_step,
        total=expected_total,
    )
    interrupted = False
    try:
        for local_step, batch in enumerate(pbar):
            global_step = initial_step + local_step
            comments = batch["comments"]
            pixel_values = batch["pixel_values"].to(device)
            aspect_labels = batch["aspect_labels"]

            encodings = tokenizer(
                comments,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=MAX_TEXT_LEN,
            )
            input_ids = encodings["input_ids"].to(device)
            attention_mask = encodings["attention_mask"].to(device)
            roi_data = batch["roi_data"]

            with torch.amp.autocast(
                device_type=device.type,
                dtype=amp_dtype,
                enabled=device.type == "cuda",
            ):
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    pixel_values=pixel_values,
                    roi_data=roi_data,
                    aspect_labels=aspect_labels,
                    image_mask=batch.get("image_mask"),
                    raw_images=batch.get("raw_images"),
                    image_aspect_labels=batch.get("image_aspect_labels"),
                    image_aspect_valid=batch.get("image_aspect_valid"),
                )
                loss = outputs["loss"] / gradient_accumulation

            scaler.scale(loss).backward()
            total_loss += loss.item() * gradient_accumulation
            num_batches = global_step + 1

            stepped = False
            if num_batches % gradient_accumulation == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad()
                if ema is not None:
                    ema.update(model)
                last_stepped_batch = num_batches
                last_stepped_loss_sum = total_loss
                stepped = True

            pbar.set_postfix({"loss": f"{total_loss / max(num_batches, 1):.4f}"})

            if interrupt_flag is not None and interrupt_flag.get("requested"):
                if not stepped:
                    optimizer.zero_grad()
                interrupted = True
                break

            if (
                stepped
                and save_every_steps > 0
                and on_step_checkpoint is not None
                and (last_stepped_batch - last_saved_step) >= save_every_steps
                and last_stepped_batch < expected_total
            ):
                on_step_checkpoint(
                    completed_steps=last_stepped_batch,
                    running_loss_sum=last_stepped_loss_sum,
                )
                last_saved_step = last_stepped_batch
    except KeyboardInterrupt:
        print("\n[Interrupt] KeyboardInterrupt received — saving mid-epoch checkpoint...")
        optimizer.zero_grad()
        interrupted = True

    if interrupted:
        model.last_epoch_interrupted = True
        if on_step_checkpoint is not None:
            on_step_checkpoint(
                completed_steps=last_stepped_batch,
                running_loss_sum=last_stepped_loss_sum,
            )
        model.last_roi_coverage = merge_roi_telemetry(
            dataset_telemetry, model.get_roi_crop_telemetry()
        )
        return last_stepped_loss_sum / max(last_stepped_batch, 1)

    if num_batches % gradient_accumulation != 0:
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad()
        if ema is not None:
            ema.update(model)

    model.last_roi_coverage = merge_roi_telemetry(
        dataset_telemetry, model.get_roi_crop_telemetry()
    )
    return total_loss / max(num_batches, 1)


def eval_epoch(
    model: MultimodalACSAModel,
    dataloader: DataLoader,
    tokenizer,
    device: torch.device,
    amp_dtype: torch.dtype = None,
    return_logits: bool = False,
) -> dict:
    """Evaluate the model on a dev/test set with overall and per-aspect metrics."""
    if amp_dtype is None:
        amp_dtype = resolve_amp_dtype(device)
    model.eval()
    model.reset_roi_telemetry()
    dataset_telemetry = get_dataset_roi_coverage(dataloader)
    all_logits = []
    all_targets = []
    total_loss = 0.0
    num_batches = 0

    with torch.no_grad():
        pbar = tqdm(dataloader, desc="Evaluating")
        for batch in pbar:
            comments = batch["comments"]
            pixel_values = batch["pixel_values"].to(device)
            B = pixel_values.shape[0]
            aspect_labels = batch["aspect_labels"]

            encodings = tokenizer(
                comments,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=MAX_TEXT_LEN,
            )
            input_ids = encodings["input_ids"].to(device)
            attention_mask = encodings["attention_mask"].to(device)
            roi_data = batch["roi_data"]

            with torch.amp.autocast(
                device_type=device.type,
                dtype=amp_dtype,
                enabled=device.type == "cuda",
            ):
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    pixel_values=pixel_values,
                    roi_data=roi_data,
                    aspect_labels=aspect_labels,
                    image_mask=batch.get("image_mask"),
                    raw_images=batch.get("raw_images"),
                )

            total_loss += outputs["ce_loss"].item()
            logits_view, targets_view = reshape_sample_major(
                outputs["logits"], outputs["targets"], B
            )
            all_logits.append(logits_view.float().cpu().numpy())
            all_targets.append(targets_view.cpu().numpy())
            num_batches += 1

    avg_loss = total_loss / max(num_batches, 1)
    logits_np = np.concatenate(all_logits, axis=0)
    targets_np = np.concatenate(all_targets, axis=0)

    metrics = compute_multiaspect_metrics(logits_np.argmax(axis=-1), targets_np)
    res = {
        "loss": avg_loss,
        **metrics,
        "roi_coverage": merge_roi_telemetry(
            dataset_telemetry, model.get_roi_crop_telemetry()
        ),
    }
    if return_logits:
        res["raw_logits"] = logits_np
        res["raw_targets"] = targets_np
    return res


def test_epoch(
    model: MultimodalACSAModel,
    dataloader: DataLoader,
    tokenizer,
    device: torch.device,
    amp_dtype: torch.dtype = None,
    calibration_bias=None,
) -> dict:
    """Evaluate on test set, reporting raw metrics and optional dev-calibrated metrics."""
    if amp_dtype is None:
        amp_dtype = resolve_amp_dtype(device)
    model.eval()
    model.reset_roi_telemetry()
    dataset_telemetry = get_dataset_roi_coverage(dataloader)
    all_logits = []
    all_targets = []
    all_comments = []
    all_image_names = []
    total_loss = 0.0
    num_batches = 0

    with torch.no_grad():
        pbar = tqdm(dataloader, desc="Test Evaluation")
        for batch in pbar:
            comments = batch["comments"]
            pixel_values = batch["pixel_values"].to(device)
            B = pixel_values.shape[0]
            aspect_labels = batch["aspect_labels"]
            image_names_batch = batch.get("image_names", [[] for _ in comments])

            encodings = tokenizer(
                comments,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=MAX_TEXT_LEN,
            )
            input_ids = encodings["input_ids"].to(device)
            attention_mask = encodings["attention_mask"].to(device)
            roi_data = batch["roi_data"]

            with torch.amp.autocast(
                device_type=device.type,
                dtype=amp_dtype,
                enabled=device.type == "cuda",
            ):
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    pixel_values=pixel_values,
                    roi_data=roi_data,
                    aspect_labels=aspect_labels,
                    image_mask=batch.get("image_mask"),
                    raw_images=batch.get("raw_images"),
                )

            total_loss += outputs["ce_loss"].item()
            logits_view, targets_view = reshape_sample_major(
                outputs["logits"], outputs["targets"], B
            )
            all_logits.append(logits_view.float().cpu().numpy())
            all_targets.append(targets_view.cpu().numpy())
            all_comments.extend(comments)
            all_image_names.extend(image_names_batch)
            num_batches += 1

    avg_loss = total_loss / max(num_batches, 1)
    logits_np = np.concatenate(all_logits, axis=0)
    targets_np = np.concatenate(all_targets, axis=0)

    metrics = compute_multiaspect_metrics(logits_np.argmax(axis=-1), targets_np)
    effective_logits = (
        apply_logit_calibration(logits_np, calibration_bias)
        if calibration_bias is not None
        else logits_np
    )
    probs_all = torch.softmax(torch.from_numpy(effective_logits), dim=-1).numpy()

    all_sample_preds = []
    for idx in range(len(all_comments)):
        sample_preds = {}
        for asp_idx, aspect_name in enumerate(ASPECT_LABELS):
            pred_id = int(effective_logits[idx, asp_idx].argmax())
            prob = probs_all[idx, asp_idx]
            sample_preds[aspect_name] = {
                "prediction": SENTIMENT_LABELS[pred_id],
                "prediction_id": pred_id,
                "confidence": float(prob[pred_id]),
                "probabilities": {
                    SENTIMENT_LABELS[c]: float(prob[c]) for c in range(4)
                },
            }
        all_sample_preds.append({
            "comment": all_comments[idx],
            "image_names": all_image_names[idx],
            "predictions": sample_preds,
        })

    result = {
        "loss": avg_loss,
        **metrics,
        "per_sample_predictions": all_sample_preds,
        "roi_coverage": merge_roi_telemetry(
            dataset_telemetry, model.get_roi_crop_telemetry()
        ),
    }
    if calibration_bias is not None:
        cal_metrics = compute_multiaspect_metrics(
            effective_logits.argmax(axis=-1), targets_np
        )
        result["calibration_bias"] = calibration_bias
        result["calibrated"] = cal_metrics
        result["calibrated_mean_aspect_macro_f1"] = cal_metrics["mean_aspect_macro_f1"]
        result["calibrated_pooled_macro_f1"] = cal_metrics["pooled_macro_f1"]
    return result


def is_valid_checkpoint_pair(ckpt_path) -> bool:
    """Return True only when both the .pt state file and sibling _model.safetensors exist and are non-empty."""
    pt_path = Path(ckpt_path)
    safe_path = Path(str(pt_path).replace(".pt", "_model.safetensors"))
    return (
        pt_path.is_file()
        and pt_path.stat().st_size > 0
        and safe_path.is_file()
        and safe_path.stat().st_size > 0
    )


def _atomic_json_dump(data: dict, path: Path) -> None:
    tmp_path = Path(f"{path}.tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    os.replace(tmp_path, path)


def _capture_rng_state() -> dict:
    rng = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        rng["torch_cuda"] = torch.cuda.get_rng_state_all()
    return rng


def _restore_rng_state(rng: dict) -> None:
    if not isinstance(rng, dict):
        return
    if "python" in rng:
        random.setstate(rng["python"])
    if "numpy" in rng:
        np.random.set_state(rng["numpy"])
    if "torch_cpu" in rng:
        torch.set_rng_state(rng["torch_cpu"].cpu().to(torch.uint8))
    if "torch_cuda" in rng and torch.cuda.is_available():
        cuda_states = rng["torch_cuda"]
        if len(cuda_states) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(
                [s.cpu().to(torch.uint8) for s in cuda_states]
            )


def save_checkpoint(
    model: MultimodalACSAModel,
    optimizer: torch.optim.Optimizer,
    scheduler,
    epoch: int,
    best_f1: float,
    path: str,
    loss_config: dict,
    modality_config: dict,
    text_encoder_mode: str,
    scaler: GradScaler = None,
    patience_counter: int = 0,
    best_epoch_num: int = None,
    in_epoch: bool = False,
    completed_steps: int = 0,
    running_loss_sum: float = 0.0,
    epoch_order=None,
    train_generator: torch.Generator = None,
    rng_state: dict = None,
    ema_state_dict: dict = None,
    calibration_bias=None,
):
    """
    Atomically save full training state + model weights (safetensors first, then .pt)
    so interruptions mid-write never corrupt an existing checkpoint.
    """
    from safetensors.torch import save_file

    def _flatten_with_prefix(module_state, prefix):
        return {f"{prefix}.{k}": v.detach().cpu().contiguous() for k, v in module_state.items()}

    full_state = {}
    for attribute in (
        "mlp_projector",
        "roi_projector",
        "head",
        "aspect_queries",
        "text_retriever",
        "img_retriever",
        "patch_retriever",
        "roi_retriever",
        "gated_fusion",
        "img_sum_projector",
        "presence_head",
        "img_aspect_head",
    ):
        module = getattr(model, attribute, None)
        if module is not None:
            full_state.update(_flatten_with_prefix(module.state_dict(), attribute))
    if hasattr(model, "siglip"):
        for name, param in model.siglip.named_parameters():
            if param.requires_grad:
                full_state[f"vision.{name}"] = param.detach().cpu().contiguous()
    if getattr(model, "use_lora", True):
        from peft import get_peft_model_state_dict

        for k, v in get_peft_model_state_dict(model.llm).items():
            full_state[f"lora.{k}"] = v.detach().cpu().contiguous()

    safe_path = path.replace(".pt", "_model.safetensors")
    safe_tmp = f"{safe_path}.tmp"
    save_file(full_state, safe_tmp)
    os.replace(safe_tmp, safe_path)

    state = {
        "epoch": epoch,
        "best_f1": best_f1,
        "best_epoch_num": best_epoch_num,
        "patience_counter": int(patience_counter),
        "in_epoch": bool(in_epoch),
        "completed_steps": int(completed_steps),
        "running_loss_sum": float(running_loss_sum),
        "epoch_order": epoch_order,
        "vit_name": getattr(model, "vit_name", VIT_NAME),
        "image_size": getattr(getattr(model, "siglip", None), "image_size", None),
        "vision_unfreeze_layers": getattr(model, "vision_unfreeze_layers", 0),
        "dropout": getattr(model, "dropout", 0.2),
        "selection_metric": SELECTION_METRIC,
        "text_encoder_mode": text_encoder_mode,
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
        "ema_state_dict": ema_state_dict,
        "calibration_bias": calibration_bias,
        "train_generator_state": (
            train_generator.get_state() if train_generator is not None else None
        ),
        "rng_state": rng_state if rng_state is not None else _capture_rng_state(),
        "loss_config": loss_config,
        "modality_config": modality_config,
    }
    pt_tmp = f"{path}.tmp"
    torch.save(state, pt_tmp)
    os.replace(pt_tmp, path)


def load_model_weights(model: MultimodalACSAModel, ckpt_path: str, device: str = "cuda"):
    """Load LoRA, vision, and task-module weights from the checkpoint's sibling safetensors file."""
    from safetensors import safe_open

    safetensor_path = ckpt_path.replace(".pt", "_model.safetensors")
    if not os.path.exists(safetensor_path):
        raise FileNotFoundError(f"Model safetensors not found: {safetensor_path}")

    loaded_state = {}
    with safe_open(safetensor_path, framework="pt", device=device) as f:
        for key in f.keys():
            loaded_state[key] = f.get_tensor(key)

    def _extract_sub(state, prefix):
        pref = prefix + "."
        return {k[len(pref):]: v for k, v in state.items() if k.startswith(pref)}

    lora_state = _extract_sub(loaded_state, "lora")
    if lora_state:
        from peft import set_peft_model_state_dict

        set_peft_model_state_dict(model.llm, lora_state, adapter_name="default")

    for attribute in (
        "mlp_projector",
        "roi_projector",
        "head",
        "aspect_queries",
        "text_retriever",
        "img_retriever",
        "patch_retriever",
        "roi_retriever",
        "gated_fusion",
        "img_sum_projector",
        "presence_head",
        "img_aspect_head",
    ):
        module = getattr(model, attribute, None)
        state = _extract_sub(loaded_state, attribute)
        if module is not None and state:
            module.load_state_dict(state, strict=False)

    vision_state = _extract_sub(loaded_state, "vision")
    if vision_state and hasattr(model, "siglip"):
        model.siglip.load_state_dict(vision_state, strict=False)


def train(args, tokenizer, device: torch.device, output_dir: Path):
    """Train using dev mean-aspect macro-F1 for checkpoint selection."""
    print(f"\n{'='*60}")
    print(f"Training MultimodalACSAModel (all {NUM_ASPECTS} aspects, encode-once, aspect-loop)")
    print(f"{'='*60}")
    args.text_encoder_mode = args.text_encoder_mode or "contextual"
    modality_config = resolve_modality_config(args.modalities)
    print(f"Modalities: {modality_config['preset']}")
    print(f"Text encoder: {args.text_encoder_mode}")

    train_dataset = MultimodalSentimentDataset(
        split="train",
        data_dir=args.data_dir,
        load_roi="roi" in modality_config["enabled"],
        augment=not getattr(args, "no_augment", False),
    )
    dev_dataset = MultimodalSentimentDataset(
        split="dev",
        data_dir=args.data_dir,
        load_roi="roi" in modality_config["enabled"],
        augment=False,
    )

    loss_config = resolve_loss_config(train_dataset, args)

    train_generator = torch.Generator()
    train_generator.manual_seed(args.seed)
    loader_kwargs = {
        "num_workers": args.num_workers,
        "collate_fn": collate_fn,
        "worker_init_fn": seed_worker,
    }
    dev_loader = DataLoader(
        dev_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        **loader_kwargs,
    )

    amp_dtype = resolve_amp_dtype(device)
    print(f"AMP dtype: {amp_dtype}")

    print("Initializing model (downloading base models if needed)...")
    model = MultimodalACSAModel(
        use_lora=args.use_lora,
        dtype=amp_dtype,
        loss_config=loss_config,
        modalities=modality_config["enabled"],
        text_encoder_mode=args.text_encoder_mode,
        vision_unfreeze_layers=getattr(args, "vision_unfreeze_layers", 2),
        dropout=getattr(args, "dropout", 0.2),
    )
    if args.gradient_checkpointing:
        if hasattr(model.llm, "gradient_checkpointing_enable"):
            model.llm.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        if hasattr(model.llm, "enable_input_require_grads"):
            model.llm.enable_input_require_grads()
        print("Gradient checkpointing enabled on LLM backbone.")
    model.to(device)

    params = model.get_trainable_params()
    print(f"Trainable params: {params}")

    ema_decay = float(getattr(args, "ema_decay", 0.995))
    ema = ModelEMA(model, decay=ema_decay) if ema_decay > 0.0 else None
    if ema is not None:
        print(f"Weight EMA enabled: decay={ema_decay}")

    optimizer = build_optimizer(
        model,
        lr_lora=args.lr_lora,
        lr_other=args.lr_other,
        weight_decay=args.weight_decay,
        lr_vision=getattr(args, "lr_vision", 1e-5),
    )
    total_epoch_batches = math.ceil(len(train_dataset) / args.batch_size)
    num_training_steps = (total_epoch_batches // args.gradient_accumulation) * args.max_epochs
    scheduler = build_scheduler(optimizer, num_training_steps, args.warmup_ratio)
    scaler = GradScaler("cuda", enabled=(device.type == "cuda" and amp_dtype == torch.float16))

    start_epoch = 0
    best_f1 = -1.0
    best_calibration_bias = None
    best_calibrated_dev = None
    patience_counter = 0
    best_epoch_num = None
    resume_in_epoch = False
    resume_completed_steps = 0
    resume_running_loss_sum = 0.0
    resume_epoch_order = None

    resume_ckpt = None
    if args.resume:
        candidate = Path(args.resume)
        if candidate.is_dir():
            candidate = candidate / "last_checkpoint.pt"
        if candidate.exists():
            resume_ckpt = candidate
        else:
            print(f"Warning: --resume checkpoint not found at {candidate}; starting from scratch.")
    elif getattr(args, "auto_resume", False):
        candidate = output_dir / "last_checkpoint.pt"
        if is_valid_checkpoint_pair(candidate):
            resume_ckpt = candidate
        elif candidate.exists():
            print(
                f"Warning: incomplete checkpoint found at {candidate} (missing safetensors); "
                "starting from scratch."
            )

    if resume_ckpt is not None:
        if not is_valid_checkpoint_pair(resume_ckpt):
            raise FileNotFoundError(
                f"Incomplete checkpoint pair for {resume_ckpt}: ensure both .pt and _model.safetensors exist."
            )
        print(f"Resuming from checkpoint: {resume_ckpt}")
        state = torch.load(resume_ckpt, map_location=device, weights_only=False)
        checkpoint_selection_metric = state.get("selection_metric")
        if checkpoint_selection_metric != SELECTION_METRIC:
            raise ValueError(
                "Cannot resume a checkpoint selected with a different metric; "
                "start a fresh output directory."
            )
        checkpoint_text_encoder_mode = state.get(
            "text_encoder_mode", "embedding"
        )
        if checkpoint_text_encoder_mode != args.text_encoder_mode:
            raise ValueError(
                "Checkpoint text_encoder_mode does not match the requested "
                "mode; start a fresh output directory."
            )
        checkpoint_loss_config = state.get("loss_config")
        checkpoint_modality_config = state.get("modality_config")
        if checkpoint_loss_config is None or checkpoint_modality_config is None:
            if not args.allow_legacy_resume:
                raise ValueError(
                    "Checkpoint is missing loss_config or modality_config; "
                    "pass --allow_legacy_resume to override."
                )
        else:
            if not loss_configs_match_for_resume(checkpoint_loss_config, loss_config):
                raise ValueError("Checkpoint loss_config does not match current loss configuration.")
            if not checkpoint_config_matches(checkpoint_modality_config, modality_config):
                raise ValueError("Checkpoint modality_config does not match current modality configuration.")

        load_model_weights(model, str(resume_ckpt), device=str(device))
        optimizer.load_state_dict(state["optimizer_state_dict"])
        scheduler.load_state_dict(state["scheduler_state_dict"])
        if state.get("scaler_state_dict") is not None and scaler.is_enabled():
            scaler.load_state_dict(state["scaler_state_dict"])
        if ema is not None and state.get("ema_state_dict") is not None:
            ema.load_state_dict(state["ema_state_dict"])
        if state.get("train_generator_state") is not None:
            train_generator.set_state(state["train_generator_state"].cpu().to(torch.uint8))
        if state.get("rng_state") is not None:
            _restore_rng_state(state["rng_state"])

        best_f1 = state.get("best_f1", -1.0)
        best_calibration_bias = state.get("calibration_bias")
        best_epoch_num = state.get("best_epoch_num")
        patience_counter = int(state.get("patience_counter", 0))
        resume_in_epoch = bool(state.get("in_epoch", False))
        if resume_in_epoch:
            start_epoch = int(state["epoch"])
            resume_completed_steps = int(state.get("completed_steps", 0))
            resume_running_loss_sum = float(state.get("running_loss_sum", 0.0))
            resume_epoch_order = state.get("epoch_order")
            print(
                f"  Resumed MID-EPOCH: epoch={start_epoch + 1}/{args.max_epochs}, "
                f"step={resume_completed_steps}/{total_epoch_batches}, "
                f"best_f1={best_f1:.4f}, patience={patience_counter}/{args.early_stopping_patience}"
            )
        else:
            start_epoch = int(state["epoch"]) + 1
            print(
                f"  Resumed: next_epoch={start_epoch + 1}/{args.max_epochs}, "
                f"best_f1={best_f1:.4f}, patience={patience_counter}/{args.early_stopping_patience}"
            )

    best_eval_results = None
    all_epoch_results = []  # for train_result.json
    train_result_path = output_dir / "train_result.json"
    dev_result_path = output_dir / "dev_result.json"

    completed_epochs_before_resume = start_epoch
    if completed_epochs_before_resume > 0 and train_result_path.exists():
        try:
            with open(train_result_path, "r", encoding="utf-8") as f:
                prior_train_result = json.load(f)
            prior_epochs = prior_train_result.get("epochs", [])
            all_epoch_results = [
                r for r in prior_epochs if r.get("epoch", 0) <= completed_epochs_before_resume
            ]
        except (OSError, json.JSONDecodeError):
            all_epoch_results = []

    def _save_train_result():
        train_result = {
            "best_f1": best_f1,
            "best_mean_aspect_macro_f1": best_f1,
            "selection_metric": SELECTION_METRIC,
            "text_encoder_mode": args.text_encoder_mode,
            "epochs": all_epoch_results,
            "train_roi_coverage": (
                all_epoch_results[-1]["train_roi_coverage"] if all_epoch_results else zero_roi_telemetry()
            ),
            "dev_roi_coverage": (
                all_epoch_results[-1]["dev_roi_coverage"] if all_epoch_results else zero_roi_telemetry()
            ),
        }
        train_result.update(build_result_metadata(
            loss_config,
            train_result["dev_roi_coverage"],
            modality_config,
        ))
        _atomic_json_dump(train_result, train_result_path)

    def _save_dev_result(eval_res, epoch_num, cal_bias=None, cal_metrics=None):
        dev_result = {
            "best_f1": best_f1,
            "best_mean_aspect_macro_f1": best_f1,
            "selection_metric": SELECTION_METRIC,
            "text_encoder_mode": args.text_encoder_mode,
            "best_epoch": epoch_num,
            "dev_loss": eval_res["loss"],
            "dev_f1_macro": eval_res["overall_f1_macro"],
            "dev_pooled_macro_f1": eval_res["pooled_macro_f1"],
            "dev_mean_aspect_macro_f1": eval_res["mean_aspect_macro_f1"],
            "dev_f1_weighted": eval_res["overall_f1_weighted"],
            "dev_precision": eval_res["overall_precision"],
            "dev_recall": eval_res["overall_recall"],
            "dev_accuracy": eval_res["overall_accuracy"],
            "roi_coverage": eval_res["roi_coverage"],
            "per_aspect": eval_res["per_aspect"],
            "per_aspect_per_class_f1": eval_res["per_aspect_per_class_f1"],
        }
        if cal_bias is not None and cal_metrics is not None:
            dev_result["calibration_bias"] = cal_bias
            dev_result["calibrated_dev_mean_aspect_macro_f1"] = cal_metrics["mean_aspect_macro_f1"]
            dev_result["calibrated_dev_pooled_macro_f1"] = cal_metrics["pooled_macro_f1"]
            dev_result["calibrated_per_aspect"] = cal_metrics["per_aspect"]
        dev_result.update(build_result_metadata(
            loss_config,
            eval_res["roi_coverage"],
            modality_config,
        ))
        _atomic_json_dump(dev_result, dev_result_path)

    interrupt_flag = {"requested": False}
    prev_sigterm = None
    if hasattr(signal, "SIGTERM"):
        def _handle_sigterm(signum, frame):
            print("\n[Signal] SIGTERM received — will save checkpoint cleanly and stop...")
            interrupt_flag["requested"] = True

        try:
            prev_sigterm = signal.signal(signal.SIGTERM, _handle_sigterm)
        except (ValueError, OSError):
            prev_sigterm = None

    last_eval_results = None
    stopped_by_interrupt = False
    save_every_steps = max(0, int(getattr(args, "save_every_steps", 50)))

    try:
        for epoch in range(start_epoch, args.max_epochs):
            if patience_counter >= args.early_stopping_patience:
                print(
                    f"Early stopping already reached (patience {patience_counter}/{args.early_stopping_patience})."
                )
                break

            print(f"\nEpoch {epoch + 1}/{args.max_epochs}")

            if resume_in_epoch and epoch == start_epoch and resume_epoch_order is not None:
                epoch_order = list(resume_epoch_order)
                initial_step = resume_completed_steps
                initial_loss_sum = resume_running_loss_sum
                resume_in_epoch = False
            else:
                epoch_order = torch.randperm(
                    len(train_dataset), generator=train_generator
                ).tolist()
                initial_step = 0
                initial_loss_sum = 0.0

            skip_samples = initial_step * args.batch_size
            remaining_indices = epoch_order[skip_samples:]
            epoch_train_loader = DataLoader(
                train_dataset,
                batch_size=args.batch_size,
                sampler=remaining_indices,
                **loader_kwargs,
            )

            def _save_mid_epoch(completed_steps: int, running_loss_sum: float):
                save_checkpoint(
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    epoch=epoch,
                    best_f1=best_f1,
                    path=str(output_dir / "last_checkpoint.pt"),
                    loss_config=loss_config,
                    modality_config=modality_config,
                    text_encoder_mode=args.text_encoder_mode,
                    scaler=scaler,
                    patience_counter=patience_counter,
                    best_epoch_num=best_epoch_num,
                    in_epoch=True,
                    completed_steps=completed_steps,
                    running_loss_sum=running_loss_sum,
                    epoch_order=epoch_order,
                    train_generator=train_generator,
                    ema_state_dict=ema.state_dict() if ema is not None else None,
                    calibration_bias=best_calibration_bias,
                )
                print(
                    f"\n[Checkpoint] Saved mid-epoch state: epoch={epoch + 1}, "
                    f"step={completed_steps}/{total_epoch_batches} -> {output_dir / 'last_checkpoint.pt'}"
                )

            train_loss = train_epoch(
                model=model,
                dataloader=epoch_train_loader,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                tokenizer=tokenizer,
                gradient_accumulation=args.gradient_accumulation,
                device=device,
                amp_dtype=amp_dtype,
                initial_step=initial_step,
                initial_loss_sum=initial_loss_sum,
                total_epoch_batches=total_epoch_batches,
                save_every_steps=save_every_steps,
                on_step_checkpoint=_save_mid_epoch,
                interrupt_flag=interrupt_flag,
                ema=ema,
            )
            if getattr(model, "last_epoch_interrupted", False):
                stopped_by_interrupt = True
                print(
                    f"Training paused mid-epoch. Re-run with --resume {output_dir / 'last_checkpoint.pt'} "
                    "(or --auto_resume) to continue seamlessly."
                )
                break

            print(f"Train Loss: {train_loss:.4f}")
            print_roi_coverage("Train", model.last_roi_coverage)

            eval_ctx = ema.apply_shadow(model) if ema is not None else nullcontext()
            with eval_ctx:
                eval_results = eval_epoch(
                    model=model,
                    dataloader=dev_loader,
                    tokenizer=tokenizer,
                    device=device,
                    amp_dtype=amp_dtype,
                    return_logits=getattr(args, "calibrate", True),
                )
            last_eval_results = eval_results
            print(f"Dev Loss: {eval_results['loss']:.4f}")
            print(
                f"Dev pooled macro-F1: {eval_results['pooled_macro_f1']:.4f}  "
                f"mean-aspect macro-F1: {eval_results['mean_aspect_macro_f1']:.4f}  "
                f"P={eval_results['overall_precision']:.4f}  "
                f"R={eval_results['overall_recall']:.4f}  "
                f"Acc={eval_results['overall_accuracy']:.4f}"
            )
            print_roi_coverage("Dev", eval_results["roi_coverage"])
            print("Per-aspect metrics (F1 / Precision / Recall / Acc):")
            for aspect_name, metrics in eval_results["per_aspect"].items():
                print(f"  {aspect_name}: F1={metrics['f1_macro']:.4f}  "
                      f"P={metrics['precision']:.4f}  "
                      f"R={metrics['recall']:.4f}  "
                      f"Acc={metrics['accuracy']:.4f}")

            # Record per-epoch results for train_result.json (no per_sample_predictions)
            epoch_record = {
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "dev_loss": eval_results["loss"],
                "dev_f1_macro": eval_results["overall_f1_macro"],
                "dev_pooled_macro_f1": eval_results["pooled_macro_f1"],
                "dev_mean_aspect_macro_f1": eval_results["mean_aspect_macro_f1"],
                "dev_selection_metric": SELECTION_METRIC,
                "dev_f1_weighted": eval_results["overall_f1_weighted"],
                "dev_precision": eval_results["overall_precision"],
                "dev_recall": eval_results["overall_recall"],
                "dev_accuracy": eval_results["overall_accuracy"],
                "train_roi_coverage": model.last_roi_coverage,
                "dev_roi_coverage": eval_results["roi_coverage"],
                "per_aspect": eval_results["per_aspect"],
            }
            all_epoch_results.append(epoch_record)

            current_f1 = checkpoint_selection_score(eval_results)
            if current_f1 > best_f1:
                best_f1 = current_f1
                best_eval_results = eval_results
                best_epoch_num = epoch + 1
                patience_counter = 0
                if getattr(args, "calibrate", True) and "raw_logits" in eval_results:
                    best_calibration_bias = fit_logit_calibration(
                        eval_results["raw_logits"], eval_results["raw_targets"]
                    )
                    cal_logits = apply_logit_calibration(
                        eval_results["raw_logits"], best_calibration_bias
                    )
                    best_calibrated_dev = compute_multiaspect_metrics(
                        cal_logits.argmax(axis=-1), eval_results["raw_targets"]
                    )
                    print(
                        f"*** New best {SELECTION_METRIC}: {best_f1:.4f} "
                        f"(pooled={eval_results['pooled_macro_f1']:.4f}, "
                        f"dev-calibrated mean-aspect={best_calibrated_dev['mean_aspect_macro_f1']:.4f}, "
                        f"pooled={best_calibrated_dev['pooled_macro_f1']:.4f}) ***"
                    )
                else:
                    print(
                        f"*** New best {SELECTION_METRIC}: {best_f1:.4f} "
                        f"(pooled={eval_results['pooled_macro_f1']:.4f}) ***"
                    )

                save_ctx = ema.apply_shadow(model) if ema is not None else nullcontext()
                with save_ctx:
                    save_checkpoint(
                        model=model,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        epoch=epoch,
                        best_f1=best_f1,
                        path=str(output_dir / "best_checkpoint.pt"),
                        loss_config=loss_config,
                        modality_config=modality_config,
                        text_encoder_mode=args.text_encoder_mode,
                        scaler=scaler,
                        patience_counter=patience_counter,
                        best_epoch_num=best_epoch_num,
                        in_epoch=False,
                        train_generator=train_generator,
                        ema_state_dict=ema.state_dict() if ema is not None else None,
                        calibration_bias=best_calibration_bias,
                    )
                _save_dev_result(
                    best_eval_results,
                    best_epoch_num,
                    cal_bias=best_calibration_bias,
                    cal_metrics=best_calibrated_dev,
                )
            else:
                patience_counter += 1
                print(f"No improvement. Patience: {patience_counter}/{args.early_stopping_patience}")

            save_checkpoint(
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                best_f1=best_f1,
                path=str(output_dir / "last_checkpoint.pt"),
                loss_config=loss_config,
                modality_config=modality_config,
                text_encoder_mode=args.text_encoder_mode,
                scaler=scaler,
                patience_counter=patience_counter,
                best_epoch_num=best_epoch_num,
                in_epoch=False,
                train_generator=train_generator,
                ema_state_dict=ema.state_dict() if ema is not None else None,
                calibration_bias=best_calibration_bias,
            )
            _save_train_result()

            if patience_counter >= args.early_stopping_patience:
                print(f"Early stopping at epoch {epoch + 1}")
                break
    finally:
        if prev_sigterm is not None:
            try:
                signal.signal(signal.SIGTERM, prev_sigterm)
            except (ValueError, OSError):
                pass

    if stopped_by_interrupt:
        del model, optimizer, scheduler, scaler
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return best_f1

    print(f"\nBest mean-aspect macro-F1: {best_f1:.4f}")

    # ── Save train_result.json (per-epoch dev metrics, no per_sample_predictions) ──
    _save_train_result()
    print(f"Per-epoch results saved to {train_result_path}")

    # ── Save dev_result.json (best model on dev set, no per_sample_predictions) ───
    if best_eval_results is not None:
        _save_dev_result(
            best_eval_results,
            best_epoch_num,
            cal_bias=best_calibration_bias,
            cal_metrics=best_calibrated_dev,
        )
        print(f"Best dev results saved to {dev_result_path}")
    elif not dev_result_path.exists() and last_eval_results is not None:
        _save_dev_result(last_eval_results, all_epoch_results[-1]["epoch"] if all_epoch_results else None)
        print(f"Dev results saved to {dev_result_path}")
    elif dev_result_path.exists():
        print(f"Kept existing best dev results at {dev_result_path}")


    del model, optimizer, scheduler, scaler
    gc.collect()
    torch.cuda.empty_cache()

    return best_f1


def main():
    args = parse_args()
    set_seed(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    ensure_base_models_cached()

    tokenizer = load_tokenizer()

    if args.test_only:
        print("\n" + "=" * 60)
        print("TEST ONLY MODE — skipping training")
        print("=" * 60)

        modality_config = resolve_modality_config(args.modalities)
        train_dataset = MultimodalSentimentDataset(
            split="train",
            data_dir=args.data_dir,
            load_roi="roi" in modality_config["enabled"],
        )
        loss_config = resolve_loss_config(train_dataset, args)
        test_dataset = MultimodalSentimentDataset(
            split="test",
            data_dir=args.data_dir,
            load_roi="roi" in modality_config["enabled"],
            augment=False,
        )

        best_ckpt = str(output_dir / "best_checkpoint.pt")
        if not Path(best_ckpt).exists():
            print(f"ERROR: Best checkpoint not found at {best_ckpt}")
            return
        checkpoint_state = torch.load(best_ckpt, map_location=device, weights_only=False)
        checkpoint_text_encoder_mode = checkpoint_state.get(
            "text_encoder_mode", "embedding"
        )
        if (
            args.text_encoder_mode is not None
            and args.text_encoder_mode != checkpoint_text_encoder_mode
        ):
            raise ValueError(
                "Requested text_encoder_mode does not match the checkpoint."
            )
        args.text_encoder_mode = checkpoint_text_encoder_mode
        checkpoint_modality_config = checkpoint_state.get("modality_config")
        checkpoint_loss_config = checkpoint_state.get("loss_config")
        if checkpoint_modality_config is None or checkpoint_loss_config is None:
            if not args.allow_legacy_resume:
                raise ValueError(
                    "Checkpoint is missing loss_config or modality_config; "
                    "pass --allow_legacy_resume to override."
                )
        else:
            if not checkpoint_config_matches(checkpoint_modality_config, modality_config):
                raise ValueError("Checkpoint modality_config does not match requested modalities.")
            if not loss_configs_match_for_resume(checkpoint_loss_config, loss_config):
                raise ValueError("Checkpoint loss_config does not match requested loss configuration.")

        amp_dtype = resolve_amp_dtype(device)
        vision_unfreeze = int(
            checkpoint_state.get(
                "vision_unfreeze_layers", getattr(args, "vision_unfreeze_layers", 2)
            )
        )
        calibration_bias = (
            checkpoint_state.get("calibration_bias")
            if getattr(args, "calibrate", True)
            else None
        )
        model = MultimodalACSAModel(
            use_lora=args.use_lora,
            dtype=amp_dtype,
            loss_config=loss_config,
            modalities=modality_config["enabled"],
            text_encoder_mode=args.text_encoder_mode,
            vision_unfreeze_layers=vision_unfreeze,
            dropout=float(checkpoint_state.get("dropout", getattr(args, "dropout", 0.2))),
        )
        model.to(device)
        load_model_weights(model, best_ckpt, device=str(device))
        print(f"Loaded best checkpoint from {best_ckpt}")
        test_loader = DataLoader(
            test_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            collate_fn=collate_fn,
            worker_init_fn=seed_worker,
        )

        test_results = test_epoch(
            model=model,
            dataloader=test_loader,
            tokenizer=tokenizer,
            device=device,
            amp_dtype=amp_dtype,
            calibration_bias=calibration_bias,
        )

        print(f"\nTest Loss: {test_results['loss']:.4f}")
        print(
            f"[RAW] Test pooled macro-F1: {test_results['pooled_macro_f1']:.4f}  "
            f"mean-aspect macro-F1: {test_results['mean_aspect_macro_f1']:.4f}  "
            f"P={test_results['overall_precision']:.4f}  "
            f"R={test_results['overall_recall']:.4f}  "
            f"Acc={test_results['overall_accuracy']:.4f}"
        )
        if "calibrated" in test_results:
            cal = test_results["calibrated"]
            print(
                f"[CAL] Test pooled macro-F1: {cal['pooled_macro_f1']:.4f}  "
                f"mean-aspect macro-F1: {cal['mean_aspect_macro_f1']:.4f}  "
                f"P={cal['overall_precision']:.4f}  "
                f"R={cal['overall_recall']:.4f}  "
                f"Acc={cal['overall_accuracy']:.4f}"
            )
        print_roi_coverage("Test", test_results["roi_coverage"])
        print("Per-aspect metrics (RAW F1 / Precision / Recall / Acc):")
        for aspect_name, metrics in test_results["per_aspect"].items():
            cal_str = ""
            if "calibrated" in test_results:
                cal_f1 = test_results["calibrated"]["per_aspect"][aspect_name]["f1_macro"]
                cal_str = f"  | CAL F1={cal_f1:.4f}"
            print(f"  {aspect_name:12s}: F1={metrics['f1_macro']:.4f}  "
                  f"P={metrics['precision']:.4f}  "
                  f"R={metrics['recall']:.4f}  "
                  f"Acc={metrics['accuracy']:.4f}{cal_str}")

        test_result_to_save = {k: v for k, v in test_results.items() if k != "per_sample_predictions"}
        test_result_to_save["text_encoder_mode"] = args.text_encoder_mode
        test_result_to_save.update(build_result_metadata(
            loss_config,
            test_results["roi_coverage"],
            modality_config,
        ))
        test_result_path = output_dir / "test_result.json"
        with open(test_result_path, "w", encoding="utf-8") as f:
            json.dump(test_result_to_save, f, indent=2, ensure_ascii=False)
        print(f"\nTest results saved to {test_result_path}")

        del model
        gc.collect()
        torch.cuda.empty_cache()
        return

    best_f1 = train(
        args=args,
        tokenizer=tokenizer,
        device=device,
        output_dir=output_dir,
    )

    dev_result_path = output_dir / "dev_result.json"
    if not dev_result_path.exists():
        print(
            "\nTraining paused before first dev evaluation. "
            f"Checkpoint saved in {output_dir}; re-run with --auto_resume (or --resume) to continue."
        )
        return

    with open(dev_result_path, "r", encoding="utf-8") as f:
        dev_result = json.load(f)

    results = {
        "best_mean_aspect_macro_f1": best_f1,
        "selection_metric": SELECTION_METRIC,
        "dev_pooled_macro_f1": dev_result["dev_pooled_macro_f1"],
        "dev_mean_aspect_macro_f1": dev_result["dev_mean_aspect_macro_f1"],
        "text_encoder_mode": dev_result["text_encoder_mode"],
        "best_f1": best_f1,
        **build_result_metadata(
            dev_result["loss_config"],
            dev_result["roi_coverage"],
            dev_result["modality_config"],
        ),
    }
    results_path = output_dir / "training_results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nTraining complete. Results saved to {results_path}")
    print(f"Best mean-aspect macro-F1: {best_f1:.4f}")


if __name__ == "__main__":
    main()
