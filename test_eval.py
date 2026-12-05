"""Evaluate a saved checkpoint on the test split."""

import numpy as np
import json
import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from tqdm import tqdm
from src.metrics import (
    SENTIMENT_LABELS,
    compute_multiaspect_metrics,
    reshape_sample_major,
)

from src.config import (
    LLM_NAME, ASPECT_LABELS, NUM_ASPECTS,
    BATCH_SIZE, MAX_TEXT_LEN, DATA_DIR, OUTPUT_DIR,
)
from src.aspect_model import MultimodalACSAModel
from src.calibration import apply_logit_calibration
from src.data import MultimodalSentimentDataset, collate_fn


def parse_args():
    parser = argparse.ArgumentParser(description="Test evaluation with best checkpoint")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Path to checkpoint .pt file. Defaults to <output_dir>/best_checkpoint.pt")
    parser.add_argument("--data_dir", type=str, default=DATA_DIR)
    parser.add_argument("--output_dir", type=str, default=OUTPUT_DIR)
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--use_lora", action="store_true", default=True)
    parser.add_argument("--no_lora", dest="use_lora", action="store_false")
    parser.add_argument("--calibrate", action="store_true", default=True)
    parser.add_argument("--no_calibrate", dest="calibrate", action="store_false")
    parser.add_argument(
        "--text_encoder_mode",
        choices=("embedding", "contextual"),
        default=None,
        help="Require the checkpoint's text encoder mode; omitted means infer it from checkpoint metadata.",
    )
    return parser.parse_args()


def test_epoch(
    model: MultimodalACSAModel,
    dataloader: DataLoader,
    tokenizer,
    device: torch.device,
) -> dict:
    """Evaluate on test set and collect per-sample predictions."""
    model.eval()
    aspect_preds = {i: [] for i in range(NUM_ASPECTS)}
    aspect_labels_acc = {i: [] for i in range(NUM_ASPECTS)}
    total_loss = 0.0
    num_batches = 0

    all_sample_preds = []

    with torch.no_grad():
        pbar = tqdm(dataloader, desc="Test Evaluation")
        for batch in pbar:
            comments = batch["comments"]
            pixel_values = batch["pixel_values"].to(device)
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

            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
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

            logits = outputs["logits"]  # [B*6, 4]
            targets = outputs["targets"]  # [B*6]

            B = input_ids.size(0)
            logits_view, targets_view = reshape_sample_major(logits, targets, B)
            for asp_idx in range(NUM_ASPECTS):
                preds = logits_view[:, asp_idx, :].argmax(dim=-1).cpu().tolist()
                labels = targets_view[:, asp_idx].cpu().tolist()
                aspect_preds[asp_idx].extend(preds)
                aspect_labels_acc[asp_idx].extend(labels)

            # Per-sample predictions
            logits_per_sample = logits_view
            probs_per_sample = torch.softmax(
                logits_per_sample.float(), dim=-1
            ).cpu().tolist()

            for b in range(B):
                sample_preds = {}
                for asp_idx, aspect_name in enumerate(ASPECT_LABELS):
                    pred_id = int(logits_per_sample[b][asp_idx].argmax().item())
                    prob = probs_per_sample[b][asp_idx]
                    sample_preds[aspect_name] = {
                        "prediction": SENTIMENT_LABELS[pred_id],
                        "prediction_id": pred_id,
                        "confidence": float(prob[pred_id]),
                        "probabilities": {
                            SENTIMENT_LABELS[c]: float(prob[c]) for c in range(4)
                        },
                    }

                all_sample_preds.append({
                    "comment": comments[b],
                    "image_names": image_names_batch[b],
                    "predictions": sample_preds,
                })

            num_batches += 1

    avg_loss = total_loss / max(num_batches, 1)

    metrics = compute_multiaspect_metrics(
        np.stack([aspect_preds[i] for i in range(NUM_ASPECTS)], axis=1),
        np.stack([aspect_labels_acc[i] for i in range(NUM_ASPECTS)], axis=1),
    )
    return {
        "loss": avg_loss,
        **metrics,
        "per_sample_predictions": all_sample_preds,
    }


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    device = torch.device(args.device)

    # Resolve checkpoint path
    if args.checkpoint:
        ckpt_path = Path(args.checkpoint)
    else:
        ckpt_path = output_dir / "best_checkpoint.pt"

    if not ckpt_path.exists():
        print(f"Checkpoint not found: {ckpt_path}")
        print(f"Looking for: {ckpt_path}")
        return

    print(f"Device: {device}")
    print()

    from training import (
        build_result_metadata,
        load_model_weights,
        merge_roi_telemetry,
    )
    checkpoint_state = torch.load(
        ckpt_path, map_location=device, weights_only=False
    )
    text_encoder_mode = checkpoint_state.get("text_encoder_mode", "embedding")
    if (
        args.text_encoder_mode is not None
        and args.text_encoder_mode != text_encoder_mode
    ):
        raise ValueError("Requested text_encoder_mode does not match the checkpoint.")
    modality_config = checkpoint_state.get(
        "modality_config",
        {"enabled": ("text", "image", "patch", "roi"), "preset": "full"},
    )

    print("Loading model...")
    model = MultimodalACSAModel(
        use_lora=args.use_lora,
        loss_config=checkpoint_state.get("loss_config"),
        modalities=modality_config["enabled"],
        text_encoder_mode=text_encoder_mode,
        vision_unfreeze_layers=int(checkpoint_state.get("vision_unfreeze_layers", 2)),
        dropout=float(checkpoint_state.get("dropout", 0.2)),
    )
    model.to(device)
    load_model_weights(model, str(ckpt_path), device=str(device))
    print("Weights loaded successfully.")

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(LLM_NAME, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token

    # Load test dataset
    test_dataset = MultimodalSentimentDataset(
        split="test",
        data_dir=args.data_dir,
        load_roi="roi" in modality_config["enabled"],
        augment=False,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
    )
    print(f"Test set: {len(test_dataset)} samples")
    dataset_roi_coverage = test_dataset.get_roi_coverage()
    model.reset_roi_telemetry()

    # Run evaluation
    print()
    results = test_epoch(
        model=model,
        dataloader=test_loader,
        tokenizer=tokenizer,
        device=device,
    )
    results["roi_coverage"] = merge_roi_telemetry(
        dataset_roi_coverage, model.get_roi_crop_telemetry()
    )

    # Print results
    print()
    print(f"Test Loss: {results['loss']:.4f}")
    print(
        f"Test pooled macro-F1: {results['pooled_macro_f1']:.4f}  "
        f"mean-aspect macro-F1: {results['mean_aspect_macro_f1']:.4f}  "
        f"P={results['overall_precision']:.4f}  "
        f"R={results['overall_recall']:.4f}  "
        f"Acc={results['overall_accuracy']:.4f}"
    )
    print("Per-aspect metrics (F1 / Precision / Recall / Acc):")
    for aspect_name, metrics in results["per_aspect"].items():
        print(f"  {aspect_name}: F1={metrics['f1_macro']:.4f}  "
              f"P={metrics['precision']:.4f}  "
              f"R={metrics['recall']:.4f}  "
              f"Acc={metrics['accuracy']:.4f}")

    # Save to test_result.json (without per_sample_predictions)
    result_to_save = {k: v for k, v in results.items() if k != "per_sample_predictions"}
    result_to_save["text_encoder_mode"] = text_encoder_mode
    result_to_save.update(build_result_metadata(
        checkpoint_state.get("loss_config"),
        results["roi_coverage"],
        modality_config,
    ))
    output_path = output_dir / "test_result.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result_to_save, f, indent=2, ensure_ascii=False)
    print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()
