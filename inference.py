import os
import argparse
from pathlib import Path
from typing import List, Any, Optional, Dict

import torch
from PIL import Image

from src.config import (
    LLM_NAME, VIT_NAME, ASPECT_LABELS, NUM_ASPECTS, IMAGE_SIZE, MAX_TEXT_LEN,
    MAX_IMAGES, DATA_DIR, OUTPUT_DIR,
)
from src.aspect_model import MultimodalACSAModel
from src.calibration import apply_logit_calibration
from transformers import AutoTokenizer, AutoProcessor


SENTIMENT_LABELS = ["Irrelative", "Negative", "Neutral", "Positive"]

_siglip_processor = None

def _get_siglip_processor():
    global _siglip_processor
    if _siglip_processor is None:
        _siglip_processor = AutoProcessor.from_pretrained(VIT_NAME)
    return _siglip_processor


def parse_args():
    parser = argparse.ArgumentParser(description="Inference with MultimodalSentimentModel")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Path to single checkpoint .pt file (or outputs dir for best_checkpoint.pt)")
    parser.add_argument("--data_dir", type=str, default=DATA_DIR)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--use_lora", action="store_true", default=True)
    parser.add_argument("--no_lora", dest="use_lora", action="store_false")
    return parser.parse_args()


def load_model(checkpoint_path: Optional[str], device: str = "cuda") -> MultimodalACSAModel:
    """
    Load trained MultimodalSentimentModel model (single model, all 6 aspects).
    If checkpoint_path is None, returns model with random weights (for testing).
    """
    from training import load_model_weights

    if not checkpoint_path:
        return MultimodalACSAModel(use_lora=True).to(device)

    ckpt = Path(checkpoint_path)
    if ckpt.is_dir():
        ckpt = ckpt / "best_checkpoint.pt"
    if not ckpt.exists():
        print(f"Warning: checkpoint not found at {ckpt}, using random weights")
        return MultimodalACSAModel(use_lora=True).to(device)

    checkpoint_state = torch.load(ckpt, map_location=device, weights_only=False)
    modality_config = checkpoint_state.get(
        "modality_config",
        {"enabled": ("text", "image", "patch", "roi")},
    )
    model = MultimodalACSAModel(
        use_lora=True,
        loss_config=checkpoint_state.get("loss_config"),
        modalities=modality_config["enabled"],
        text_encoder_mode=checkpoint_state.get("text_encoder_mode", "embedding"),
        vision_unfreeze_layers=int(checkpoint_state.get("vision_unfreeze_layers", 2)),
        dropout=float(checkpoint_state.get("dropout", 0.2)),
    ).to(device)
    load_model_weights(model, str(ckpt), device=device)
    model.calibration_bias = checkpoint_state.get("calibration_bias")
    print(f"Loaded weights from {ckpt}")
    return model


def _load_pil_image(image_path: str, size: Optional[int] = None) -> Image.Image:
    with Image.open(image_path) as image:
        rgb = image.convert("RGB")
        if size is not None:
            return rgb.resize((size, size), resample=Image.Resampling.LANCZOS)
        return rgb


def _encode_pil_image(image: Image.Image, size: int = IMAGE_SIZE) -> torch.Tensor:
    processor = _get_siglip_processor()
    resized = image.resize((size, size), resample=Image.Resampling.LANCZOS)
    inputs = processor(images=resized, return_tensors="pt")
    return inputs["pixel_values"][0]


def preprocess_image(
    image_path: str,
    size: int = IMAGE_SIZE,
) -> torch.Tensor:
    """Return one resized image normalized by the SigLIP processor."""
    return _encode_pil_image(_load_pil_image(image_path, size=None), size=size)


def _prepare_image_inputs(
    image_paths: List[str],
    max_images: int = MAX_IMAGES,
    size: int = IMAGE_SIZE,
):
    """Return padded pixel values, a real-image mask, and native-res ROI source images."""
    pixel_values = []
    raw_images = []
    image_mask = torch.zeros(max_images, dtype=torch.float32)
    for image_idx in range(max_images):
        if image_idx >= len(image_paths):
            pixel_values.append(torch.zeros(3, size, size))
            raw_images.append(None)
            continue
        try:
            image = _load_pil_image(image_paths[image_idx], size=None)
            pixel_values.append(_encode_pil_image(image, size=size))
            raw_images.append(image)
            image_mask[image_idx] = 1.0
        except Exception:
            pixel_values.append(torch.zeros(3, size, size))
            raw_images.append(None)
    return torch.stack(pixel_values), image_mask, raw_images


def preprocess_images(
    image_paths: List[str],
    max_images: int = MAX_IMAGES,
    size: int = IMAGE_SIZE,
) -> torch.Tensor:
    """Load and pad images to [max_images, 3, H, W]."""
    pixel_values, _, _ = _prepare_image_inputs(image_paths, max_images, size)
    return pixel_values


def _prepare_roi_data(roi_data):
    roi_slots = list(roi_data or [])[:MAX_IMAGES]
    while len(roi_slots) < MAX_IMAGES:
        roi_slots.append({"boxes": [], "labels": []})
    return roi_slots


def predict_all_aspects(
    model: MultimodalACSAModel,
    tokenizer,
    comment: str,
    image_paths: List[str],
    roi_data: Optional[List[Dict[str, Any]]] = None,
    device: str = "cuda",
) -> Dict[str, Any]:
    """
    Predict sentiments for all 6 aspects in a single forward pass.
    roi_data: list of roi dicts per image, same format as dataset.
        If None, RoI encoder will return zeros.
    """
    model.eval()

    pixel_values, image_mask, raw_images = _prepare_image_inputs(image_paths)
    pixel_values = pixel_values.to(device)
    image_mask = image_mask.unsqueeze(0).to(device)
    roi_data = [_prepare_roi_data(roi_data)]

    encodings = tokenizer(
        comment,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=MAX_TEXT_LEN,
    )
    input_ids = encodings["input_ids"].to(device)
    attention_mask = encodings["attention_mask"].to(device)
    aspect_labels = [{j: 0 for j in range(NUM_ASPECTS)}]

    with torch.no_grad():
        logits = model.inference(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values.unsqueeze(0),
            roi_data=roi_data,
            aspect_labels=aspect_labels,
            image_mask=image_mask,
            raw_images=[raw_images],
        )

    calibration_bias = getattr(model, "calibration_bias", None)
    if calibration_bias is not None:
        logits = apply_logit_calibration(logits, calibration_bias)

    results = {}
    for asp_idx, aspect_name in enumerate(ASPECT_LABELS):
        probs = torch.softmax(logits[asp_idx].float(), dim=-1).cpu().tolist()
        pred_id = int(torch.argmax(logits[asp_idx]).item())

        results[aspect_name] = {
            "prediction": SENTIMENT_LABELS[pred_id],
            "prediction_id": pred_id,
            "confidence": probs[pred_id],
            "probabilities": dict(zip(SENTIMENT_LABELS, probs)),
        }

    return results


def predict_batch(
    model: MultimodalACSAModel,
    tokenizer,
    comments: List[str],
    image_paths_list: List[List[str]],
    device: str = "cuda",
    batch_size: int = 8,
) -> List[Dict[str, Any]]:
    """
    Predict sentiments for a batch of samples (all 6 aspects each).
    """
    model.eval()

    results = []
    for i in range(0, len(comments), batch_size):
        batch_comments = comments[i : i + batch_size]
        batch_images = image_paths_list[i : i + batch_size]
        B = len(batch_comments)

        prepared_images = [
            _prepare_image_inputs(paths) for paths in batch_images
        ]
        pixel_values = torch.stack([item[0] for item in prepared_images]).to(device)
        image_mask = torch.stack([item[1] for item in prepared_images]).to(device)
        raw_images = [item[2] for item in prepared_images]

        aspect_labels = [{j: 0 for j in range(NUM_ASPECTS)} for _ in range(B)]

        roi_data = [
            _prepare_roi_data(None) for _ in range(B)
        ]

        encodings = tokenizer(
            batch_comments,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=MAX_TEXT_LEN,
        )
        input_ids = encodings["input_ids"].to(device)
        attention_mask = encodings["attention_mask"].to(device)

        with torch.no_grad():
            logits = model.inference(
                input_ids=input_ids,
                attention_mask=attention_mask,
                pixel_values=pixel_values,
                roi_data=roi_data,
                aspect_labels=aspect_labels,
                image_mask=image_mask,
                raw_images=raw_images,
            )

        calibration_bias = getattr(model, "calibration_bias", None)
        if calibration_bias is not None:
            logits = apply_logit_calibration(logits, calibration_bias)
        logits_per_sample = logits.reshape(B, NUM_ASPECTS, -1)

        for b, comment in enumerate(batch_comments):
            sample_result = {}
            for asp_idx, aspect_name in enumerate(ASPECT_LABELS):
                probs = torch.softmax(
                    logits_per_sample[b, asp_idx].float(), dim=-1
                ).cpu().tolist()
                pred_id = int(torch.argmax(logits_per_sample[b, asp_idx]).item())

                sample_result[aspect_name] = {
                    "prediction": SENTIMENT_LABELS[pred_id],
                    "prediction_id": pred_id,
                    "confidence": probs[pred_id],
                    "probabilities": dict(zip(SENTIMENT_LABELS, probs)),
                }
            results.append(sample_result)

    return results


def main():
    args = parse_args()
    device = torch.device(args.device)

    tokenizer = AutoTokenizer.from_pretrained(LLM_NAME, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token

    print("MultimodalACSAModel Inference (encode-once, aspect-loop)")
    print(f"Device: {device}")

    print("Loading model...")
    model = load_model(args.checkpoint, device)

    print("\nEnter a review and image path to get predictions for all 6 aspects.")
    print("Type 'quit' to exit.\n")

    while True:
        try:
            comment = input("Review text: ").strip()
            if comment.lower() in ["quit", "exit", "q"]:
                break
            if not comment:
                continue

            image_path = input("Image path (or press Enter for no image): ").strip()
            image_paths = [image_path] if image_path else []

            results = predict_all_aspects(
                model=model,
                tokenizer=tokenizer,
                comment=comment,
                image_paths=image_paths,
                roi_data=None,
                device=str(device),
            )

            print("\nPredictions:")
            for aspect, result in results.items():
                print(f"  {aspect}: {result['prediction']} "
                      f"(confidence: {result['confidence']:.3f})")

        except (KeyboardInterrupt, EOFError):
            break

    print("\nDone.")


if __name__ == "__main__":
    main()
