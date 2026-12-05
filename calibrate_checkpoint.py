"""Standalone Dev Logit Calibration + Test Evaluator for any saved checkpoint.

Can be run directly on an existing checkpoint (including main's 78.23% contextual_full_seed42
checkpoint with --vit_name google/siglip2-so400m-patch16-256 --image_size 256) without retraining!
"""

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

import src.config as cfg
import src.data as data_mod
import src.vit_encoder as vit_mod
from src.aspect_model import MultimodalACSAModel
from src.calibration import apply_logit_calibration, fit_logit_calibration
from src.metrics import compute_multiaspect_metrics
from training import eval_epoch, load_model_weights, resolve_amp_dtype, test_epoch


def parse_args():
    parser = argparse.ArgumentParser(
        description="Fit per-aspect Dev Logit Calibration [6, 4] on a trained checkpoint and evaluate on Test."
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to best_checkpoint.pt (or output directory containing it).",
    )
    parser.add_argument("--data_dir", type=str, default=cfg.DATA_DIR)
    parser.add_argument("--batch_size", type=int, default=cfg.BATCH_SIZE)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--vit_name", type=str, default=None, help="Override ViT backbone (e.g. for legacy 256 checkpoints).")
    parser.add_argument("--image_size", type=int, default=None, help="Override image size (e.g. 256 for legacy checkpoints).")
    parser.add_argument("--save_to_checkpoint", action="store_true", help="Write calibration_bias into checkpoint .pt metadata.")
    return parser.parse_args()


def main():
    args = parse_args()
    ckpt_path = Path(args.checkpoint)
    if ckpt_path.is_dir():
        ckpt_path = ckpt_path / "best_checkpoint.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = resolve_amp_dtype(device)
    state = torch.load(ckpt_path, map_location=device, weights_only=False)

    vit_name = args.vit_name or state.get("vit_name") or cfg.VIT_NAME
    image_size = args.image_size or state.get("image_size") or cfg.IMAGE_SIZE
    if image_size != cfg.IMAGE_SIZE or vit_name != cfg.VIT_NAME:
        cfg.VIT_NAME = vit_name
        cfg.IMAGE_SIZE = image_size
        data_mod.VIT_NAME = vit_name
        data_mod.IMAGE_SIZE = image_size
        data_mod._siglip_processor = None
        vit_mod.VIT_NAME = vit_name
        vit_mod.IMAGE_SIZE = image_size
        vit_mod.ROI_CROP_SIZE = image_size

    modality_config = state.get(
        "modality_config", {"enabled": ("text", "image", "patch", "roi"), "preset": "full"}
    )
    text_encoder_mode = state.get("text_encoder_mode", "contextual")
    vision_unfreeze = int(state.get("vision_unfreeze_layers", 0))

    print(f"Checkpoint : {ckpt_path}")
    print(f"ViT / Size : {vit_name} ({image_size}x{image_size})")
    print(f"Mode       : {text_encoder_mode} | modalities={modality_config['preset']}")

    model = MultimodalACSAModel(
        vit_name=vit_name,
        use_lora=True,
        dtype=amp_dtype,
        loss_config=state.get("loss_config"),
        modalities=modality_config["enabled"],
        text_encoder_mode=text_encoder_mode,
        vision_unfreeze_layers=vision_unfreeze,
    ).to(device)
    load_model_weights(model, str(ckpt_path), device=str(device))

    tokenizer = AutoTokenizer.from_pretrained(cfg.LLM_NAME, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token

    load_roi = "roi" in modality_config["enabled"]
    dev_ds = data_mod.MultimodalSentimentDataset("dev", data_dir=args.data_dir, load_roi=load_roi, augment=False)
    test_ds = data_mod.MultimodalSentimentDataset("test", data_dir=args.data_dir, load_roi=load_roi, augment=False)
    dev_loader = DataLoader(dev_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, collate_fn=data_mod.collate_fn)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, collate_fn=data_mod.collate_fn)

    dev_res = eval_epoch(model, dev_loader, tokenizer, device, amp_dtype=amp_dtype, return_logits=True)
    bias = fit_logit_calibration(dev_res["raw_logits"], dev_res["raw_targets"])
    cal_dev_logits = apply_logit_calibration(dev_res["raw_logits"], bias)
    cal_dev_metrics = compute_multiaspect_metrics(cal_dev_logits.argmax(axis=-1), dev_res["raw_targets"])

    print(
        f"\n[DEV] RAW mean-aspect={dev_res['mean_aspect_macro_f1']:.4f} (pooled={dev_res['pooled_macro_f1']:.4f})"
        f" -> CAL mean-aspect={cal_dev_metrics['mean_aspect_macro_f1']:.4f} (pooled={cal_dev_metrics['pooled_macro_f1']:.4f})"
    )

    test_res = test_epoch(model, test_loader, tokenizer, device, amp_dtype=amp_dtype, calibration_bias=bias)
    cal_test = test_res["calibrated"]
    print(
        f"[TEST] RAW mean-aspect={test_res['mean_aspect_macro_f1']:.4f} (pooled={test_res['pooled_macro_f1']:.4f})"
        f" -> CAL mean-aspect={cal_test['mean_aspect_macro_f1']:.4f} (pooled={cal_test['pooled_macro_f1']:.4f})"
    )
    print("\nPer-aspect Test F1 (RAW -> CAL):")
    for asp in cfg.ASPECT_LABELS:
        raw_f1 = test_res["per_aspect"][asp]["f1_macro"]
        cal_f1 = cal_test["per_aspect"][asp]["f1_macro"]
        print(f"  {asp:12s}: {raw_f1:.4f} -> {cal_f1:.4f} ({cal_f1 - raw_f1:+.4f})")

    out_json = ckpt_path.parent / "calibrated_eval_result.json"
    out_json.write_text(
        json.dumps(
            {
                "calibration_bias": bias,
                "dev_raw_mean_aspect_macro_f1": dev_res["mean_aspect_macro_f1"],
                "dev_cal_mean_aspect_macro_f1": cal_dev_metrics["mean_aspect_macro_f1"],
                "test_raw_mean_aspect_macro_f1": test_res["mean_aspect_macro_f1"],
                "test_raw_pooled_macro_f1": test_res["pooled_macro_f1"],
                "test_cal_mean_aspect_macro_f1": cal_test["mean_aspect_macro_f1"],
                "test_cal_pooled_macro_f1": cal_test["pooled_macro_f1"],
                "test_cal_per_aspect": cal_test["per_aspect"],
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved calibrated results to {out_json}")

    if args.save_to_checkpoint:
        state["calibration_bias"] = bias
        torch.save(state, ckpt_path)
        print(f"Updated calibration_bias inside {ckpt_path}")


if __name__ == "__main__":
    main()
