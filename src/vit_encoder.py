import logging
from contextlib import nullcontext
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from PIL import Image

import src.config as _cfg
from src.config import IMAGE_SIZE, VIT_HIDDEN, VIT_NAME

NUM_ASPECTS = getattr(_cfg, "NUM_ASPECTS", 6)
MAX_ROI_TOKENS_PER_IMAGE = getattr(_cfg, "MAX_ROI_TOKENS_PER_IMAGE", 4)
VISION_UNFREEZE_LAYERS = getattr(_cfg, "VISION_UNFREEZE_LAYERS", 2)
ROI_LABEL_TO_ASPECT_IDX = getattr(
    _cfg,
    "ROI_LABEL_TO_ASPECT_IDX",
    {
        "facilities": 0,
        "public_area": 1,
        "location": 2,
        "food": 3,
        "room": 4,
        "service": 5,
    },
)

ROI_CROP_SIZE = IMAGE_SIZE
ROI_COORD_SOURCE_SIZE = 512
ROI_CHUNK_SIZE = 32


def map_roi_label_to_idx(label: Any) -> int:
    if not isinstance(label, str):
        return NUM_ASPECTS
    normalized = label.strip().lower().replace(" ", "_")
    return ROI_LABEL_TO_ASPECT_IDX.get(normalized, NUM_ASPECTS)


class SigLIPEncoder(nn.Module):
    def __init__(
        self,
        model_name: str = VIT_NAME,
        image_size: int = IMAGE_SIZE,
        unfreeze_last_layers: int = VISION_UNFREEZE_LAYERS,
    ):
        super().__init__()
        from transformers import AutoModel, AutoProcessor

        self.model_name = model_name
        self.image_size = image_size
        self.unfreeze_last_layers = max(0, int(unfreeze_last_layers))

        self.processor = AutoProcessor.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)

        self.hidden_size = self._get_hidden_size()
        self.num_patches = self._compute_num_patches()
        self.reset_roi_telemetry()
        self._configure_trainability(self.unfreeze_last_layers)

    def _configure_trainability(self, unfreeze_last_layers: int) -> None:
        for p in self.model.parameters():
            p.requires_grad = False

        vision_model = getattr(self.model, "vision_model", None)
        if unfreeze_last_layers > 0 and vision_model is not None:
            encoder = getattr(vision_model, "encoder", None)
            layers = getattr(encoder, "layers", None) if encoder is not None else None
            if layers is not None and len(layers) > 0:
                for layer in layers[-unfreeze_last_layers:]:
                    for p in layer.parameters():
                        p.requires_grad = True
            for attr in ("post_layernorm", "head"):
                submod = getattr(vision_model, attr, None)
                if submod is not None:
                    for p in submod.parameters():
                        p.requires_grad = True

        self._has_trainable_params = any(
            p.requires_grad for p in self.model.parameters()
        )
        if not self._has_trainable_params:
            self.model.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        if not getattr(self, "_has_trainable_params", False):
            self.model.eval()
        return self

    def _get_hidden_size(self) -> int:
        config = self.model.config
        if hasattr(config, "hidden_size"):
            return config.hidden_size
        if hasattr(config, "vision_config") and hasattr(config.vision_config, "hidden_size"):
            return config.vision_config.hidden_size
        return VIT_HIDDEN

    def _get_patch_size(self) -> int:
        config = self.model.config
        if hasattr(config, "patch_size"):
            return config.patch_size
        if hasattr(config, "vision_config") and hasattr(config.vision_config, "patch_size"):
            return config.vision_config.patch_size
        return 14

    def _compute_num_patches(self) -> int:
        patch_size = self._get_patch_size()
        return (self.image_size // patch_size) ** 2

    def _extract_global_feature(self, outputs) -> torch.Tensor:
        """Use SigLIP2 MAP pooler_output when available; never slice patch[0] on patch-only ViTs."""
        pooler = getattr(outputs, "pooler_output", None)
        if pooler is not None:
            return pooler
        last_hidden = outputs.last_hidden_state
        if last_hidden.size(1) == self.num_patches + 1:
            return last_hidden[:, 0, :]
        return last_hidden.mean(dim=1)

    def _extract_patch_tokens(self, outputs) -> torch.Tensor:
        last_hidden = outputs.last_hidden_state
        seq_len = last_hidden.shape[1]
        if seq_len == self.num_patches + 1:
            return last_hidden[:, 1:, :]
        if seq_len == self.num_patches:
            return last_hidden
        logging.getLogger(__name__).warning(
            f"Unexpected vision seq_len={seq_len}, expected {self.num_patches} or {self.num_patches + 1}."
        )
        return last_hidden

    def forward(
        self,
        pixel_values: torch.Tensor,
        image_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, M, C, H, W = pixel_values.shape
        device = pixel_values.device
        grad_ctx = (
            nullcontext()
            if getattr(self, "_has_trainable_params", False) and self.training
            else torch.no_grad()
        )

        if image_mask is not None:
            valid_flat = image_mask.to(device=device, dtype=torch.bool).reshape(B * M)
        else:
            valid_flat = (pixel_values.reshape(B * M, -1).abs().sum(dim=-1) > 0)

        pixel_values_flat = pixel_values.reshape(B * M, C, H, W)
        if valid_flat.any():
            valid_pixels = pixel_values_flat[valid_flat]
            with grad_ctx:
                outputs = self.model.vision_model(valid_pixels)
                valid_patches = self._extract_patch_tokens(outputs)
                valid_summaries = self._extract_global_feature(outputs)

            P = valid_patches.size(1)
            D = valid_patches.size(-1)
            out_dtype = valid_patches.dtype
            patches_full = torch.zeros(B * M, P, D, device=device, dtype=out_dtype)
            summaries_full = torch.zeros(B * M, D, device=device, dtype=out_dtype)
            patches_full[valid_flat] = valid_patches
            summaries_full[valid_flat] = valid_summaries
        else:
            P = self.num_patches
            D = self.hidden_size
            patches_full = torch.zeros(B * M, P, D, device=device, dtype=pixel_values.dtype)
            summaries_full = torch.zeros(B * M, D, device=device, dtype=pixel_values.dtype)

        patch_tokens = patches_full.reshape(B, M, P, D)
        img_summaries = summaries_full.reshape(B, M, D)
        return patch_tokens, img_summaries

    def reset_roi_telemetry(self) -> None:
        self._roi_telemetry = {
            "boxes_seen": 0,
            "valid_crops": 0,
            "dropped_boxes": 0,
        }

    def get_roi_telemetry(self) -> Dict[str, int]:
        return dict(self._roi_telemetry)

    def _box_to_pixels(
        self, box: List[float], W_img: int, H_img: int
    ) -> Tuple[int, int, int, int]:
        x1, y1, x2, y2 = [float(c) for c in box]
        if x2 < x1:
            x1, x2 = x2, x1
        if y2 < y1:
            y1, y2 = y2, y1

        max_coord = max(abs(x1), abs(y1), abs(x2), abs(y2))
        if max_coord <= 1.0:
            px1 = int(round(x1 * W_img))
            py1 = int(round(y1 * H_img))
            px2 = int(round(x2 * W_img))
            py2 = int(round(y2 * H_img))
        else:
            # ViMACSA roi_data.csv coordinates are always in 512x512 reference space.
            px1 = int(round(x1 * W_img / ROI_COORD_SOURCE_SIZE))
            py1 = int(round(y1 * H_img / ROI_COORD_SOURCE_SIZE))
            px2 = int(round(x2 * W_img / ROI_COORD_SOURCE_SIZE))
            py2 = int(round(y2 * H_img / ROI_COORD_SOURCE_SIZE))

        px1 = min(W_img, max(0, px1))
        py1 = min(H_img, max(0, py1))
        px2 = min(W_img, max(0, px2))
        py2 = min(H_img, max(0, py2))
        return px1, py1, px2, py2

    def _select_boxes(
        self,
        boxes: List[List[float]],
        labels: Optional[List[Any]],
        max_rois: Optional[int],
    ) -> Tuple[List[List[float]], List[Any]]:
        if labels is None or len(labels) < len(boxes):
            padded_labels = list(labels or []) + [None] * (len(boxes) - len(labels or []))
        else:
            padded_labels = list(labels[: len(boxes)])

        if max_rois is None or len(boxes) <= max_rois:
            return boxes, padded_labels

        areas = []
        for idx, b in enumerate(boxes):
            w = max(0.0, abs(float(b[2]) - float(b[0])))
            h = max(0.0, abs(float(b[3]) - float(b[1])))
            areas.append((w * h, idx))
        top_indices = sorted(
            [idx for _, idx in sorted(areas, key=lambda x: (-x[0], x[1]))[:max_rois]]
        )
        return [boxes[i] for i in top_indices], [padded_labels[i] for i in top_indices]

    def _process_roi_crops_with_labels(
        self,
        raw_img: Image.Image,
        boxes: List[List[float]],
        labels: Optional[List[Any]] = None,
        max_rois: Optional[int] = None,
    ) -> Tuple[torch.Tensor, List[int]]:
        crop_size = getattr(self, "image_size", ROI_CROP_SIZE)
        if not boxes:
            return (
                torch.zeros(0, 3, crop_size, crop_size, dtype=torch.float32),
                [],
            )

        if not hasattr(self, "_roi_telemetry"):
            self.reset_roi_telemetry()

        selected_boxes, selected_labels = self._select_boxes(boxes, labels, max_rois)
        crops = []
        label_ids = []
        W_img, H_img = raw_img.size

        for box, lbl in zip(selected_boxes, selected_labels):
            self._roi_telemetry["boxes_seen"] += 1
            px1, py1, px2, py2 = self._box_to_pixels(box, W_img, H_img)
            if px2 <= px1 or py2 <= py1:
                self._roi_telemetry["dropped_boxes"] += 1
                continue
            crop = raw_img.crop((px1, py1, px2, py2)).resize(
                (crop_size, crop_size), Image.LANCZOS
            )
            inputs = self.processor(images=crop, return_tensors="pt")
            crops.append(inputs["pixel_values"][0])
            label_ids.append(map_roi_label_to_idx(lbl))
            self._roi_telemetry["valid_crops"] += 1

        if not crops:
            return (
                torch.zeros(0, 3, crop_size, crop_size, dtype=torch.float32),
                [],
            )
        return torch.stack(crops), label_ids

    def _process_roi_crops(
        self, raw_img: Image.Image, boxes: List[List[float]]
    ) -> torch.Tensor:
        crops, _ = self._process_roi_crops_with_labels(raw_img, boxes)
        return crops

    def _encode_roi_crops(self, crops: torch.Tensor) -> torch.Tensor:
        if crops.size(0) == 0:
            return torch.zeros(0, self.hidden_size, device=crops.device, dtype=torch.float32)

        feats_chunks = []
        with torch.no_grad():
            for start in range(0, crops.size(0), ROI_CHUNK_SIZE):
                chunk = crops[start : start + ROI_CHUNK_SIZE]
                outputs = self.model.vision_model(chunk)
                feats_chunks.append(self._extract_global_feature(outputs))
        return torch.cat(feats_chunks, dim=0)

    def encode_roi_batched(
        self,
        pixel_values: torch.Tensor,
        roi_data: List[List[Dict[str, Any]]],
        raw_images: List[List[Optional[Image.Image]]] = None,
        image_mask: Optional[torch.Tensor] = None,
        img_summaries: Optional[torch.Tensor] = None,
        max_rois_per_image: int = MAX_ROI_TOKENS_PER_IMAGE,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Batch-encode ROI crops in a single vision pass, reusing full-image summaries in slot 0.

        Returns:
            roi_seq: [B, M, 1 + K_max, D_v] (slot 0 = full-image summary, slots 1..K = ROI crops)
            roi_mask: [B, M, 1 + K_max]
            roi_label_ids: [B, M, 1 + K_max] (slot 0 = NUM_ASPECTS unknown, slots 1..K = aspect idx)
        """
        B, M, C, H, W = pixel_values.shape
        D_v = self.hidden_size
        device = pixel_values.device
        K_cap = max(1, int(max_rois_per_image))

        if image_mask is not None:
            valid_img_mask = image_mask.to(device="cpu", dtype=torch.bool)
        else:
            valid_img_mask = (pixel_values.abs().sum(dim=(2, 3, 4)) > 0).cpu()

        # Reuse full-image summaries from forward() if available; otherwise encode valid slots once.
        if img_summaries is None:
            _, computed_summaries = self.forward(
                pixel_values,
                image_mask=valid_img_mask.to(device=device, dtype=torch.float32),
            )
            summaries = computed_summaries.detach()
        else:
            summaries = img_summaries

        all_crops = []
        placements = []
        max_k_seen = 0

        for b in range(B):
            sample_rois = roi_data[b] if b < len(roi_data) else []
            sample_raw_imgs = (
                raw_images[b] if raw_images and b < len(raw_images) else []
            )
            for m in range(M):
                if not valid_img_mask[b, m]:
                    continue
                img_roi = (
                    sample_rois[m]
                    if m < len(sample_rois)
                    else {"boxes": [], "labels": []}
                )
                boxes = img_roi.get("boxes", [])
                labels = img_roi.get("labels", [])
                if not boxes:
                    continue

                raw_img = sample_raw_imgs[m] if m < len(sample_raw_imgs) else None
                if raw_img is None:
                    selected_boxes, _ = self._select_boxes(boxes, labels, K_cap)
                    self._roi_telemetry["boxes_seen"] += len(selected_boxes)
                    self._roi_telemetry["dropped_boxes"] += len(selected_boxes)
                    continue

                crops, label_ids = self._process_roi_crops_with_labels(
                    raw_img, boxes, labels, max_rois=K_cap
                )
                if crops.size(0) == 0:
                    continue

                max_k_seen = max(max_k_seen, crops.size(0))
                for k_idx in range(crops.size(0)):
                    all_crops.append(crops[k_idx])
                    placements.append((b, m, 1 + k_idx, label_ids[k_idx]))

        K_total = 1 + max_k_seen
        out_dtype = summaries.dtype
        roi_seq = torch.zeros(B, M, K_total, D_v, device=device, dtype=out_dtype)
        roi_mask = torch.zeros(B, M, K_total, device=device, dtype=torch.float32)
        roi_label_ids = torch.full(
            (B, M, K_total), NUM_ASPECTS, device=device, dtype=torch.long
        )

        # Slot 0: full-image summary for every valid image.
        valid_gpu = valid_img_mask.to(device=device)
        roi_seq[:, :, 0, :] = summaries * valid_gpu.unsqueeze(-1).to(dtype=out_dtype)
        roi_mask[:, :, 0] = valid_gpu.float()

        if all_crops:
            crop_batch = torch.stack(all_crops, dim=0).to(device=device)
            encoded = self._encode_roi_crops(crop_batch).to(dtype=out_dtype)
            for idx, (b, m, k_slot, lbl_id) in enumerate(placements):
                roi_seq[b, m, k_slot] = encoded[idx]
                roi_mask[b, m, k_slot] = 1.0
                roi_label_ids[b, m, k_slot] = lbl_id

        return roi_seq, roi_mask, roi_label_ids

    def encode_roi(
        self,
        pixel_values: torch.Tensor,
        roi_data: List[List[Dict[str, Any]]],
        raw_images: List[List[Optional[Image.Image]]] = None,
    ) -> torch.Tensor:
        roi_seq, _, _ = self.encode_roi_batched(
            pixel_values=pixel_values,
            roi_data=roi_data,
            raw_images=raw_images,
        )
        return roi_seq
