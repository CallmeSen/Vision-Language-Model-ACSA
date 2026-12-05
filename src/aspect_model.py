import math
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

import src.config as _cfg
from src.aspect_sequence import build_aspect_sequence
from src.attention import (
    AspectQuery,
    GatedFusion,
    ImageRetriever,
    PatchRetriever,
    RoiRetriever,
    TextRetriever,
)
from src.config import (
    AUX_LOSS_WEIGHT,
    LLM_HIDDEN,
    LLM_NAME,
    LORA_ALPHA,
    LORA_R,
    LORA_TARGET_MODULES,
    MAX_PATCH_TOKENS_PER_IMAGE,
    MAX_ROI_TOKENS_PER_IMAGE,
    NUM_ASPECTS,
    PATCH_RETRIEVER_HEADS,
    VIT_HIDDEN,
    VIT_NAME,
)
from src.losses import focal_cross_entropy
from src.modalities import FULL_MODALITIES, resolve_modality_config
from src.projector_layer import MLPProjector, RoIProjector
from src.vit_encoder import SigLIPEncoder

DROPOUT = getattr(_cfg, "DROPOUT", 0.2)
LORA_DROPOUT = getattr(_cfg, "LORA_DROPOUT", 0.1)
LABEL_SMOOTHING = getattr(_cfg, "LABEL_SMOOTHING", 0.05)
IMG_ASPECT_LOSS_WEIGHT = getattr(_cfg, "IMG_ASPECT_LOSS_WEIGHT", 0.2)
VISION_UNFREEZE_LAYERS = getattr(_cfg, "VISION_UNFREEZE_LAYERS", 2)
PATCH_GRID_SIZE = getattr(_cfg, "PATCH_GRID_SIZE", 6)

_ROI_TELEMETRY_ZERO = {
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
}


class ClassificationHead(nn.Module):
    def __init__(
        self,
        d_h: int = LLM_HIDDEN,
        num_classes: int = 4,
        dropout: float = DROPOUT,
    ):
        super().__init__()
        self.norm = nn.LayerNorm(d_h)
        self.drop1 = nn.Dropout(dropout)
        self.fc1 = nn.Linear(d_h, d_h)
        self.act = nn.GELU()
        self.drop2 = nn.Dropout(dropout)
        self.fc2 = nn.Linear(d_h, num_classes)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        h = self.drop1(self.norm(h))
        h = self.drop2(self.act(self.fc1(h)))
        return self.fc2(h)


class MultimodalACSAModel(nn.Module):
    """VLM-ACSA v1.5 (Vision-Hardened + Regularized Contextual Aspect-Loop)."""

    def __init__(
        self,
        llm_name: str = LLM_NAME,
        vit_name: str = VIT_NAME,
        use_lora: bool = True,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        dtype: torch.dtype = torch.bfloat16,
        loss_config: Optional[Dict[str, Any]] = None,
        modalities=FULL_MODALITIES,
        text_encoder_mode: str = "contextual",
        vision_unfreeze_layers: int = VISION_UNFREEZE_LAYERS,
        dropout: float = DROPOUT,
    ):
        super().__init__()
        self.llm_name = llm_name
        self.vit_name = vit_name
        self.use_lora = use_lora
        self.device = device
        self.dtype = dtype
        self.vision_unfreeze_layers = max(0, int(vision_unfreeze_layers))
        self.dropout = float(dropout)
        if text_encoder_mode not in {"embedding", "contextual"}:
            raise ValueError(
                "text_encoder_mode must be 'embedding' or 'contextual'"
            )
        self.text_encoder_mode = text_encoder_mode
        self.num_aspects = NUM_ASPECTS
        self.modality_config = resolve_modality_config(modalities)
        self.active_modalities = frozenset(self.modality_config["enabled"])
        default_loss_config = {
            "type": "ce",
            "gamma": 0.0,
            "alpha": None,
            "label_smoothing": 0.0,
            "aux_loss_weight": AUX_LOSS_WEIGHT,
            "img_aspect_loss_weight": IMG_ASPECT_LOSS_WEIGHT,
        }
        self.loss_config = {**default_loss_config, **(loss_config or {})}

        try:
            self.llm = AutoModel.from_pretrained(
                llm_name,
                dtype=dtype,
                trust_remote_code=True,
            )
        except TypeError:
            self.llm = AutoModel.from_pretrained(
                llm_name,
                torch_dtype=dtype,
                trust_remote_code=True,
            )

        if use_lora:
            from peft import LoraConfig, get_peft_model

            lora_config = LoraConfig(
                r=LORA_R,
                lora_alpha=LORA_ALPHA,
                lora_dropout=LORA_DROPOUT,
                target_modules=LORA_TARGET_MODULES,
                task_type="FEATURE_EXTRACTION",
            )
            self.llm = get_peft_model(self.llm, lora_config)
        else:
            for param in self.llm.parameters():
                param.requires_grad = False

        self.tokenizer = AutoTokenizer.from_pretrained(llm_name, trust_remote_code=True)
        self.tokenizer.pad_token = self.tokenizer.eos_token

        vit_hidden = VIT_HIDDEN
        if self.active_modalities.intersection({"image", "patch", "roi"}):
            self.siglip = SigLIPEncoder(
                model_name=vit_name,
                unfreeze_last_layers=self.vision_unfreeze_layers,
            )
            vit_hidden = self.siglip.hidden_size

        if "patch" in self.active_modalities:
            self.mlp_projector = MLPProjector(
                d_v=vit_hidden, d_h=LLM_HIDDEN, dropout=self.dropout
            )
        if "roi" in self.active_modalities:
            self.roi_projector = RoIProjector(
                d_v=vit_hidden, d_h=LLM_HIDDEN, dropout=self.dropout
            )
        if "image" in self.active_modalities:
            self.img_sum_projector = nn.Linear(vit_hidden, LLM_HIDDEN)
            self.img_sum_drop = nn.Dropout(self.dropout)

        if self.active_modalities.intersection({"image", "patch"}):
            self.img_aspect_head = nn.Sequential(
                nn.LayerNorm(vit_hidden),
                nn.Dropout(self.dropout),
                nn.Linear(vit_hidden, 256),
                nn.GELU(),
                nn.Dropout(self.dropout),
                nn.Linear(256, NUM_ASPECTS),
            )

        self.aspect_queries = AspectQuery(d_h=LLM_HIDDEN, num_aspects=NUM_ASPECTS)

        if "text" in self.active_modalities:
            self.text_retriever = TextRetriever(d_h=LLM_HIDDEN, dropout=self.dropout)
        if "image" in self.active_modalities:
            self.img_retriever = ImageRetriever(d_h=LLM_HIDDEN, dropout=self.dropout)
        if "patch" in self.active_modalities:
            self.patch_retriever = PatchRetriever(
                d_h=LLM_HIDDEN, num_heads=PATCH_RETRIEVER_HEADS, dropout=self.dropout
            )
        if "roi" in self.active_modalities:
            self.roi_retriever = RoiRetriever(d_h=LLM_HIDDEN, dropout=self.dropout)

        self.gated_fusion = GatedFusion(d_h=LLM_HIDDEN, dropout=self.dropout)

        self.head = ClassificationHead(d_h=LLM_HIDDEN, dropout=self.dropout)

        self.presence_head = nn.Sequential(
            nn.LayerNorm(LLM_HIDDEN),
            nn.Dropout(self.dropout),
            nn.Linear(LLM_HIDDEN, 256),
            nn.GELU(),
            nn.Dropout(self.dropout),
            nn.Linear(256, 1),
        )

        self.register_buffer("_dummy", torch.zeros(1), persistent=False)

    @property
    def model_device(self) -> torch.device:
        return self._dummy.device

    def _get_embed_layer(self):
        if hasattr(self.llm, "get_input_embeddings"):
            return self.llm.get_input_embeddings()
        if hasattr(self.llm, "model") and hasattr(self.llm.model, "embed_tokens"):
            return self.llm.model.embed_tokens
        raise AttributeError("Cannot find input embedding layer on the LLM.")

    def _embed_tokens(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self._get_embed_layer()(input_ids)

    def _encode_text(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        if self.text_encoder_mode == "embedding":
            return self._embed_tokens(input_ids)
        outputs = self.llm(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
        )
        return outputs.last_hidden_state

    def _get_img_mask(self, explicit_mask: torch.Tensor = None) -> torch.Tensor:
        return explicit_mask

    def _compress_patch_tokens(
        self, patch_tokens: torch.Tensor, max_tokens: int
    ) -> torch.Tensor:
        """Preserve 2D spatial layout (e.g. 27x27 -> 6x6 = 36) when patch grid is square."""
        B, M, P, D = patch_tokens.shape
        if P <= max_tokens:
            return patch_tokens

        side = math.isqrt(P)
        grid = math.isqrt(max_tokens)
        if side * side == P and grid * grid == max_tokens:
            x = patch_tokens.reshape(B * M, side, side, D).permute(0, 3, 1, 2)
            x = F.adaptive_avg_pool2d(x, (grid, grid))
            return x.permute(0, 2, 3, 1).reshape(B, M, max_tokens, D)

        x = patch_tokens.reshape(B * M, P, D).transpose(1, 2)
        x = F.adaptive_avg_pool1d(x, max_tokens)
        return x.transpose(1, 2).reshape(B, M, max_tokens, D)

    def _get_targets(
        self,
        B: int,
        aspect_labels: List[Dict[int, int]],
        device: torch.device,
    ) -> torch.Tensor:
        targets = torch.zeros(B, self.num_aspects, device=device, dtype=torch.long)
        for b in range(B):
            for asp_idx, label in aspect_labels[b].items():
                targets[b, asp_idx] = label
        return targets

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        pixel_values: torch.Tensor,
        roi_data: List[List[Dict[str, Any]]],
        aspect_labels: List[Dict[int, int]],
        image_mask: torch.Tensor = None,
        raw_images: List[List[Any]] = None,
        image_aspect_labels: Optional[torch.Tensor] = None,
        image_aspect_valid: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        B = input_ids.size(0)
        device = input_ids.device

        H_txt = None
        H_img_sum = None
        H_patch_flat = None
        H_roi_flat = None
        img_mask = None
        patch_mask_flat = None
        roi_mask = None
        img_summaries = None

        if "text" in self.active_modalities:
            H_txt = self._encode_text(input_ids, attention_mask)

        if self.active_modalities.intersection({"image", "patch"}):
            img_mask = self._get_img_mask(explicit_mask=image_mask)
            patch_feats, img_summaries = self.siglip(pixel_values, image_mask=img_mask)

            if "image" in self.active_modalities:
                H_img_sum = self.img_sum_drop(self.img_sum_projector(img_summaries))

            if "patch" in self.active_modalities:
                H_patch = self._compress_patch_tokens(
                    patch_feats, MAX_PATCH_TOKENS_PER_IMAGE
                )
                H_patch = self.mlp_projector(H_patch)
                H_patch_flat = H_patch.flatten(1, 2)
                if img_mask is not None:
                    patch_mask_flat = (
                        img_mask.unsqueeze(-1)
                        .expand(-1, -1, H_patch.size(2))
                        .reshape(B, -1)
                    )

        if "roi" in self.active_modalities:
            roi_seq, roi_mask_3d, roi_label_ids = self.siglip.encode_roi_batched(
                pixel_values=pixel_values,
                roi_data=roi_data,
                raw_images=raw_images,
                image_mask=image_mask,
                img_summaries=img_summaries,
                max_rois_per_image=MAX_ROI_TOKENS_PER_IMAGE,
            )
            H_roi_flat = self.roi_projector(roi_seq, roi_label_ids=roi_label_ids).flatten(1, 2)
            roi_mask = roi_mask_3d.flatten(1, 2)

        targets = self._get_targets(B, aspect_labels, device)

        all_logits = []
        all_presence_logits = []
        all_queries = self.aspect_queries.all_queries()

        for a in range(self.num_aspects):
            q_a = all_queries[a].unsqueeze(0).expand(B, -1)

            evidence = {}
            h_txt_a = torch.zeros_like(q_a)
            h_img_combined = torch.zeros_like(q_a)
            h_roi_a = torch.zeros_like(q_a)

            if "text" in self.active_modalities:
                h_txt_a = self.text_retriever(q_a, H_txt, attention_mask)
                evidence["text"] = h_txt_a

            image_evidence = []
            if "image" in self.active_modalities:
                h_img_a, _ = self.img_retriever(q_a, H_img_sum, img_mask)
                image_evidence.append(h_img_a)
            if "patch" in self.active_modalities:
                h_patch_a, _ = self.patch_retriever(
                    q_a, H_patch_flat, patch_mask_flat
                )
                image_evidence.append(0.3 * h_patch_a)
            if image_evidence:
                h_img_combined = sum(image_evidence)
                evidence["image"] = h_img_combined

            if "roi" in self.active_modalities:
                h_roi_a, _ = self.roi_retriever(q_a, H_roi_flat, roi_mask)
                evidence["roi"] = h_roi_a

            h_fuse_a = self.gated_fusion(evidence)

            presence_logits_a = self.presence_head(h_fuse_a).squeeze(-1)
            all_presence_logits.append(presence_logits_a)

            seq_a, mask_a, pos_a = build_aspect_sequence(
                asp=q_a,
                txt_evi=h_txt_a,
                img_evi=h_img_combined,
                roi_evi=h_roi_a,
                fuse=h_fuse_a,
                device=device,
                active_evidence=set(self.active_modalities),
            )

            out_a = self.llm(
                inputs_embeds=seq_a,
                attention_mask=mask_a,
                position_ids=pos_a,
                use_cache=False,
            )
            h_last = out_a.last_hidden_state

            h_cls = h_last[:, -1, :]
            logits_a = self.head(h_cls)
            all_logits.append(logits_a)

        logits = torch.stack(all_logits, dim=1)
        presence_logits = torch.stack(all_presence_logits, dim=1)

        flattened_logits = logits.reshape(B * self.num_aspects, -1)
        flattened_targets = targets.reshape(-1)
        label_smoothing = float(self.loss_config.get("label_smoothing", 0.0))

        if self.loss_config["type"] == "focal":
            classification_loss = focal_cross_entropy(
                flattened_logits.float(),
                flattened_targets,
                gamma=self.loss_config["gamma"],
                alpha=self.loss_config["alpha"],
                label_smoothing=label_smoothing,
            )
        else:
            classification_loss = F.cross_entropy(
                flattened_logits.float(),
                flattened_targets,
                label_smoothing=label_smoothing,
            )

        # Auxiliary 1: Aspect presence loss (Irrelative vs Active)
        presence_labels = (targets > 0).float()
        aux_loss = F.binary_cross_entropy_with_logits(
            presence_logits.float().reshape(-1),
            presence_labels.reshape(-1),
        )

        # Auxiliary 2: Per-image multi-label aspect prediction (from ViMACSA label_each_img)
        img_aspect_loss = classification_loss.new_zeros(())
        img_aspect_weight = float(
            self.loss_config.get("img_aspect_loss_weight", IMG_ASPECT_LOSS_WEIGHT)
        )
        if (
            img_aspect_weight > 0
            and img_summaries is not None
            and hasattr(self, "img_aspect_head")
            and image_aspect_labels is not None
            and image_aspect_valid is not None
        ):
            M_cur = img_summaries.size(1)
            valid_slots = image_aspect_valid[:, :M_cur].to(device=device, dtype=torch.bool)
            if valid_slots.any():
                img_asp_logits = self.img_aspect_head(img_summaries)  # [B, M, 6]
                img_asp_targets = image_aspect_labels[:, :M_cur].to(
                    device=device, dtype=torch.float32
                )
                img_aspect_loss = F.binary_cross_entropy_with_logits(
                    img_asp_logits[valid_slots].float(),
                    img_asp_targets[valid_slots],
                )

        total_loss = (
            classification_loss
            + self.loss_config["aux_loss_weight"] * aux_loss
            + img_aspect_weight * img_aspect_loss
        )

        return {
            "logits": flattened_logits,
            "targets": flattened_targets,
            "loss": total_loss,
            "classification_loss": classification_loss,
            "ce_loss": classification_loss,
            "aux_loss": aux_loss,
            "img_aspect_loss": img_aspect_loss,
        }

    def inference(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        pixel_values: torch.Tensor,
        roi_data: List[List[Dict[str, Any]]],
        aspect_labels: List[Dict[int, int]],
        image_mask: torch.Tensor = None,
        raw_images: List[List[Any]] = None,
    ) -> torch.Tensor:
        with torch.no_grad():
            return self.forward(
                input_ids=input_ids,
                attention_mask=attention_mask,
                pixel_values=pixel_values,
                roi_data=roi_data,
                aspect_labels=aspect_labels,
                image_mask=image_mask,
                raw_images=raw_images,
            )["logits"]

    def get_roi_crop_telemetry(self):
        if "roi" not in self.active_modalities:
            return dict(_ROI_TELEMETRY_ZERO)
        return self.siglip.get_roi_telemetry()

    def reset_roi_telemetry(self):
        if "roi" in self.active_modalities:
            self.siglip.reset_roi_telemetry()

    def get_trainable_params(self) -> dict:
        total = sum(p.numel() for p in self.parameters() if p.requires_grad)
        lora_params = sum(
            p.numel()
            for name, p in self.named_parameters()
            if ("lora_A" in name or "lora_B" in name) and p.requires_grad
        )
        vision_params = sum(
            p.numel()
            for name, p in self.named_parameters()
            if name.startswith("siglip.") and p.requires_grad
        )
        other_params = total - lora_params - vision_params
        return {
            "total": total,
            "lora": lora_params,
            "vision": vision_params,
            "other": other_params,
        }
