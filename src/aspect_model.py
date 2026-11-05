"""
Multimodal ACSA model — encode-once, aspect-loop architecture.

Key design:
  - Encode comment, images, ROIs only ONCE per forward pass.
  - Loop over 6 aspects with shared retrieval/fusion/decoder modules.
  - Contextually encode the full review with Qwen before aspect retrieval.
  - For each aspect, retrieve text/image/ROI/patch evidence, fuse it, then
    decode a short five-token sequence with the shared Qwen.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Any, Tuple, Optional
from transformers import AutoModel, AutoTokenizer

from src.config import (
    LLM_NAME, VIT_NAME,
    LLM_HIDDEN, VIT_HIDDEN,
    LORA_R, LORA_ALPHA, LORA_TARGET_MODULES,
    NUM_ASPECTS,
    MAX_PATCH_TOKENS_PER_IMAGE,
    MAX_ROI_TOKENS_PER_IMAGE,
    PATCH_RETRIEVER_HEADS,
    AUX_LOSS_WEIGHT,
)
from src.losses import focal_cross_entropy
from src.vit_encoder import SigLIPEncoder
from src.projector_layer import MLPProjector, RoIProjector
from src.attention import (
    AspectQuery,
    TextRetriever,
    ImageRetriever,
    RoiRetriever,
    PatchRetriever,
    GatedFusion,
)
from src.aspect_sequence import build_aspect_sequence
from src.modalities import FULL_MODALITIES, resolve_modality_config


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
    """Shared classification head — used by both legacy and ACSA models."""

    def __init__(self, d_h: int = LLM_HIDDEN, num_classes: int = 4):
        super().__init__()
        self.norm = nn.LayerNorm(d_h)
        self.fc1 = nn.Linear(d_h, d_h)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(d_h, num_classes)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        h = self.norm(h)
        h = self.fc1(h)
        h = self.act(h)
        return self.fc2(h)


class MultimodalACSAModel(nn.Module):
    """
    Encode-once ACSA model with aspect-guided retrieval and gated fusion.

    Processing pipeline per forward pass:
      1. Encode the full review with Qwen (or static token embeddings for ablation).
      2. Encode images via SigLIP → MLP → patch tokens + image summaries.
      3. Encode ROIs via raw PIL crop → SigLIP processor → shared vision backbone.
      4. For each aspect a (shared modules):
           a. Retrieve contextual text evidence via TextRetriever
           b. Retrieve image, patch, and ROI evidence
           c. Fuse evidence and build a five-token aspect sequence
           d. Run the shared Qwen decoder and classification heads
      5. Stack six aspect logits → classification + auxiliary presence loss
    """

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
    ):
        super().__init__()
        self.llm_name = llm_name
        self.vit_name = vit_name
        self.use_lora = use_lora
        self.device = device
        self.dtype = dtype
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
            "aux_loss_weight": AUX_LOSS_WEIGHT,
        }
        self.loss_config = {**default_loss_config, **(loss_config or {})}

        # ── Frozen LLM backbone ────────────────────────────────────────────────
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
                target_modules=LORA_TARGET_MODULES,
                task_type="FEATURE_EXTRACTION",
            )
            self.llm = get_peft_model(self.llm, lora_config)
            # LoRA params are trainable by default; leave them as-is.
        else:
            for param in self.llm.parameters():
                param.requires_grad = False

        self.tokenizer = AutoTokenizer.from_pretrained(llm_name, trust_remote_code=True)
        self.tokenizer.pad_token = self.tokenizer.eos_token

        # ── Frozen vision backbone ──────────────────────────────────────────────
        if self.active_modalities.intersection({"image", "patch", "roi"}):
            self.siglip = SigLIPEncoder(model_name=vit_name)
            for param in self.siglip.parameters():
                param.requires_grad = False
            self.siglip.eval()

        # ── Projectors ──────────────────────────────────────────────────────────
        if "patch" in self.active_modalities:
            self.mlp_projector = MLPProjector(d_v=VIT_HIDDEN, d_h=LLM_HIDDEN)
        if "roi" in self.active_modalities:
            self.roi_projector = RoIProjector(d_v=VIT_HIDDEN, d_h=LLM_HIDDEN)
        if "image" in self.active_modalities:
            self.img_sum_projector = nn.Linear(VIT_HIDDEN, LLM_HIDDEN)

        # ── Aspect query table ──────────────────────────────────────────────────
        self.aspect_queries = AspectQuery(d_h=LLM_HIDDEN, num_aspects=NUM_ASPECTS)

        # ── Retrieval modules ────────────────────────────────────────────────────
        if "text" in self.active_modalities:
            self.text_retriever = TextRetriever(d_h=LLM_HIDDEN)
        if "image" in self.active_modalities:
            self.img_retriever = ImageRetriever(d_h=LLM_HIDDEN)
        if "patch" in self.active_modalities:
            self.patch_retriever = PatchRetriever(
                d_h=LLM_HIDDEN, num_heads=PATCH_RETRIEVER_HEADS
            )
        if "roi" in self.active_modalities:
            self.roi_retriever = RoiRetriever(d_h=LLM_HIDDEN)

        # ── Fusion ───────────────────────────────────────────────────────────────
        self.gated_fusion = GatedFusion(d_h=LLM_HIDDEN)

        # ── Classification head ─────────────────────────────────────────────────
        self.head = ClassificationHead(d_h=LLM_HIDDEN)

        # ── Auxiliary presence head (Bug 9) ─────────────────────────────────────
        self.presence_head = nn.Sequential(
            nn.LayerNorm(LLM_HIDDEN),
            nn.Linear(LLM_HIDDEN, 256),
            nn.GELU(),
            nn.Linear(256, 1),
        )

        self.register_buffer("_dummy", torch.zeros(1), persistent=False)

    @property
    def model_device(self) -> torch.device:
        return self._dummy.device

    # ── Helpers ─────────────────────────────────────────────────────────────────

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
        """Encode a review as static embeddings or contextual Qwen states."""
        if self.text_encoder_mode == "embedding":
            return self._embed_tokens(input_ids)
        outputs = self.llm(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
        )
        return outputs.last_hidden_state

    def _get_img_mask(self, explicit_mask: torch.Tensor = None) -> torch.Tensor:
        """Return [B, M] mask: 1 for real images, 0 for padded.
        Uses explicit mask from dataset when available."""
        return explicit_mask  # [B, M]

    def _compress_patch_tokens(
        self, patch_tokens: torch.Tensor, max_tokens: int
    ) -> torch.Tensor:
        """
        patch_tokens: [B, M, P, D_h]
        Compress P patch tokens per image to max_tokens using adaptive pooling.
        """
        B, M, P, D = patch_tokens.shape
        if P <= max_tokens:
            return patch_tokens
        x = patch_tokens.reshape(B * M, P, D).transpose(1, 2)  # [BM, D, P]
        x = F.adaptive_avg_pool1d(x, max_tokens)
        x = x.transpose(1, 2).reshape(B, M, max_tokens, D)
        return x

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

    # ── Forward ─────────────────────────────────────────────────────────────────

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        pixel_values: torch.Tensor,
        roi_data: List[List[Dict[str, Any]]],
        aspect_labels: List[Dict[int, int]],
        image_mask: torch.Tensor = None,
        raw_images: List[List[Any]] = None,
    ) -> Dict[str, Any]:
        B = input_ids.size(0)
        device = input_ids.device

        # ── Step 1: Encode each active modality once ────────────────────────
        H_txt = None
        H_img_sum = None
        H_patch_flat = None
        H_roi_flat = None
        img_mask = None
        patch_mask_flat = None
        roi_mask = None

        if "text" in self.active_modalities:
            H_txt = self._encode_text(input_ids, attention_mask)

        if self.active_modalities.intersection({"image", "patch"}):
            # Full-image SigLIP is only required for image summaries or patches.
            patch_feats, img_summaries = self.siglip(pixel_values)
            img_mask = self._get_img_mask(explicit_mask=image_mask)

            if "image" in self.active_modalities:
                H_img_sum = self.img_sum_projector(img_summaries)

            if "patch" in self.active_modalities:
                H_patch = self.mlp_projector(patch_feats)
                H_patch = self._compress_patch_tokens(
                    H_patch, MAX_PATCH_TOKENS_PER_IMAGE
                )
                H_patch_flat = H_patch.flatten(1, 2)
                patch_mask_flat = (
                    img_mask.unsqueeze(-1)
                    .expand(-1, -1, H_patch.size(2))
                    .reshape(B, -1)
                )

        if "roi" in self.active_modalities:
            roi_seq = self.siglip.encode_roi(pixel_values, roi_data, raw_images)
            H_roi_flat = self.roi_projector(roi_seq).flatten(1, 2)
            # Calculate the mask before the biased ROI projector.
            roi_mask = (roi_seq.sum(dim=-1) != 0).float().flatten(1, 2)

        # Targets
        targets = self._get_targets(B, aspect_labels, device)  # [B, 6]

        # ── Step 2: Aspect loop ─────────────────────────────────────────────
        all_logits = []
        all_presence_logits = []
        all_queries = self.aspect_queries.all_queries()  # [6, D_h]

        for a in range(self.num_aspects):
            q_a = all_queries[a].unsqueeze(0).expand(B, -1)  # [B, D_h]

            # Retrieve only evidence from active modalities.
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

            h_fuse_a = self.gated_fusion(evidence)  # [B, D_h]

            # Auxiliary presence logits
            presence_logits_a = self.presence_head(h_fuse_a).squeeze(-1)  # [B]
            all_presence_logits.append(presence_logits_a)

            # Build 5-token sequence
            seq_a, mask_a, pos_a = build_aspect_sequence(
                asp=q_a,
                txt_evi=h_txt_a,
                img_evi=h_img_combined,
                roi_evi=h_roi_a,
                fuse=h_fuse_a,
                device=device,
                active_evidence=set(self.active_modalities),
            )

            # Shared LLM decoder
            out_a = self.llm(
                inputs_embeds=seq_a,
                attention_mask=mask_a,
                position_ids=pos_a,
                use_cache=False,
            )
            h_last = out_a.last_hidden_state

            # Take last token (FUSE_a position)
            h_cls = h_last[:, -1, :]  # [B, D_h]
            logits_a = self.head(h_cls)  # [B, 4]
            all_logits.append(logits_a)

        logits = torch.stack(all_logits, dim=1)  # [B, 6, 4]
        presence_logits = torch.stack(all_presence_logits, dim=1)  # [B, 6]

        # ── Loss ─────────────────────────────────────────────────────────────
        flattened_logits = logits.reshape(B * self.num_aspects, -1)
        flattened_targets = targets.reshape(-1)
        if self.loss_config["type"] == "focal":
            classification_loss = focal_cross_entropy(
                flattened_logits,
                flattened_targets,
                gamma=self.loss_config["gamma"],
                alpha=self.loss_config["alpha"],
            )
        else:
            classification_loss = F.cross_entropy(flattened_logits, flattened_targets)

        # Auxiliary presence loss: presence = 1 if class != Irrelative (0)
        presence_labels = (targets > 0).float()  # [B, 6]
        aux_loss = F.binary_cross_entropy_with_logits(
            presence_logits.reshape(-1),
            presence_labels.reshape(-1),
        )

        total_loss = classification_loss + self.loss_config["aux_loss_weight"] * aux_loss

        return {
            "logits": flattened_logits,
            "targets": flattened_targets,
            "loss": total_loss,
            "classification_loss": classification_loss,
            "ce_loss": classification_loss,
            "aux_loss": aux_loss,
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
        """Inference mode — no gradient tracking."""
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
            p.numel() for name, p in self.named_parameters()
            if ("lora_A" in name or "lora_B" in name) and p.requires_grad
        )
        other_params = sum(
            p.numel() for name, p in self.named_parameters()
            if "lora_A" not in name and "lora_B" not in name and p.requires_grad
        )
        return {"total": total, "lora": lora_params, "other": other_params}
