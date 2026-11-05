"""
Retrieval and fusion modules for the ACSA aspect-loop architecture.

Components:
  - AspectQuery: learnable embedding table [NUM_ASPECTS, D_h]
  - TextRetriever: cross-attention from aspect query to text hidden states
  - ImageRetriever: cross-attention from aspect query to image summaries
  - RoiRetriever: cross-attention from aspect query to ROI features
  - GatedFusion: learnable gates combining text, image, ROI evidence
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple

from src.config import (
    LLM_HIDDEN,
    NUM_ASPECTS,
    TEXT_RETRIEVER_HEADS,
    IMG_RETRIEVER_HEADS,
    ROI_RETRIEVER_HEADS,
    FUSION_GATE_HIDDEN_MULT,
)


class AspectQuery(nn.Module):
    """
    Trainable embedding table for the 6 aspect queries.
    Shape: [NUM_ASPECTS, D_h]
    """

    def __init__(self, d_h: int = LLM_HIDDEN, num_aspects: int = NUM_ASPECTS):
        super().__init__()
        self.embed = nn.Embedding(num_aspects, d_h)
        nn.init.normal_(self.embed.weight, std=0.02)

    def forward(self, aspect_idx: int) -> torch.Tensor:
        """Return embedding for aspect_idx. Shape: [D_h]"""
        return self.embed(aspect_idx)

    def all_queries(self) -> torch.Tensor:
        """Return all aspect queries. Shape: [NUM_ASPECTS, D_h]"""
        return self.embed.weight


class _CrossAttention(nn.Module):
    """
    Generic cross-attention: query (aspect vector) attends over a sequence of keys/values.
    Handles mask internally.
    """

    def __init__(self, d_h: int, num_heads: int):
        super().__init__()
        assert d_h % num_heads == 0, f"d_h={d_h} not divisible by num_heads={num_heads}"
        self.d_h = d_h
        self.num_heads = num_heads
        self.head_dim = d_h // num_heads

        self.q_proj = nn.Linear(d_h, d_h)
        self.k_proj = nn.Linear(d_h, d_h)
        self.v_proj = nn.Linear(d_h, d_h)
        self.o_proj = nn.Linear(d_h, d_h)
        self.norm = nn.LayerNorm(d_h)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            q: query vector(s). Shape: [B, D_h] or [B, H, D_h]
            k: key sequence. Shape: [B, L, D_h]
            v: value sequence. Shape: [B, L, D_h]
            mask: attention mask. Shape: [B, L] — 1=valid, 0=padding

        Returns:
            out: attended vector. Shape: [B, D_h]
            attn_weights: average attention weights over heads. Shape: [B, L]
        """
        B = k.size(0)
        H = self.num_heads
        D = self.head_dim

        # Expand q if needed: [B, D_h] -> [B, 1, D_h]
        if q.dim() == 2:
            q = q.unsqueeze(1)  # [B, 1, D_h]

        # Apply learned Q/K/V projections before multi-head splitting
        q = self.q_proj(q)   # [B, 1, D_h]
        k = self.k_proj(k)   # [B, L, D_h]
        v = self.v_proj(v)   # [B, L, D_h]

        # Reshape into multi-head format: [B, seq, H, D] -> [B, H, seq, D]
        q = q.view(B, -1, H, D).transpose(1, 2)  # [B, H, 1, D]
        k = k.view(B, -1, H, D).transpose(1, 2)  # [B, H, L, D]
        v = v.view(B, -1, H, D).transpose(1, 2)  # [B, H, L, D]

        # Attention scores: [B, H, 1, L]
        scale = D ** -0.5
        attn = (q * scale) @ k.transpose(-2, -1)  # [B, H, 1, L]

        empty_rows = None
        if mask is not None:
            valid_mask = mask.to(device=q.device, dtype=torch.bool)
            empty_rows = ~valid_mask.any(dim=-1)
            expanded_mask = valid_mask.unsqueeze(1).unsqueeze(1)
            attn = attn.masked_fill(~expanded_mask, float("-inf"))
            # Give empty rows a finite softmax input, then zero their weights.
            attn = attn.masked_fill(
                empty_rows[:, None, None, None], 0.0
            )

        attn_weights = F.softmax(attn, dim=-1)
        if mask is not None:
            attn_weights = attn_weights.masked_fill(
                ~valid_mask.unsqueeze(1).unsqueeze(1), 0.0
            )
        out = attn_weights @ v

        # Average over heads and squeeze
        out = out.transpose(1, 2).contiguous().view(B, 1, H * D).squeeze(1)

        # Project and residual-norm. Empty rows remain exact zero after bias.
        out = self.norm(self.o_proj(out))
        if empty_rows is not None:
            out = out.masked_fill(empty_rows.unsqueeze(-1), 0.0)

        # Average attention weights over heads for reporting: [B, L]
        attn_weights_avg = attn_weights.squeeze(2).mean(dim=1)

        return out, attn_weights_avg


class TextRetriever(nn.Module):
    """
    Aspect-guided retrieval from text hidden states.
    Uses cross-attention from aspect query to token-level text features.
    """

    def __init__(
        self,
        d_h: int = LLM_HIDDEN,
        num_heads: int = TEXT_RETRIEVER_HEADS,
    ):
        super().__init__()
        self.attn = _CrossAttention(d_h, num_heads)

    def forward(
        self,
        q: torch.Tensor,
        H_txt: torch.Tensor,
        text_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            q: aspect query. Shape: [B, D_h]
            H_txt: text hidden states. Shape: [B, L_txt, D_h]
            text_mask: 1=valid, 0=pad. Shape: [B, L_txt]

        Returns:
            h_txt_a: retrieved text evidence. Shape: [B, D_h]
        """
        h, _ = self.attn(q, H_txt, H_txt, text_mask)
        return h


class ImageRetriever(nn.Module):
    """
    Aspect-guided retrieval from image summaries (one vector per image).
    Returns weighted image representation and per-image relevance weights.
    """

    def __init__(
        self,
        d_h: int = LLM_HIDDEN,
        num_heads: int = IMG_RETRIEVER_HEADS,
    ):
        super().__init__()
        self.attn = _CrossAttention(d_h, num_heads)

    def forward(
        self,
        q: torch.Tensor,
        G_img: torch.Tensor,
        img_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            q: aspect query. Shape: [B, D_h]
            G_img: image summaries. Shape: [B, M, D_h]
            img_mask: 1=valid, 0=pad. Shape: [B, M]

        Returns:
            h_img_a: weighted image evidence. Shape: [B, D_h]
            w_img: per-image relevance weights. Shape: [B, M]
        """
        B, M, D = G_img.shape
        h, attn_weights = self.attn(q, G_img, G_img, img_mask)

        # Apply mask to attn weights before softmax (attn already masked in _CrossAttention)
        # attn_weights shape: [B, M]
        # Zero out padded positions
        if img_mask is not None:
            img_mask = img_mask.to(attn_weights.device)
            attn_weights = attn_weights.masked_fill(img_mask == 0, 0.0)

        # Normalize to sum to 1 over valid images
        denom = attn_weights.sum(dim=1, keepdim=True).clamp_min(1e-6)
        w_img = attn_weights / denom  # [B, M]

        return h, w_img


class RoiRetriever(nn.Module):
    """
    Aspect-guided retrieval from ROI features.
    Returns weighted ROI representation and per-ROI relevance weights.
    """

    def __init__(
        self,
        d_h: int = LLM_HIDDEN,
        num_heads: int = ROI_RETRIEVER_HEADS,
    ):
        super().__init__()
        self.attn = _CrossAttention(d_h, num_heads)

    def forward(
        self,
        q: torch.Tensor,
        R_roi: torch.Tensor,
        roi_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            q: aspect query. Shape: [B, D_h]
            R_roi: ROI features. Shape: [B, R_total, D_h]
            roi_mask: 1=valid, 0=pad. Shape: [B, R_total]

        Returns:
            h_roi_a: weighted ROI evidence. Shape: [B, D_h]
            w_roi: per-ROI relevance weights. Shape: [B, R_total]
        """
        h, attn_weights = self.attn(q, R_roi, R_roi, roi_mask)

        if roi_mask is not None:
            roi_mask = roi_mask.to(attn_weights.device)
            attn_weights = attn_weights.masked_fill(roi_mask == 0, 0.0)

        denom = attn_weights.sum(dim=1, keepdim=True).clamp_min(1e-6)
        w_roi = attn_weights / denom  # [B, R_total]

        return h, w_roi


class PatchRetriever(nn.Module):
    """
    Aspect-guided retrieval from patch-level image features.
    Uses cross-attention from aspect query to flattened patch tokens.
    """

    def __init__(
        self,
        d_h: int = LLM_HIDDEN,
        num_heads: int = IMG_RETRIEVER_HEADS,
    ):
        super().__init__()
        self.attn = _CrossAttention(d_h, num_heads)

    def forward(
        self,
        q: torch.Tensor,
        H_patch: torch.Tensor,
        patch_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            q: aspect query. Shape: [B, D_h]
            H_patch: patch tokens. Shape: [B, M*P, D_h]
            patch_mask: 1=valid, 0=pad. Shape: [B, M*P]

        Returns:
            h_patch_a: weighted patch evidence. Shape: [B, D_h]
            w_patch: per-patch relevance weights. Shape: [B, M*P]
        """
        h, attn_weights = self.attn(q, H_patch, H_patch, patch_mask)

        if patch_mask is not None:
            patch_mask = patch_mask.to(attn_weights.device)
            attn_weights = attn_weights.masked_fill(patch_mask == 0, 0.0)

        denom = attn_weights.sum(dim=1, keepdim=True).clamp_min(1e-6)
        w_patch = attn_weights / denom  # [B, M*P]

        return h, w_patch


class GatedFusion(nn.Module):
    """
    Learnable gated fusion combining text, image, and ROI evidence.
    Each modality has an independent gate; outputs a single fused representation.
    """

    def __init__(self, d_h: int = LLM_HIDDEN, mult: int = FUSION_GATE_HIDDEN_MULT):
        super().__init__()
        self.d_h = d_h
        hidden = d_h * mult

        self.gate_txt = nn.Linear(hidden, d_h)
        self.gate_img = nn.Linear(hidden, d_h)
        self.gate_roi = nn.Linear(hidden, d_h)

        self.gate_bias = nn.Parameter(torch.zeros(d_h))

        self.fuse_norm = nn.LayerNorm(d_h)

    def forward(self, evidence: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Fuse the supplied text, image, and/or ROI evidence vectors.

        Args:
            evidence: mapping of active modality names (text, image, roi) to
                evidence tensors, each with shape [B, D_h].

        Returns:
            h_fuse: fused representation. Shape: [B, D_h]
        """
        valid_keys = {"text", "image", "roi"}
        if not evidence:
            raise ValueError("GatedFusion requires at least one evidence tensor.")
        unknown_keys = set(evidence).difference(valid_keys)
        if unknown_keys:
            raise ValueError(f"Unknown evidence sources: {sorted(unknown_keys)}")
        if len(evidence) == 1:
            return next(iter(evidence.values()))

        first_evidence = next(iter(evidence.values()))
        placeholders = {
            key: evidence.get(key, torch.zeros_like(first_evidence))
            for key in ("text", "image", "roi")
        }
        concat = torch.cat(
            [placeholders["text"], placeholders["image"], placeholders["roi"]], dim=-1
        )
        gates = {
            "text": torch.sigmoid(self.gate_txt(concat) + self.gate_bias),
            "image": torch.sigmoid(self.gate_img(concat) + self.gate_bias),
            "roi": torch.sigmoid(self.gate_roi(concat) + self.gate_bias),
        }
        h_fuse = sum(gates[key] * value for key, value in evidence.items())
        return self.fuse_norm(h_fuse)
