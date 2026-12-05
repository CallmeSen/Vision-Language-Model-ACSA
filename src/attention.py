from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

import src.config as _cfg
from src.config import (
    FUSION_GATE_HIDDEN_MULT,
    IMG_RETRIEVER_HEADS,
    LLM_HIDDEN,
    NUM_ASPECTS,
    ROI_RETRIEVER_HEADS,
    TEXT_RETRIEVER_HEADS,
)

DROPOUT = getattr(_cfg, "DROPOUT", 0.2)


class AspectQuery(nn.Module):
    def __init__(self, d_h: int = LLM_HIDDEN, num_aspects: int = NUM_ASPECTS):
        super().__init__()
        self.embed = nn.Embedding(num_aspects, d_h)
        nn.init.normal_(self.embed.weight, std=0.02)

    def forward(self, aspect_idx: int) -> torch.Tensor:
        return self.embed(aspect_idx)

    def all_queries(self) -> torch.Tensor:
        return self.embed.weight


class _CrossAttention(nn.Module):
    def __init__(self, d_h: int, num_heads: int, dropout: float = DROPOUT):
        super().__init__()
        assert d_h % num_heads == 0, f"d_h={d_h} not divisible by num_heads={num_heads}"
        self.d_h = d_h
        self.num_heads = num_heads
        self.head_dim = d_h // num_heads

        self.q_proj = nn.Linear(d_h, d_h)
        self.k_proj = nn.Linear(d_h, d_h)
        self.v_proj = nn.Linear(d_h, d_h)
        self.o_proj = nn.Linear(d_h, d_h)
        self.attn_drop = nn.Dropout(dropout)
        self.out_drop = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_h)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B = k.size(0)
        H = self.num_heads
        D = self.head_dim

        if q.dim() == 2:
            q = q.unsqueeze(1)

        q = self.q_proj(q)
        k = self.k_proj(k)
        v = self.v_proj(v)

        q = q.view(B, -1, H, D).transpose(1, 2)
        k = k.view(B, -1, H, D).transpose(1, 2)
        v = v.view(B, -1, H, D).transpose(1, 2)

        scale = D ** -0.5
        attn = (q * scale) @ k.transpose(-2, -1)

        empty_rows = None
        if mask is not None:
            valid_mask = mask.to(device=q.device, dtype=torch.bool)
            empty_rows = ~valid_mask.any(dim=-1)
            expanded_mask = valid_mask.unsqueeze(1).unsqueeze(1)
            attn = attn.masked_fill(~expanded_mask, float("-inf"))
            attn = attn.masked_fill(empty_rows[:, None, None, None], 0.0)

        attn_weights = F.softmax(attn, dim=-1)
        if mask is not None:
            attn_weights = attn_weights.masked_fill(
                ~valid_mask.unsqueeze(1).unsqueeze(1), 0.0
            )
        attn_weights_dropped = self.attn_drop(attn_weights)
        out = attn_weights_dropped @ v

        out = out.transpose(1, 2).contiguous().view(B, 1, H * D).squeeze(1)

        out = self.norm(self.out_drop(self.o_proj(out)))
        if empty_rows is not None:
            out = out.masked_fill(empty_rows.unsqueeze(-1), 0.0)

        attn_weights_avg = attn_weights.squeeze(2).mean(dim=1)
        return out, attn_weights_avg


class TextRetriever(nn.Module):
    def __init__(
        self,
        d_h: int = LLM_HIDDEN,
        num_heads: int = TEXT_RETRIEVER_HEADS,
        dropout: float = DROPOUT,
    ):
        super().__init__()
        self.attn = _CrossAttention(d_h, num_heads, dropout=dropout)

    def forward(
        self,
        q: torch.Tensor,
        H_txt: torch.Tensor,
        text_mask: torch.Tensor,
    ) -> torch.Tensor:
        h, _ = self.attn(q, H_txt, H_txt, text_mask)
        return h


class ImageRetriever(nn.Module):
    def __init__(
        self,
        d_h: int = LLM_HIDDEN,
        num_heads: int = IMG_RETRIEVER_HEADS,
        dropout: float = DROPOUT,
    ):
        super().__init__()
        self.attn = _CrossAttention(d_h, num_heads, dropout=dropout)

    def forward(
        self,
        q: torch.Tensor,
        G_img: torch.Tensor,
        img_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h, attn_weights = self.attn(q, G_img, G_img, img_mask)

        if img_mask is not None:
            img_mask = img_mask.to(attn_weights.device)
            attn_weights = attn_weights.masked_fill(img_mask == 0, 0.0)

        denom = attn_weights.sum(dim=1, keepdim=True).clamp_min(1e-6)
        w_img = attn_weights / denom
        return h, w_img


class RoiRetriever(nn.Module):
    def __init__(
        self,
        d_h: int = LLM_HIDDEN,
        num_heads: int = ROI_RETRIEVER_HEADS,
        dropout: float = DROPOUT,
    ):
        super().__init__()
        self.attn = _CrossAttention(d_h, num_heads, dropout=dropout)

    def forward(
        self,
        q: torch.Tensor,
        R_roi: torch.Tensor,
        roi_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h, attn_weights = self.attn(q, R_roi, R_roi, roi_mask)

        if roi_mask is not None:
            roi_mask = roi_mask.to(attn_weights.device)
            attn_weights = attn_weights.masked_fill(roi_mask == 0, 0.0)

        denom = attn_weights.sum(dim=1, keepdim=True).clamp_min(1e-6)
        w_roi = attn_weights / denom
        return h, w_roi


class PatchRetriever(nn.Module):
    def __init__(
        self,
        d_h: int = LLM_HIDDEN,
        num_heads: int = IMG_RETRIEVER_HEADS,
        dropout: float = DROPOUT,
    ):
        super().__init__()
        self.attn = _CrossAttention(d_h, num_heads, dropout=dropout)

    def forward(
        self,
        q: torch.Tensor,
        H_patch: torch.Tensor,
        patch_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h, attn_weights = self.attn(q, H_patch, H_patch, patch_mask)

        if patch_mask is not None:
            patch_mask = patch_mask.to(attn_weights.device)
            attn_weights = attn_weights.masked_fill(patch_mask == 0, 0.0)

        denom = attn_weights.sum(dim=1, keepdim=True).clamp_min(1e-6)
        w_patch = attn_weights / denom
        return h, w_patch


class GatedFusion(nn.Module):
    def __init__(
        self,
        d_h: int = LLM_HIDDEN,
        mult: int = FUSION_GATE_HIDDEN_MULT,
        dropout: float = DROPOUT,
    ):
        super().__init__()
        self.d_h = d_h
        hidden = d_h * mult

        self.in_drop = nn.Dropout(dropout)
        self.gate_txt = nn.Linear(hidden, d_h)
        self.gate_img = nn.Linear(hidden, d_h)
        self.gate_roi = nn.Linear(hidden, d_h)

        self.gate_bias = nn.Parameter(torch.zeros(d_h))
        self.out_drop = nn.Dropout(dropout)
        self.fuse_norm = nn.LayerNorm(d_h)

    def forward(self, evidence: Dict[str, torch.Tensor]) -> torch.Tensor:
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
        concat = self.in_drop(
            torch.cat(
                [placeholders["text"], placeholders["image"], placeholders["roi"]],
                dim=-1,
            )
        )
        gates = {
            "text": torch.sigmoid(self.gate_txt(concat) + self.gate_bias),
            "image": torch.sigmoid(self.gate_img(concat) + self.gate_bias),
            "roi": torch.sigmoid(self.gate_roi(concat) + self.gate_bias),
        }
        h_fuse = sum(gates[key] * value for key, value in evidence.items())
        return self.fuse_norm(self.out_drop(h_fuse))
