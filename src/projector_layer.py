from typing import Optional

import torch
import torch.nn as nn

import src.config as _cfg
from src.config import LLM_HIDDEN, VIT_HIDDEN

DROPOUT = getattr(_cfg, "DROPOUT", 0.2)
NUM_ASPECTS = getattr(_cfg, "NUM_ASPECTS", 6)
NUM_ROI_LABEL_TYPES = getattr(_cfg, "NUM_ROI_LABEL_TYPES", NUM_ASPECTS + 1)


class MLPProjector(nn.Module):
    def __init__(
        self,
        d_v: int = VIT_HIDDEN,
        d_h: int = LLM_HIDDEN,
        dropout: float = DROPOUT,
    ):
        super().__init__()
        self.fc1 = nn.Linear(d_v, d_h)
        self.act = nn.GELU()
        self.drop1 = nn.Dropout(dropout)
        self.fc2 = nn.Linear(d_h, d_h)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, patch_tokens: torch.Tensor) -> torch.Tensor:
        B, M, P, D_v = patch_tokens.shape
        patch_flat = patch_tokens.reshape(B * M, P, D_v)
        patch_proj = self.drop1(self.act(self.fc1(patch_flat)))
        patch_proj = self.drop2(self.fc2(patch_proj))
        return patch_proj.reshape(B, M, P, -1)


class RoIProjector(nn.Module):
    def __init__(
        self,
        d_v: int = VIT_HIDDEN,
        d_h: int = LLM_HIDDEN,
        dropout: float = DROPOUT,
    ):
        super().__init__()
        self.label_embed = nn.Embedding(
            NUM_ROI_LABEL_TYPES, d_v, padding_idx=NUM_ASPECTS
        )
        nn.init.normal_(self.label_embed.weight, std=0.02)
        with torch.no_grad():
            self.label_embed.weight[NUM_ASPECTS].zero_()
        self.fc1 = nn.Linear(d_v, d_h)
        self.act = nn.GELU()
        self.drop1 = nn.Dropout(dropout)
        self.fc2 = nn.Linear(d_h, d_h)
        self.drop2 = nn.Dropout(dropout)

    def forward(
        self,
        roi_img_seq: torch.Tensor,
        roi_label_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x = roi_img_seq
        if roi_label_ids is not None:
            lbl_emb = self.label_embed(roi_label_ids.to(device=x.device)).to(dtype=x.dtype)
            x = x + lbl_emb
        B, M, K, D_v = x.shape
        roi_flat = x.reshape(B * M, K, D_v)
        roi_proj = self.drop1(self.act(self.fc1(roi_flat)))
        roi_proj = self.drop2(self.fc2(roi_proj))
        return roi_proj.reshape(B, M, K, -1)
