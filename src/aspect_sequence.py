"""
Aspect-specific sequence builder for the ACSA model.

Each aspect gets a short fixed-length sequence of 5 semantic tokens:
    [ASP_a]  — the aspect query embedding
    [TXT_EVI_a] — text evidence retrieved for aspect a
    [IMG_EVI_a] — image evidence retrieved for aspect a
    [ROI_EVI_a] — ROI evidence retrieved for aspect a
    [FUSE_a]  — gated fusion of the three evidence streams

All 5 tokens are pre-computed vectors [D_h] that are simply stacked and fed
as inputs_embeds to the LLM decoder. No tokenizer involvement.
"""

import torch
from typing import Tuple


_EVIDENCE_TOKENS = ("text", "image", "patch", "roi")


def build_aspect_sequence(
    asp: torch.Tensor,
    txt_evi: torch.Tensor,
    img_evi: torch.Tensor,
    roi_evi: torch.Tensor,
    fuse: torch.Tensor,
    device: torch.device,
    active_evidence: set[str],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Stack 5 aspect-specific tokens into a sequence for the LLM decoder.

    Args:
        asp:             aspect query embedding. Shape: [B, D_h]
        txt_evi:         text evidence vector. Shape: [B, D_h]
        img_evi:         combined image/patch evidence vector. Shape: [B, D_h]
        roi_evi:         ROI evidence vector. Shape: [B, D_h]
        fuse:            fused evidence vector. Shape: [B, D_h]
        device:          torch device
        active_evidence: enabled evidence sources from text, image, patch, roi

    Returns:
        seq:       stacked sequence. Shape: [B, 5, D_h]
        mask:      attention mask. Shape: [B, 5]
        position:  position ids. Shape: [B, 5]
    """
    unknown_evidence = active_evidence.difference(_EVIDENCE_TOKENS)
    if unknown_evidence:
        raise ValueError(f"Unknown evidence sources: {sorted(unknown_evidence)}")

    txt_token = txt_evi if "text" in active_evidence else torch.zeros_like(txt_evi)
    img_token = img_evi if {"image", "patch"}.intersection(active_evidence) else torch.zeros_like(img_evi)
    roi_token = roi_evi if "roi" in active_evidence else torch.zeros_like(roi_evi)
    seq = torch.stack([asp, txt_token, img_token, roi_token, fuse], dim=1)
    mask_values = [1, "text" in active_evidence, bool({"image", "patch"}.intersection(active_evidence)), "roi" in active_evidence, 1]
    mask = torch.tensor(mask_values, dtype=torch.long, device=device).unsqueeze(0).expand(seq.size(0), -1)
    position = torch.arange(5, device=device).unsqueeze(0).expand(seq.size(0), -1)
    return seq, mask, position
