import torch
import torch.nn.functional as F

NUM_SENTIMENT_CLASSES = 4
_INVALID_ALPHA_MESSAGE = "alpha must contain four positive finite values"


def validate_alpha(alpha):
    if alpha is None:
        return None
    try:
        values = torch.as_tensor(alpha, dtype=torch.float32)
    except (TypeError, ValueError, RuntimeError) as exc:
        raise ValueError(_INVALID_ALPHA_MESSAGE) from exc
    if (
        values.ndim != 1
        or values.numel() != NUM_SENTIMENT_CLASSES
        or not torch.all(torch.isfinite(values))
        or not torch.all(values > 0)
    ):
        raise ValueError(_INVALID_ALPHA_MESSAGE)
    return values


def compute_auto_alpha(class_counts, epsilon=1.0):
    counts = torch.as_tensor(class_counts, dtype=torch.float32)
    if counts.ndim != 1 or counts.numel() != NUM_SENTIMENT_CLASSES:
        raise ValueError("class_counts must contain four values")
    if not torch.isfinite(counts).all() or (counts < 0).any():
        raise ValueError("class_counts must be finite and non-negative")
    if (
        not isinstance(epsilon, (int, float))
        or not torch.isfinite(torch.tensor(float(epsilon)))
        or epsilon <= 0
    ):
        raise ValueError("epsilon must be a positive finite value")
    weights = 1.0 / (counts + float(epsilon))
    return weights / weights.mean()


def focal_cross_entropy(
    logits,
    targets,
    gamma=2.0,
    alpha=None,
    ignore_index=-100,
    label_smoothing=0.0,
):
    if not torch.isfinite(torch.tensor(float(gamma))) or gamma < 0:
        raise ValueError("gamma must be a non-negative finite value")
    alpha_tensor = validate_alpha(alpha)
    if logits.ndim != 2 or logits.size(1) != NUM_SENTIMENT_CLASSES:
        raise ValueError("logits must have shape [N, 4]")
    if targets.ndim != 1 or targets.size(0) != logits.size(0):
        raise ValueError("targets must have shape [N]")

    valid_rows = targets != ignore_index
    if not valid_rows.any():
        return logits.sum() * 0.0
    if gamma == 0.0 and alpha_tensor is None:
        return F.cross_entropy(
            logits,
            targets,
            ignore_index=ignore_index,
            label_smoothing=float(label_smoothing),
        )

    valid_logits = logits[valid_rows]
    valid_targets = targets[valid_rows]
    ce_loss = F.cross_entropy(
        valid_logits,
        valid_targets,
        reduction="none",
        label_smoothing=float(label_smoothing),
    )
    if float(label_smoothing) > 0.0:
        with torch.no_grad():
            probs = F.softmax(valid_logits.float(), dim=-1)
            p_t = probs.gather(1, valid_targets.unsqueeze(1)).squeeze(1).clamp(1e-6, 1.0)
        p_t = p_t.to(dtype=ce_loss.dtype)
    else:
        p_t = torch.exp(-ce_loss)

    loss = (1.0 - p_t).pow(float(gamma)) * ce_loss
    if alpha_tensor is not None:
        loss = loss * alpha_tensor.to(device=logits.device, dtype=loss.dtype)[valid_targets]
    return loss.mean()


__all__ = [
    "NUM_SENTIMENT_CLASSES",
    "validate_alpha",
    "compute_auto_alpha",
    "focal_cross_entropy",
]
