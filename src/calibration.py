import numpy as np
import torch

from src.config import NUM_ASPECTS

NUM_CLASSES = 4


def _macro_f1_present_classes(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Exact equivalent of sklearn f1_score(y_true, y_pred, average='macro', zero_division=0)."""
    f1s = []
    for cls_id in range(NUM_CLASSES):
        t = y_true == cls_id
        p = y_pred == cls_id
        if not (t.any() or p.any()):
            continue
        tp = int(np.logical_and(t, p).sum())
        fp = int(np.logical_and(~t, p).sum())
        fn = int(np.logical_and(t, ~p).sum())
        denom = 2 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return float(np.mean(f1s)) if f1s else 0.0


def apply_logit_calibration(logits, calibration_bias):
    """Add per-aspect, per-class calibration bias [A, 4] to logits [N, A, 4] or [N*A, 4]."""
    if calibration_bias is None:
        return logits

    if isinstance(logits, torch.Tensor):
        bias = torch.as_tensor(calibration_bias, device=logits.device, dtype=logits.dtype)
        if logits.ndim == 3:
            return logits + bias.unsqueeze(0)
        if logits.ndim == 2:
            num_aspects = bias.size(0)
            if logits.size(0) % num_aspects != 0:
                raise ValueError("Flattened logits length must be divisible by num_aspects")
            return (
                logits.reshape(-1, num_aspects, NUM_CLASSES) + bias.unsqueeze(0)
            ).reshape_as(logits)
        raise ValueError("logits must be 2D or 3D")

    arr = np.asarray(logits, dtype=np.float32)
    bias_np = np.asarray(calibration_bias, dtype=np.float32)
    if arr.ndim == 3:
        return arr + bias_np[None, :, :]
    if arr.ndim == 2:
        num_aspects = bias_np.shape[0]
        return (
            arr.reshape(-1, num_aspects, NUM_CLASSES) + bias_np[None, :, :]
        ).reshape(arr.shape)
    raise ValueError("logits must be 2D or 3D")


def fit_logit_calibration(
    dev_logits,
    dev_targets,
    max_abs_bias: float = 1.5,
    l2_penalty: float = 1e-4,
    num_rounds: int = 3,
):
    """Fit a compact [NUM_ASPECTS, 4] additive logit bias maximizing per-aspect macro-F1 on dev."""
    logits = np.asarray(dev_logits, dtype=np.float32)
    targets = np.asarray(dev_targets, dtype=np.int64)
    if logits.ndim != 3 or logits.shape[1:] != (NUM_ASPECTS, NUM_CLASSES):
        raise ValueError(f"dev_logits must have shape [N, {NUM_ASPECTS}, {NUM_CLASSES}]")
    if targets.shape != logits.shape[:2]:
        raise ValueError("dev_targets must have shape [N, NUM_ASPECTS]")

    bias = np.zeros((NUM_ASPECTS, NUM_CLASSES), dtype=np.float32)
    coarse_grid = np.linspace(-max_abs_bias, max_abs_bias, 31, dtype=np.float32)

    for asp in range(NUM_ASPECTS):
        asp_logits = logits[:, asp, :]
        asp_targets = targets[:, asp]
        b = np.zeros(NUM_CLASSES, dtype=np.float32)

        def _score(candidate_b: np.ndarray) -> float:
            preds = (asp_logits + candidate_b[None, :]).argmax(axis=-1)
            f1 = _macro_f1_present_classes(asp_targets, preds)
            return f1 - l2_penalty * float(np.sum(candidate_b ** 2))

        best_score = _score(b)

        for r in range(num_rounds):
            improved = False
            for cls_idx in range(1, NUM_CLASSES):
                if r == 0:
                    candidates = coarse_grid
                else:
                    radius = 0.25 if r == 1 else 0.08
                    candidates = np.clip(
                        b[cls_idx] + np.linspace(-radius, radius, 17, dtype=np.float32),
                        -max_abs_bias,
                        max_abs_bias,
                    )
                cur_best_val = b[cls_idx]
                for val in candidates:
                    cand = b.copy()
                    cand[cls_idx] = val
                    sc = _score(cand)
                    if sc > best_score + 1e-7:
                        best_score = sc
                        cur_best_val = float(val)
                        improved = True
                b[cls_idx] = cur_best_val
            if not improved and r >= 1:
                break

        b = b - b.mean()
        bias[asp] = b

    return bias.tolist()


__all__ = ["apply_logit_calibration", "fit_logit_calibration"]
