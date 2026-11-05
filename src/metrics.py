"""Canonical evaluation metrics for multi-aspect sentiment classification."""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
)

from src.config import ASPECT_LABELS


SENTIMENT_LABELS = ("Irrelative", "Negative", "Neutral", "Positive")
CLASS_IDS = tuple(range(len(SENTIMENT_LABELS)))
SELECTION_METRIC = "mean_aspect_macro_f1"
METRIC_CONFIG = {
    "selection_metric": SELECTION_METRIC,
    "pooled_macro_f1": "Macro-F1 over all review-aspect labels pooled together.",
    "mean_aspect_macro_f1": (
        "Unweighted mean of per-aspect macro-F1; each macro-F1 uses labels "
        "present in that aspect's targets or predictions."
    ),
    "per_class_metrics": (
        "Always ordered by class ID 0..3; labels absent from both targets and "
        "predictions have score 0 and support 0."
    ),
    "class_ids": list(CLASS_IDS),
    "class_names": list(SENTIMENT_LABELS),
    "zero_division": 0,
}


def reshape_sample_major(logits, targets, batch_size: int):
    """Restore flattened model outputs to review-major [B, aspect, class] order."""
    expected_rows = batch_size * len(ASPECT_LABELS)
    if logits.ndim != 2 or logits.size(1) != len(CLASS_IDS):
        raise ValueError("logits must have shape [batch_size × aspects, 4]")
    if targets.ndim != 1:
        raise ValueError("targets must be a flattened vector")
    if logits.size(0) != expected_rows or targets.numel() != expected_rows:
        raise ValueError("flattened logits/targets do not match batch_size × aspects")
    return (
        logits.reshape(batch_size, len(ASPECT_LABELS), -1),
        targets.reshape(batch_size, len(ASPECT_LABELS)),
    )


def checkpoint_selection_score(metrics: dict) -> float:
    """Return the configured dev score used for checkpoint selection."""
    return float(metrics[SELECTION_METRIC])


def compute_multiaspect_metrics(predictions, targets) -> dict:
    """Compute pooled and per-aspect metrics from sample-major [N, A] labels."""
    predictions = np.asarray(predictions, dtype=np.int64)
    targets = np.asarray(targets, dtype=np.int64)
    expected_aspects = len(ASPECT_LABELS)
    if predictions.ndim != 2 or predictions.shape != targets.shape:
        raise ValueError("predictions and targets must have the same [N, A] shape")
    if predictions.shape[1] != expected_aspects:
        raise ValueError(
            f"expected {expected_aspects} aspect columns, got {predictions.shape[1]}"
        )
    if predictions.shape[0] == 0:
        raise ValueError("cannot compute metrics for an empty evaluation set")

    flat_predictions = predictions.reshape(-1)
    flat_targets = targets.reshape(-1)
    pooled_macro_f1 = float(
        f1_score(flat_targets, flat_predictions, average="macro", zero_division=0)
    )
    aspect_metrics = {}
    for aspect_idx, aspect_name in enumerate(ASPECT_LABELS):
        aspect_targets = targets[:, aspect_idx]
        aspect_predictions = predictions[:, aspect_idx]
        precision_by_class, recall_by_class, f1_by_class, support_by_class = (
            precision_recall_fscore_support(
                aspect_targets,
                aspect_predictions,
                labels=CLASS_IDS,
                zero_division=0,
            )
        )
        aspect_f1 = float(
            f1_score(
                aspect_targets,
                aspect_predictions,
                average="macro",
                zero_division=0,
            )
        )
        aspect_metrics[aspect_name] = {
            "f1_macro": aspect_f1,
            "f1_weighted": float(
                f1_score(
                    aspect_targets,
                    aspect_predictions,
                    average="weighted",
                    zero_division=0,
                )
            ),
            "precision": float(
                precision_score(
                    aspect_targets,
                    aspect_predictions,
                    average="macro",
                    zero_division=0,
                )
            ),
            "recall": float(
                recall_score(
                    aspect_targets,
                    aspect_predictions,
                    average="macro",
                    zero_division=0,
                )
            ),
            "accuracy": float(accuracy_score(aspect_targets, aspect_predictions)),
            "f1_per_class": f1_by_class.tolist(),
            "per_class": {
                class_name: {
                    "precision": float(precision_by_class[class_idx]),
                    "recall": float(recall_by_class[class_idx]),
                    "f1": float(f1_by_class[class_idx]),
                    "support": int(support_by_class[class_idx]),
                }
                for class_idx, class_name in enumerate(SENTIMENT_LABELS)
            },
            "confusion_matrix": confusion_matrix(
                aspect_targets,
                aspect_predictions,
                labels=CLASS_IDS,
            ).tolist(),
        }

    return {
        "overall_f1_macro": pooled_macro_f1,
        "pooled_macro_f1": pooled_macro_f1,
        "overall_f1_weighted": float(
            f1_score(flat_targets, flat_predictions, average="weighted", zero_division=0)
        ),
        "overall_precision": float(
            precision_score(flat_targets, flat_predictions, average="macro", zero_division=0)
        ),
        "overall_recall": float(
            recall_score(flat_targets, flat_predictions, average="macro", zero_division=0)
        ),
        "overall_accuracy": float(accuracy_score(flat_targets, flat_predictions)),
        "mean_aspect_macro_f1": float(
            np.mean([metrics["f1_macro"] for metrics in aspect_metrics.values()])
        ),
        "selection_metric": SELECTION_METRIC,
        "metric_config": METRIC_CONFIG,
        "per_aspect_per_class_f1": {
            aspect_name: metrics["f1_per_class"]
            for aspect_name, metrics in aspect_metrics.items()
        },
        "per_aspect": aspect_metrics,
    }
