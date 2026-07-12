from src.config import (
    ASPECT_LABELS,
    NUM_ASPECTS,
    LLM_NAME,
    VIT_NAME,
    LLM_HIDDEN,
    VIT_HIDDEN,
    MAX_IMAGES,
    IMAGE_SIZE,
    MAX_TEXT_LEN,
    MAX_PATCH_TOKENS_PER_IMAGE,
    MAX_ROI_TOKENS_PER_IMAGE,
    LORA_R,
    LORA_ALPHA,
    LORA_TARGET_MODULES,
    TEXT_RETRIEVER_HEADS,
    IMG_RETRIEVER_HEADS,
    ROI_RETRIEVER_HEADS,
    PATCH_RETRIEVER_HEADS,
    LR_LORA,
    LR_OTHER,
    WEIGHT_DECAY,
    WARMUP_RATIO,
    BATCH_SIZE,
    GRADIENT_ACCUMULATION,
    MAX_EPOCHS,
    EARLY_STOPPING_PATIENCE,
    DATA_DIR,
    OUTPUT_DIR,
)

_LAZY_EXPORTS = {
    "SigLIPEncoder": ("src.vit_encoder", "SigLIPEncoder"),
    "MLPProjector": ("src.projector_layer", "MLPProjector"),
    "RoIProjector": ("src.projector_layer", "RoIProjector"),
    "AspectQuery": ("src.attention", "AspectQuery"),
    "TextRetriever": ("src.attention", "TextRetriever"),
    "ImageRetriever": ("src.attention", "ImageRetriever"),
    "RoiRetriever": ("src.attention", "RoiRetriever"),
    "PatchRetriever": ("src.attention", "PatchRetriever"),
    "GatedFusion": ("src.attention", "GatedFusion"),
    "MultimodalACSAModel": ("src.aspect_model", "MultimodalACSAModel"),
    "ClassificationHead": ("src.aspect_model", "ClassificationHead"),
    "MultimodalSentimentDataset": ("src.data", "MultimodalSentimentDataset"),
    "collate_fn": ("src.data", "collate_fn"),
    "build_dataloader": ("src.data", "build_dataloader"),
}


def __getattr__(name):
    if name in _LAZY_EXPORTS:
        import importlib

        module_name, attribute_name = _LAZY_EXPORTS[name]
        value = getattr(importlib.import_module(module_name), attribute_name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    name for name in globals() if not name.startswith("_")
] + list(_LAZY_EXPORTS)
