"""Canonical modality-ablation configuration helpers."""

from collections.abc import Iterable


MODALITY_ORDER = ("text", "image", "patch", "roi")
FULL_MODALITIES = MODALITY_ORDER
DECODER_LAYOUT = MODALITY_ORDER

_APPROVED_PRESETS = {
    ("text", "patch"): "text,patch",
    ("text", "image", "patch"): "text,image,patch",
    ("text", "roi"): "text,roi",
    ("image", "patch", "roi"): "image,patch,roi",
    FULL_MODALITIES: "full",
}


def _normalize_modalities(value: str | Iterable[str]) -> tuple[str, ...]:
    if isinstance(value, str):
        if value.strip().lower() == "full":
            return FULL_MODALITIES
        items = tuple(part.strip() for part in value.split(","))
    else:
        try:
            items = tuple(value)
        except TypeError as exc:
            raise ValueError("modalities must be a preset string or iterable") from exc

    if not items or any(not isinstance(item, str) or not item for item in items):
        raise ValueError("modalities must contain non-empty modality names")
    if len(set(items)) != len(items):
        raise ValueError("modalities must not contain duplicates")
    unknown = set(items).difference(MODALITY_ORDER)
    if unknown:
        raise ValueError(f"unknown modalities: {sorted(unknown)}")

    enabled = tuple(modality for modality in MODALITY_ORDER if modality in items)
    if enabled not in _APPROVED_PRESETS:
        raise ValueError(f"unsupported modality combination: {enabled}")
    return enabled


def resolve_modality_config(value: str | Iterable[str]) -> dict[str, object]:
    """Resolve an approved modality selection into immutable canonical metadata."""
    enabled = _normalize_modalities(value)
    disabled = tuple(modality for modality in MODALITY_ORDER if modality not in enabled)
    return {
        "preset": _APPROVED_PRESETS[enabled],
        "enabled": enabled,
        "disabled": disabled,
        "decoder_layout": DECODER_LAYOUT,
        "inactive_decoder_tokens_masked": tuple(
            modality in disabled for modality in DECODER_LAYOUT
        ),
    }


def modality_configs_match(expected, actual) -> bool:
    """Return whether two modality selections/configurations resolve identically."""
    try:
        expected_enabled = (
            expected["enabled"] if isinstance(expected, dict) else expected
        )
        actual_enabled = actual["enabled"] if isinstance(actual, dict) else actual
        return _normalize_modalities(expected_enabled) == _normalize_modalities(actual_enabled)
    except (KeyError, TypeError, ValueError):
        return False
