import ast
import types
from pathlib import Path
from types import SimpleNamespace

import pytest


TRAINING_PATH = Path(__file__).resolve().parents[1] / "training.py"
ASPECT_MODEL_PATH = Path(__file__).resolve().parents[1] / "src" / "aspect_model.py"


def load_loss_helpers():
    source = TRAINING_PATH.read_text(encoding="utf-8")
    module = ast.parse(source)
    selected = [
        node
        for node in module.body
        if isinstance(node, ast.FunctionDef)
        and node.name in {"count_expanded_sentiment_targets", "resolve_loss_config"}
    ]
    namespace = {
        "NUM_ASPECTS": 6,
        "compute_auto_alpha": lambda counts: [float(count) for count in counts],
        "validate_alpha": lambda alpha: alpha if len(alpha) == 4 else (_ for _ in ()).throw(ValueError("expected 4 weights")),
    }
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(TRAINING_PATH), "exec"), namespace)
    return namespace


class DatasetStub:
    def __init__(self):
        self.samples = ["first", "second"]
        self.labels = {
            "first": {0: 1, 3: 2},
            "second": {5: 3},
        }

    def _get_aspect_label(self, sample):
        return self.labels[sample]


def test_count_expanded_sentiment_targets_counts_missing_as_zero_for_all_slots():
    helpers = load_loss_helpers()

    counts = helpers["count_expanded_sentiment_targets"]([{0: 2, 4: 3}, {1: 1}])

    assert counts == [9, 1, 1, 1]


def test_resolve_loss_config_computes_auto_alpha_from_expanded_targets():
    helpers = load_loss_helpers()
    args = SimpleNamespace(loss_type="focal", focal_gamma=2.0, focal_alpha="auto", aux_loss_weight=0.1)

    config = helpers["resolve_loss_config"](DatasetStub(), args)

    assert config == {
        "type": "focal",
        "gamma": 2.0,
        "alpha": [9.0, 1.0, 1.0, 1.0],
        "class_counts": [9, 1, 1, 1],
        "aux_loss_weight": 0.1,
    }


def test_resolve_loss_config_validates_custom_alpha():
    helpers = load_loss_helpers()
    args = SimpleNamespace(loss_type="ce", focal_gamma=0.0, focal_alpha="0.1,0.2,0.3", aux_loss_weight=0.0)

    with pytest.raises(ValueError, match="expected 4 weights"):
        helpers["resolve_loss_config"](DatasetStub(), args)


def test_model_default_loss_config_is_ce_safe_without_initializing_backbones():
    module = ast.parse(ASPECT_MODEL_PATH.read_text(encoding="utf-8"))
    model = next(
        node for node in module.body
        if isinstance(node, ast.ClassDef) and node.name == "MultimodalACSAModel"
    )
    initializer = next(
        node for node in model.body
        if isinstance(node, ast.FunctionDef) and node.name == "__init__"
    )
    default_config = next(
        node.value for node in initializer.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "default_loss_config" for target in node.targets)
    )

    values = {
        key.value: value.value
        for key, value in zip(default_config.keys, default_config.values)
        if isinstance(key, ast.Constant) and isinstance(value, ast.Constant)
    }

    assert values["type"] == "ce"
    assert values["alpha"] is None
