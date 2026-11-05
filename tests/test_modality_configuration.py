import ast
import unittest

from src.modalities import (
    DECODER_LAYOUT,
    FULL_MODALITIES,
    MODALITY_ORDER,
    modality_configs_match,
    resolve_modality_config,
)


class ModalityConfigurationTests(unittest.TestCase):
    def test_constants_define_canonical_decoder_order(self):
        self.assertEqual(MODALITY_ORDER, ("text", "image", "patch", "roi"))
        self.assertEqual(FULL_MODALITIES, MODALITY_ORDER)
        self.assertEqual(DECODER_LAYOUT, MODALITY_ORDER)

    def test_resolves_all_approved_presets(self):
        expected = {
            "text,patch": ("text", "patch"),
            "text,image,patch": ("text", "image", "patch"),
            "text,roi": ("text", "roi"),
            "image,patch,roi": ("image", "patch", "roi"),
            "full": FULL_MODALITIES,
        }

        for value, enabled in expected.items():
            with self.subTest(value=value):
                config = resolve_modality_config(value)
                self.assertEqual(config["enabled"], enabled)
                self.assertEqual(config["disabled"], tuple(
                    modality for modality in MODALITY_ORDER if modality not in enabled
                ))
                self.assertIn("preset", config)
                self.assertEqual(config["decoder_layout"], DECODER_LAYOUT)
                self.assertEqual(
                    config["inactive_decoder_tokens_masked"],
                    tuple(modality not in enabled for modality in DECODER_LAYOUT),
                )

    def test_normalizes_iterables_to_canonical_order(self):
        config = resolve_modality_config(["patch", "text"])
        self.assertEqual(config["enabled"], ("text", "patch"))
        self.assertEqual(config["preset"], "text,patch")
        self.assertTrue(modality_configs_match("text,patch", config))
        self.assertTrue(modality_configs_match(config, ["text", "patch"]))

    def test_rejects_empty_duplicate_unknown_and_unapproved_combinations(self):
        invalid_values = (
            "",
            [],
            "text,text",
            ["text", "text"],
            "audio",
            ["text", "audio"],
            "text,image",
            "image,roi",
            "full,text",
        )
        for value in invalid_values:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    resolve_modality_config(value)

    def test_configs_match_requires_same_canonical_modalities(self):
        self.assertTrue(modality_configs_match("full", FULL_MODALITIES))
        self.assertFalse(modality_configs_match("text,patch", "text,image,patch"))
        self.assertFalse(modality_configs_match("text,patch", {"enabled": ("text", "roi")}))
        self.assertFalse(modality_configs_match("text,patch", "not-a-config"))


class TrainingConstructionRegressionTests(unittest.TestCase):
    def test_training_passes_enabled_modalities_not_metadata_mapping(self):
        from pathlib import Path

        source = (Path(__file__).resolve().parents[1] / "training.py").read_text(
            encoding="utf-8"
        )

        self.assertNotIn("modalities=modality_config,", source)
        self.assertEqual(source.count('modalities=modality_config["enabled"],'), 3)


class FullModalityInitializationRegressionTests(unittest.TestCase):
    def test_full_projectors_preserve_pre_modality_construction_order(self):
        from pathlib import Path

        source = (Path(__file__).resolve().parents[1] / "src" / "aspect_model.py").read_text(
            encoding="utf-8"
        )
        module = ast.parse(source)
        model = next(
            node for node in module.body
            if isinstance(node, ast.ClassDef) and node.name == "MultimodalACSAModel"
        )
        initializer = next(
            node for node in model.body
            if isinstance(node, ast.FunctionDef) and node.name == "__init__"
        )
        projector_assignments = [
            target.attr
            for node in ast.walk(initializer)
            if isinstance(node, ast.Assign)
            for target in node.targets
            if isinstance(target, ast.Attribute)
            and target.attr in {"mlp_projector", "roi_projector", "img_sum_projector"}
        ]

        self.assertEqual(
            projector_assignments,
            ["mlp_projector", "roi_projector", "img_sum_projector"],
        )
