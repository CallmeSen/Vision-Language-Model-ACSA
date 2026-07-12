import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "summarize_ablations.py"


class AblationSummaryTests(unittest.TestCase):
    def write_result(self, directory, filename, preset, **metrics):
        metric_prefix = "dev_" if filename == "dev_result.json" else "overall_"
        payload = {
            "modality_config": {
                "preset": preset,
                "enabled": ["text", "patch"],
            },
            f"{metric_prefix}f1_macro": metrics.get("f1_macro", 0.7),
            f"{metric_prefix}f1_weighted": metrics.get("f1_weighted", 0.8),
            f"{metric_prefix}precision": metrics.get("precision", 0.6),
            f"{metric_prefix}recall": metrics.get("recall", 0.5),
            f"{metric_prefix}accuracy": metrics.get("accuracy", 0.9),
            "per_aspect": {"Food": {"f1_macro": 0.4}},
        }
        (directory / filename).write_text(json.dumps(payload), encoding="utf-8")

    def test_summarizes_dev_and_test_metrics_and_skips_invalid_runs(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            first = root / "outputs_first"
            first.mkdir()
            self.write_result(first, "dev_result.json", "text_patch", f1_macro=0.71)
            self.write_result(first, "test_result.json", "text_patch", f1_macro=0.61)

            malformed = root / "outputs_bad"
            malformed.mkdir()
            (malformed / "dev_result.json").write_text("{not json", encoding="utf-8")

            legacy = root / "outputs_legacy"
            legacy.mkdir()
            (legacy / "dev_result.json").write_text(json.dumps({"overall_f1_macro": 0.9}), encoding="utf-8")

            summary_directory = root / "summary"
            completed = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT),
                    "--glob",
                    str(root / "outputs_*"),
                    "--output-dir",
                    str(summary_directory),
                ],
                capture_output=True,
                text=True,
                check=False,
            )

            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertIn("skipping malformed result artifact", completed.stderr)
            self.assertIn("lacks a valid modality_config.preset", completed.stderr)

            result = json.loads((summary_directory / "ablation_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(len(result["runs"]), 1)
            self.assertEqual(result["runs"][0]["preset"], "text_patch")
            self.assertEqual(result["runs"][0]["dev_f1_macro"], 0.71)
            self.assertEqual(result["runs"][0]["test_f1_macro"], 0.61)
            self.assertEqual(result["by_preset"].keys(), {"text_patch"})

            with (summary_directory / "ablation_summary.csv").open(encoding="utf-8", newline="") as csv_file:
                csv_rows = list(csv.DictReader(csv_file))
            self.assertEqual(csv_rows[0]["dev_f1_macro"], "0.71")
            self.assertEqual(csv_rows[0]["test_f1_macro"], "0.61")

            markdown = (summary_directory / "ablation_summary.md").read_text(encoding="utf-8")
            self.assertIn("Do not use test metrics to select an experiment.", markdown)
            self.assertIn("dev_f1_macro", markdown)
            self.assertIn("test_f1_macro", markdown)


if __name__ == "__main__":
    unittest.main()
