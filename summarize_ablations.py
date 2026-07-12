#!/usr/bin/env python
"""Summarize modality-ablation artifacts without changing the source runs.

Example:
    python summarize_ablations.py --glob "outputs_*"
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable


METRIC_KEYS = (
    "f1_macro",
    "f1_weighted",
    "precision",
    "recall",
    "accuracy",
)
RESULT_FILES = (("dev", "dev_result.json"), ("test", "test_result.json"))


def warn(message: str) -> None:
    print(f"WARNING: {message}", file=sys.stderr)


def expand_run_paths(patterns: Iterable[str], directories: Iterable[str]) -> list[Path]:
    """Resolve paths supplied directly or through globs, deterministically."""
    paths: set[Path] = set()
    for directory in directories:
        paths.add(Path(directory))
    for pattern in patterns:
        paths.update(Path(match) for match in glob.glob(pattern))
    return sorted(paths, key=lambda path: str(path.resolve()))


def load_result(path: Path) -> dict[str, Any] | None:
    try:
        with path.open(encoding="utf-8") as result_file:
            value = json.load(result_file)
    except (OSError, json.JSONDecodeError) as error:
        warn(f"skipping malformed result artifact {path}: {error}")
        return None
    if not isinstance(value, dict):
        warn(f"skipping non-object result artifact {path}")
        return None
    return value


def flatten_metrics(result: dict[str, Any], split: str) -> dict[str, Any]:
    """Normalize split-specific, overall, and bare result metric keys."""
    metrics: dict[str, Any] = {}
    for key in METRIC_KEYS:
        for result_key in (f"{split}_{key}", f"overall_{key}", key):
            value = result.get(result_key)
            if value is not None:
                metrics[key] = value
                break

    per_aspect = result.get("per_aspect")
    if isinstance(per_aspect, dict):
        for aspect, aspect_metrics in sorted(per_aspect.items()):
            if isinstance(aspect_metrics, dict) and "f1_macro" in aspect_metrics:
                metrics[f"aspect.{aspect}.f1_macro"] = aspect_metrics["f1_macro"]
    return metrics


def collect_runs(run_paths: Iterable[Path]) -> list[dict[str, Any]]:
    """Read valid run artifacts and retain development/test metrics separately."""
    rows: list[dict[str, Any]] = []
    for run_path in run_paths:
        if not run_path.is_dir():
            warn(f"skipping non-directory run path {run_path}")
            continue

        results: dict[str, dict[str, Any]] = {}
        for split, filename in RESULT_FILES:
            result = load_result(run_path / filename) if (run_path / filename).is_file() else None
            if result is not None:
                results[split] = result
        if "dev" not in results:
            warn(f"skipping {run_path}: dev_result.json is missing or invalid")
            continue

        modality_config = results["dev"].get("modality_config")
        if not isinstance(modality_config, dict) or not isinstance(modality_config.get("preset"), str):
            warn(f"skipping {run_path}: dev_result.json lacks a valid modality_config.preset")
            continue

        test_config = results.get("test", {}).get("modality_config")
        if test_config is not None and test_config != modality_config:
            warn(f"skipping test_result.json in {run_path}: modality_config differs from dev_result.json")
            results.pop("test")

        row: dict[str, Any] = {
            "run_dir": str(run_path),
            "preset": modality_config["preset"],
            "enabled": list(modality_config.get("enabled", [])),
        }
        for split, result in results.items():
            for key, value in flatten_metrics(result, split).items():
                row[f"{split}_{key}"] = value
        rows.append(row)
    return sorted(rows, key=lambda row: (row["preset"], row["run_dir"]))


def group_by_preset(rows: Iterable[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row["preset"]].append(row)
    return {preset: grouped[preset] for preset in sorted(grouped)}


def csv_columns(rows: Iterable[dict[str, Any]]) -> list[str]:
    rows = list(rows)
    known = ["preset", "run_dir", "enabled"]
    dynamic = sorted({key for row in rows for key in row if key not in known})
    return known + dynamic


def write_json(path: Path, rows: list[dict[str, Any]]) -> None:
    payload = {"runs": rows, "by_preset": group_by_preset(rows)}
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    columns = csv_columns(rows)
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            csv_row = dict(row)
            csv_row["enabled"] = ",".join(csv_row["enabled"])
            writer.writerow(csv_row)


def write_markdown(path: Path, rows: list[dict[str, Any]]) -> None:
    columns = csv_columns(rows)
    lines = [
        "# Modality ablation summary",
        "",
        "Rows are grouped by modality preset and retain development and test metrics separately.",
        "Do not use test metrics to select an experiment.",
        "",
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in rows:
        values = []
        for column in columns:
            value = row.get(column, "")
            if isinstance(value, list):
                value = ", ".join(value)
            values.append(str(value).replace("|", "\\|"))
        lines.append("| " + " | ".join(values) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", nargs="*", help="Output directories to summarize.")
    parser.add_argument("--glob", dest="globs", action="append", default=[], help="Glob matching output directories; repeatable.")
    parser.add_argument("--output-dir", type=Path, default=Path("."), help="Directory for JSON, CSV, and Markdown summaries.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    run_paths = expand_run_paths(args.globs, args.directories)
    if not run_paths:
        warn("no output directories matched")
        return 1

    rows = collect_runs(run_paths)
    if not rows:
        warn("no valid ablation results found")
        return 1

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / "ablation_summary.json", rows)
    write_csv(args.output_dir / "ablation_summary.csv", rows)
    write_markdown(args.output_dir / "ablation_summary.md", rows)
    print(f"Wrote summaries for {len(rows)} run(s) to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
