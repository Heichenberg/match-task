#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from matching.engine import run_matching


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run UAV / satellite matching with a pluggable matcher.")
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional YAML/JSON experiment config containing dataset, preprocess, model, and output sections.",
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=None,
        help="Absolute path to the dataset root containing drone/ and satellite/ subfolders.",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Model name to use for matching. Available names are registered in matching.registry.",
    )
    parser.add_argument(
        "--model-config",
        type=Path,
        default=None,
        help="Optional JSON file containing model-specific configuration.",
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=None,
        help="Optional model weights file path.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory where per-pair matching results are written.",
    )
    parser.add_argument(
        "--preprocess-config",
        type=Path,
        default=None,
        help="Optional JSON file containing preprocessing settings.",
    )
    return parser.parse_args()


def load_json_path(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_config_path(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    with path.open("r", encoding="utf-8") as handle:
        if path.suffix.lower() in {".yaml", ".yml"}:
            try:
                import yaml

                return yaml.safe_load(handle) or {}
            except ModuleNotFoundError:
                handle.seek(0)
                return parse_simple_yaml(handle.read())
        return json.load(handle)


def parse_simple_yaml(text: str) -> dict[str, Any]:
    result: dict[str, Any] = {}
    stack: list[tuple[int, dict[str, Any]]] = [(-1, result)]
    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip(" "))
        stripped = line.strip()
        if ":" not in stripped:
            raise ValueError(f"Unsupported YAML line: {raw_line}")
        key, value = stripped.split(":", 1)
        key = key.strip()
        value = value.strip()
        while stack and indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]
        if value == "":
            child: dict[str, Any] = {}
            parent[key] = child
            stack.append((indent, child))
        else:
            parent[key] = parse_scalar(value)
    return result


def parse_scalar(value: str) -> Any:
    lowered = value.lower()
    if lowered in {"null", "none", "~"}:
        return None
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        return value.strip("\"'")


if __name__ == "__main__":
    args = parse_args()
    experiment_config = load_config_path(args.config)
    dataset_config = dict(experiment_config.get("dataset", {}))
    model_section = dict(experiment_config.get("model", {}))
    output_config = dict(experiment_config.get("output", {}))
    preprocess_config = dict(experiment_config.get("preprocess", {}))

    model_config = dict(model_section.get("options", {}))
    model_config.update(load_json_path(args.model_config))
    preprocess_config.update(load_json_path(args.preprocess_config))

    dataset_root = args.dataset_root or dataset_config.get("root")
    model_name = args.model or model_section.get("name")
    weights = args.weights or model_section.get("weights")
    output_dir = args.output_dir or output_config.get("dir")

    if dataset_root is None:
        raise SystemExit("Missing dataset root. Provide --dataset-root or dataset.root in --config.")
    if model_name is None:
        raise SystemExit("Missing model name. Provide --model or model.name in --config.")

    output_path = run_matching(
        dataset_root=str(dataset_root),
        model_name=str(model_name),
        model_config=model_config,
        weights=str(weights) if weights else None,
        output_dir=str(output_dir) if output_dir else None,
        preprocessing=preprocess_config,
        dataset_config=dataset_config,
        output_config=output_config,
    )
    print(f"Matching finished. Results written to: {output_path}")
