"""Aggregate method output artifacts into scoring/scores.json.

Expected input shape:
{
  "experiments": {
    "experiment_name": {
      "results": {
        "method_name": {
          "metric_name": 1.23,
          "per_seed_metric": [1.0, 1.2, 1.4]
        }
      }
    }
  }
}
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import statistics
from pathlib import Path
from typing import Any


JsonDict = dict[str, Any]


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def validate_eval_imports(eval_dir: Path | None = None) -> None:
    """Ensure evaluation code remains disjoint from method implementations."""
    eval_path = eval_dir or Path(__file__).resolve().parent
    violations: list[str] = []

    for source_path in sorted(eval_path.rglob("*.py")):
        tree = ast.parse(source_path.read_text(encoding="utf-8"), filename=str(source_path))
        for node in ast.walk(tree):
            imported_roots: list[str] = []
            if isinstance(node, ast.Import):
                imported_roots = [alias.name.split(".", 1)[0] for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported_roots = [node.module.split(".", 1)[0]]

            if "method" in imported_roots:
                rel_path = source_path.relative_to(_repo_root())
                violations.append(f"{rel_path}:{node.lineno}")

    if violations:
        joined = ", ".join(violations)
        raise ValueError(f"eval code must not import method; violations: {joined}")


def _load_json(path: Path) -> JsonDict:
    try:
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON in {path}: {exc}") from exc

    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return data


def _finite_number(value: Any, context: str) -> float | int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{context} must be a numeric value, got {type(value).__name__}")
    if not math.isfinite(float(value)):
        raise ValueError(f"{context} must be finite, got {value!r}")
    return value


def _numeric_sequence(value: Any) -> list[float | int] | None:
    if not isinstance(value, list) or not value:
        return None
    numbers: list[float | int] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            return None
        if not math.isfinite(float(item)):
            return None
        numbers.append(item)
    return numbers


def _summarize_sequence(name: str, values: list[float | int]) -> JsonDict:
    mean_value = statistics.fmean(values)
    summary: JsonDict = {
        name: mean_value,
        f"{name}_n": len(values),
    }
    if len(values) > 1:
        summary[f"{name}_std"] = statistics.stdev(values)
        summary[f"{name}_min"] = min(values)
        summary[f"{name}_max"] = max(values)
    return summary


def _aggregate_metric(name: str, value: Any, context: str) -> JsonDict:
    number = None
    if not isinstance(value, bool) and isinstance(value, (int, float)):
        number = _finite_number(value, context)
    if number is not None:
        return {name: number}

    sequence = _numeric_sequence(value)
    if sequence is not None:
        return _summarize_sequence(name, sequence)

    if isinstance(value, dict) and set(value) == {"values"}:
        sequence = _numeric_sequence(value["values"])
        if sequence is not None:
            return _summarize_sequence(name, sequence)

    raise ValueError(
        f"{context} must be a finite number, a non-empty numeric list, "
        'or {"values": [...]}'
    )


def aggregate_scores(artifact: JsonDict) -> JsonDict:
    experiments = artifact.get("experiments")
    if not isinstance(experiments, dict) or not experiments:
        raise ValueError('input artifact must contain non-empty object "experiments"')

    output: JsonDict = {"experiments": {}}
    for exp_name, exp_payload in sorted(experiments.items()):
        if not isinstance(exp_name, str) or not exp_name:
            raise ValueError("experiment names must be non-empty strings")
        if not isinstance(exp_payload, dict):
            raise ValueError(f"experiments.{exp_name} must be an object")

        results = exp_payload.get("results")
        if not isinstance(results, dict) or not results:
            raise ValueError(f"experiments.{exp_name}.results must be a non-empty object")

        aggregated_results: JsonDict = {}
        for method_name, metric_dict in sorted(results.items()):
            if not isinstance(method_name, str) or not method_name:
                raise ValueError(f"method names in experiments.{exp_name}.results must be strings")
            if not isinstance(metric_dict, dict) or not metric_dict:
                raise ValueError(
                    f"experiments.{exp_name}.results.{method_name} must be a non-empty object"
                )

            aggregated_metrics: JsonDict = {}
            for metric_name, metric_value in sorted(metric_dict.items()):
                if not isinstance(metric_name, str) or not metric_name:
                    raise ValueError(
                        f"metric names in experiments.{exp_name}.results.{method_name} "
                        "must be strings"
                    )
                context = f"experiments.{exp_name}.results.{method_name}.{metric_name}"
                aggregated_metrics.update(_aggregate_metric(metric_name, metric_value, context))

            aggregated_results[method_name] = aggregated_metrics

        output["experiments"][exp_name] = {"results": aggregated_results}

    return output


def evaluate(input_path: Path, output_path: Path) -> JsonDict:
    validate_eval_imports()
    artifact = _load_json(input_path)
    scores = aggregate_scores(artifact)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(scores, handle, indent=2, sort_keys=True)
        handle.write("\n")

    return scores


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Aggregate a run results.json artifact into scoring/scores.json."
    )
    parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help="Path to a method or baseline results.json artifact.",
    )
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="Path where the aggregated scores.json should be written.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    evaluate(args.input, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
