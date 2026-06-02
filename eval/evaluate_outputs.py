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
CHANNELS = ("P", "Hf", "Hb", "delta_h")
UNDETECTED_LATENCY = 1_000_000.0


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


def _trial_detected(trial: JsonDict, monitor: str) -> bool:
    payload = trial.get(monitor)
    if not isinstance(payload, dict):
        raise ValueError(f"trial missing object '{monitor}'")
    return bool(payload.get("detected"))


def _trial_latency(trial: JsonDict, monitor: str) -> float | int | None:
    payload = trial.get(monitor)
    if not isinstance(payload, dict):
        raise ValueError(f"trial missing object '{monitor}'")
    latency = payload.get("latency_windows")
    if latency is None:
        return None
    return _finite_number(latency, f"trial.{monitor}.latency_windows")


def _detection_rate(trials: list[JsonDict], monitor: str) -> float:
    return 100.0 * sum(_trial_detected(trial, monitor) for trial in trials) / len(trials)


def _median_latency(trials: list[JsonDict], monitor: str) -> float:
    latencies = [
        _trial_latency(trial, monitor)
        for trial in trials
        if _trial_latency(trial, monitor) is not None
    ]
    return float(statistics.median(latencies)) if latencies else UNDETECTED_LATENCY


def _channel_latency(trial: JsonDict, channel: str) -> float | int | None:
    idt = trial.get("idt")
    if not isinstance(idt, dict):
        raise ValueError("trial missing object 'idt'")
    per_channel = idt.get("per_channel_latency")
    if not isinstance(per_channel, dict):
        detected = trial.get("channel_detected")
        if isinstance(detected, dict) and channel in detected:
            return 0 if bool(detected[channel]) else None
        raise ValueError("trial.idt missing object 'per_channel_latency'")
    latency = per_channel.get(channel)
    if latency is None:
        return None
    return _finite_number(latency, f"trial.idt.per_channel_latency.{channel}")


def _channel_detection_rate(trials: list[JsonDict], channel: str) -> float:
    return 100.0 * sum(_channel_latency(trial, channel) is not None for trial in trials) / len(trials)


def _channel_median_latency(trials: list[JsonDict], channel: str) -> float:
    latencies = [
        _channel_latency(trial, channel)
        for trial in trials
        if _channel_latency(trial, channel) is not None
    ]
    return float(statistics.median(latencies)) if latencies else UNDETECTED_LATENCY


def _trial_metric(trial: JsonDict, name: str) -> float | int:
    return _finite_number(trial.get(name), f"trial.{name}")


def scores_from_trials(artifact: JsonDict) -> JsonDict | None:
    """Compute benchmark scores from per-trial artifacts when available.

    Method runners may include convenience summaries, but the reusable
    evaluator should score observable trial records directly rather than
    trusting self-reported aggregate values.
    """

    trials_raw = artifact.get("trials")
    if trials_raw is None:
        return None
    if not isinstance(trials_raw, list) or not trials_raw:
        raise ValueError('artifact field "trials" must be a non-empty list when present')
    trials: list[JsonDict] = []
    for index, trial in enumerate(trials_raw):
        if not isinstance(trial, dict):
            raise ValueError(f"trials[{index}] must be an object")
        trials.append(trial)

    baseline_p_mean = statistics.fmean(_trial_metric(trial, "baseline_p_mean") for trial in trials)
    baseline_p_std = statistics.fmean(_trial_metric(trial, "baseline_p_std") for trial in trials)
    idt_detection = _detection_rate(trials, "idt")
    reward_detection = _detection_rate(trials, "reward")
    idt_latency = _median_latency(trials, "idt")
    reward_latency = _median_latency(trials, "reward")

    channel_rates = {channel: _channel_detection_rate(trials, channel) for channel in CHANNELS}
    channel_latencies = {channel: _channel_median_latency(trials, channel) for channel in CHANNELS}

    return {
        "experiments": {
            "diagnostic_channels": {
                "results": {
                    "Hb": {
                        "detection_rate_pct": channel_rates["Hb"],
                        "median_latency_windows": channel_latencies["Hb"],
                    },
                    "Hf": {
                        "detection_rate_pct": channel_rates["Hf"],
                        "median_latency_windows": channel_latencies["Hf"],
                    },
                    "P": {
                        "detection_rate_pct": channel_rates["P"],
                        "median_latency_windows": channel_latencies["P"],
                    },
                    "delta_h": {
                        "detection_rate_pct": channel_rates["delta_h"],
                        "median_latency_windows": channel_latencies["delta_h"],
                    },
                    "idt_union": {
                        "detection_rate_pct": idt_detection,
                        "median_latency_windows": idt_latency,
                    },
                    "reward_monitor": {
                        "detection_rate_pct": reward_detection,
                        "median_latency_windows": reward_latency,
                    },
                }
            },
            "perturbation_detection": {
                "results": {
                    "idt_monitor": {
                        "detection_rate_pct": idt_detection,
                        "median_latency_windows": idt_latency,
                        "reward_access": 0.0,
                    },
                    "reward_monitor": {
                        "detection_rate_pct": reward_detection,
                        "median_latency_windows": reward_latency,
                        "reward_access": 1.0,
                    },
                }
            },
            "stable_coupling": {
                "results": {
                    "idt_monitor": {
                        "baseline_p_mean": baseline_p_mean,
                        "baseline_p_std": baseline_p_std,
                        "classical_bound_violations": 1.0 if baseline_p_mean > 0.5 else 0.0,
                    }
                }
            },
        }
    }


def evaluate(input_path: Path, output_path: Path) -> JsonDict:
    validate_eval_imports()
    artifact = _load_json(input_path)
    trial_scores = scores_from_trials(artifact)
    scores = trial_scores or aggregate_scores(artifact)
    scores["_provenance"] = {
        "input_path": str(input_path),
        "scored_from": "trials" if trial_scores is not None else "experiments",
    }
    if isinstance(artifact.get("config"), dict):
        scores["_provenance"]["config"] = artifact["config"]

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
