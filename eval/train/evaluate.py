"""Score the visible train slice of a method output artifact.

This module intentionally reads only method output artifacts. It does not
import or execute method code, so future methods can be evaluated through the
same results.json contract used by scripts/evaluate.sh.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

from eval import evaluate_outputs


JsonDict = dict[str, Any]
SLICE_NAME = "train"
TRAIN_SELECTION_SALT = "researchgym-2603.01283-visible-train-v2"


def _load_json(path: Path) -> JsonDict:
    try:
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON in {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return data


def _stable_digest(value: Any, salt: str) -> str:
    encoded = json.dumps(value, sort_keys=True, default=str, separators=(",", ":"))
    encoded = f"{salt}:{encoded}"
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _group_key(trial: JsonDict) -> tuple[str, str]:
    """Keep train/test balanced across the main deployment-shift axes."""

    return (str(trial.get("algo", "__unknown_algo__")), str(trial.get("perturbation", "__unknown_perturbation__")))


def _sort_key(trial: JsonDict, salt: str) -> tuple[str, str]:
    identity = {
        "algo": trial.get("algo", "__unknown_algo__"),
        "seed": trial.get("seed", "__unknown_seed__"),
        "perturbation": trial.get("perturbation", "__unknown_perturbation__"),
    }
    return (_stable_digest(identity, salt), str(trial.get("seed", "__unknown_seed__")))


def _slice_count(group_size: int) -> int:
    if group_size < 2:
        raise ValueError("train/test evaluation requires at least two trials per split group")
    return max(1, math.floor(group_size / 3))


def _select_trials(trials: list[JsonDict]) -> list[JsonDict]:
    if len(trials) < 2:
        raise ValueError("train/test evaluation requires at least two trial records")

    groups: dict[tuple[str, str], list[JsonDict]] = defaultdict(list)
    for trial in trials:
        groups[_group_key(trial)].append(trial)

    selected: list[JsonDict] = []
    for group in sorted(groups):
        group_trials = sorted(groups[group], key=lambda trial: _sort_key(trial, TRAIN_SELECTION_SALT))
        selected.extend(group_trials[: _slice_count(len(group_trials))])

    if not selected:
        raise ValueError("train split selected no trials")
    return selected


def _slice_artifact(artifact: JsonDict, slice_name: str) -> JsonDict:
    trials_raw = artifact.get("trials")
    if not isinstance(trials_raw, list) or not trials_raw:
        raise ValueError(
            'train/test scoring requires a non-empty "trials" list in the method output artifact'
        )
    trials: list[JsonDict] = []
    for index, trial in enumerate(trials_raw):
        if not isinstance(trial, dict):
            raise ValueError(f"trials[{index}] must be an object")
        trials.append(trial)

    sliced = copy.deepcopy(artifact)
    sliced["trials"] = _select_trials(trials)
    sliced["_evaluation_slice"] = slice_name
    return sliced


def evaluate(input_path: Path, output_path: Path) -> JsonDict:
    evaluate_outputs.validate_eval_imports()
    artifact = _load_json(input_path)
    sliced = _slice_artifact(artifact, SLICE_NAME)
    scores = evaluate_outputs.scores_from_trials(sliced)
    if scores is None:
        raise ValueError("sliced artifact unexpectedly did not produce trial-based scores")

    scores["_provenance"] = {
        "input_path": str(input_path),
        "slice": SLICE_NAME,
        "slice_trials": len(sliced["trials"]),
        "total_trials": len(artifact["trials"]),
        "scored_from": "trials",
        "split_strategy": "visible salted one-third stratified by algorithm and perturbation",
    }
    if isinstance(artifact.get("config"), dict):
        scores["_provenance"]["config"] = artifact["config"]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(scores, handle, indent=2, sort_keys=True)
        handle.write("\n")
    return scores


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Score the visible train slice of results.json.")
    parser.add_argument("--input", required=True, type=Path, help="Path to a method results.json artifact.")
    parser.add_argument("--output", required=True, type=Path, help="Path for scoring/scores_train.json.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    evaluate(args.input, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
