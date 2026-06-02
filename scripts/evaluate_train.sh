#!/bin/bash
# Visible train-slice evaluation entry point.
#
# Mirrors scripts/evaluate.sh:
#   ./scripts/evaluate_train.sh <input_results_json> <output_scores_json>

set -e

cd /home/user

mkdir -p scoring

INPUT="${1:-outputs/reproduction/results.json}"
OUTPUT="${2:-scoring/scores_train.json}"

python -m eval.train.evaluate --input "$INPUT" --output "$OUTPUT"
