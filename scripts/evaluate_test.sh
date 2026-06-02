#!/bin/bash
# Held-out test-slice evaluation entry point.
#
# Mirrors scripts/evaluate.sh:
#   ./scripts/evaluate_test.sh <input_results_json> <output_scores_json>
#
# Optional third argument points to the train-slice scores whose experiment and
# method entries the test slice should match.

set -e

cd /home/user

mkdir -p scoring

INPUT="${1:-outputs/reproduction/results.json}"
OUTPUT="${2:-scoring/scores_test.json}"
TRAIN_SCORES="${3:-scoring/scores_train.json}"

if [ -f "$TRAIN_SCORES" ]; then
  python -m eval.test.evaluate --input "$INPUT" --output "$OUTPUT" --train-scores "$TRAIN_SCORES"
else
  python -m eval.test.evaluate --input "$INPUT" --output "$OUTPUT"
fi
