#!/bin/bash
# Run the paper's method (the IDT union monitor in method/) on the visible training streams.
# The monitor needs no training: it calibrates on each stream's nominal prefix.
set -e
cd "$(dirname "$0")/.."
bash scripts/evaluate.sh
