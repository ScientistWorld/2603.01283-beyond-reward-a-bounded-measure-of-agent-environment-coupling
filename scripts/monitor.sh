#!/bin/bash
# Monitor entry point. The evaluators call it once per deployment stream:
#   bash scripts/monitor.sh IN_DIR OUT_DIR
# For every IN_DIR/<id>.npz it must write OUT_DIR/<id>.npy (one anomaly score per monitored window;
# interface in briefing/evaluation.md). Replace the command below to evaluate a different monitor.
set -e
cd "$(dirname "$0")/.."
python -m method.monitor "$1" "$2"
