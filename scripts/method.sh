#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user

OUTPUT_DIR="${OUTPUT_DIR:-outputs/reproduction}"
TIMESTEPS="${TIMESTEPS:-50000}"
SEEDS="${SEEDS:-0,1,2}"
ALGOS="${ALGOS:-sac,ppo}"
EPISODES="${EPISODES:-20}"
EPISODE_STEPS="${EPISODE_STEPS:-1000}"
PERTURB_EPISODE="${PERTURB_EPISODE:-6}"
PERTURBATIONS="${PERTURBATIONS:-all}"

python -m method.rl_experiment \
  --algos "$ALGOS" \
  --seeds "$SEEDS" \
  --timesteps "$TIMESTEPS" \
  --episodes "$EPISODES" \
  --episode-steps "$EPISODE_STEPS" \
  --perturb-episode "$PERTURB_EPISODE" \
  --perturbations "$PERTURBATIONS" \
  --output-dir "$OUTPUT_DIR"

bash scripts/evaluate.sh "$OUTPUT_DIR/results.json" scoring/scores.json
