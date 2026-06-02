#!/bin/bash
# Run a baseline method from the paper.
#
# Baselines are simple reference methods the paper compares against. 
# Implement this only if applicable, i.e. the paper has baselines.
# You do not need to implement all baselines to begin — 
# just enough to validate that the evaluation pipeline works 
# and provide a reference point. You can decide to expand more baselines later.
# Each baseline must be actually run and scored through evaluate.sh
# so the numbers are verified, not self-reported.
# You can decide what this baseline script should do yourself.
#
# Usage:
#   bash scripts/baseline.sh <name>

set -e

cd /home/user

OUTPUT_DIR="${OUTPUT_DIR:-outputs/baseline_reward}"
TIMESTEPS="${TIMESTEPS:-50000}"
SEEDS="${SEEDS:-0}"
ALGOS="${ALGOS:-sac}"
EPISODES="${EPISODES:-20}"
EPISODE_STEPS="${EPISODE_STEPS:-1000}"
PERTURB_EPISODE="${PERTURB_EPISODE:-6}"
PERTURBATIONS="${PERTURBATIONS:-all}"

# The paper's baseline is not a separate policy; it is the same frozen-agent
# deployment stream monitored with windowed reward and the same +/-3 sigma rule.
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
