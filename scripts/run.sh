#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -e

cd /home/user

TIMESTEPS=5000 \
SEEDS=0 \
ALGOS=sac \
EPISODES=8 \
EPISODE_STEPS=1000 \
PERTURB_EPISODE=3 \
PERTURBATIONS=action_noise_3pct,obs_noise_3pct,gravity_110pct \
OUTPUT_DIR=outputs/smoke \
bash scripts/method.sh

python validate.py --compare
