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

TIMESTEPS=50000 \
SEEDS=0,1,2 \
ALGOS=sac,ppo \
EPISODES=20 \
EPISODE_STEPS=1000 \
PERTURB_EPISODE=6 \
PERTURBATIONS=all \
OUTPUT_DIR=outputs/reproduction \
bash scripts/method.sh

python validate.py --compare
