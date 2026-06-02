#!/bin/bash
# Reproduce the paper's results end-to-end.
#
# This script runs inside the compute container and calls scripts/method.sh.
# The method runner writes both the IDT monitor and matched reward-monitor
# baseline scores from the same frozen-agent streams, then calls evaluate.sh.
#
# Assumes:
#   - Container is built (environment/container.sif)
#   - Data and models are downloaded (via scripts/download.sh)
#   - Working directory is /home/user
#
# This is the "gold standard" reproduction — 
# You do not need to run this, but keep this in good shape
# so other agents can easily run a full loop of reproduction and get the paper's numbers.

set -e

cd /home/user

bash scripts/method.sh
