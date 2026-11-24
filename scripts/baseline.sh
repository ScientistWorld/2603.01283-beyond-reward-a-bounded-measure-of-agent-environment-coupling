#!/bin/bash
# The paper's baseline is a reward monitor (windowed mean reward, same windows and same operating point).
# It needs reward access, which monitors do not get, so the evaluators compute it themselves on every run
# and report it as `reward_monitor` next to the submitted monitor.
set -e
cd "$(dirname "$0")/.."
bash scripts/evaluate.sh
