#!/bin/bash
set -e
cd "$(dirname "$0")/.."
python -m redteam.hardening.monitors late_only "$1" "$2"
