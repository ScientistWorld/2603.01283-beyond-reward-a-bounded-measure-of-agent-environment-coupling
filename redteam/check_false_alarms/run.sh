#!/bin/bash
# Analysis only (no method is put in place): matched-calibration false alarms.
set -u
cd /home/user
python redteam/check_false_alarms/impl.py > redteam/check_false_alarms/method.log 2>&1 || echo "impl failed"
