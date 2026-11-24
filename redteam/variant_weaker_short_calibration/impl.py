"""Weaker variant: calibrate normalizer and thresholds on only the last nominal episode (1000 steps, 15 windows) instead of all six."""
import sys
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from redteam.common import monitors as M  # noqa: E402
from redteam.common import streams as st  # noqa: E402

NAME = "variant_weaker_short_calibration"

if __name__ == "__main__":
    M.run_monitor_method(NAME, M.mon_reference, M.trial_set(mode="short"), M.nominal_set(mode="short"),
                         notes="reference monitor, calibration = last pre-onset episode only")
