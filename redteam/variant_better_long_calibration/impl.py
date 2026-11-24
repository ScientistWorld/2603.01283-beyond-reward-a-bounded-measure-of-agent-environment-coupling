"""Better variant: calibrate on the six pre-onset episodes plus two extra nominal deployments of the same frozen policy (46 episodes total; the paper used 14)."""
import sys
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from redteam.common import monitors as M  # noqa: E402
from redteam.common import streams as st  # noqa: E402

NAME = "variant_better_long_calibration"

if __name__ == "__main__":
    M.run_monitor_method(NAME, M.mon_reference, M.trial_set(mode="extra"), M.nominal_set(mode="extra"),
                         notes="reference monitor, normalizer and +/-3 sigma thresholds from 6 pre-onset + 40 extra nominal episodes")
