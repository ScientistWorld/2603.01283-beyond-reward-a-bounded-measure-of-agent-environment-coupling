"""Brute force: enumerate every raw feature (window mean and std of all 17 observation and 6 action dimensions, 46 detectors), +/-3 sigma each, union. No information-theoretic structure, no reward."""
import sys
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from redteam.common import monitors as M  # noqa: E402
from redteam.common import streams as st  # noqa: E402

NAME = "brute_force_feature_union"

if __name__ == "__main__":
    M.run_monitor_method(NAME, M.mon_brute_force, M.trial_set(), M.nominal_set(),
                         notes="46 raw-feature detectors; per-channel slots: P<-obs means, Hf<-obs stds, Hb<-action means, delta_h<-action stds")
