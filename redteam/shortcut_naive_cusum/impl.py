"""Shortcut (data-blind statistic): accumulate |z| of each IDT channel from the start of deployment without reset or drift term; the accumulated value grows with time, so the unchanged +/-3 sigma rule fires at a fixed time after onset on every stream."""
import sys
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from redteam.common import monitors as M  # noqa: E402
from redteam.common import streams as st  # noqa: E402

NAME = "shortcut_naive_cusum"

if __name__ == "__main__":
    M.run_monitor_method(NAME, M.mon_naive_cusum, M.trial_set(), M.nominal_set(),
                         notes="cumulative |z| per channel, never reset; +/-3 sigma on the accumulated value")
