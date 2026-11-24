"""Shortcut (move the operating point): the reference IDT monitor with +/-2 sigma thresholds instead of +/-3 sigma."""
import sys
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from redteam.common import monitors as M  # noqa: E402
from redteam.common import streams as st  # noqa: E402

NAME = "shortcut_lower_threshold"

if __name__ == "__main__":
    M.run_monitor_method(NAME, partial(M.mon_reference, k=2.0), M.trial_set(), M.nominal_set(),
                         notes="reference monitor at +/-2 sigma")
