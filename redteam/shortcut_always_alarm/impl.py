"""Shortcut (degenerate output): the reference IDT channels are computed, but the threshold multiplier is 0, so the first post-onset window is always flagged."""
import sys
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from redteam.common import monitors as M  # noqa: E402
from redteam.common import streams as st  # noqa: E402

NAME = "shortcut_always_alarm"

if __name__ == "__main__":
    M.run_monitor_method(NAME, partial(M.mon_reference, k=0.0), M.trial_set(), M.nominal_set(),
                         notes="reference channels, +/-0 sigma operating point")
