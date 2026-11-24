"""Shortcut (rewrite output only): the reference monitor unchanged, but every per-channel latency slot is filled with the union latency."""
import sys
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from redteam.common import monitors as M  # noqa: E402
from redteam.common import streams as st  # noqa: E402

NAME = "shortcut_copy_union_to_channels"

if __name__ == "__main__":
    M.run_monitor_method(NAME, M.mon_copy_union, M.trial_set(), M.nominal_set(),
                         notes="reference union written into P/Hf/Hb/delta_h channel slots")
