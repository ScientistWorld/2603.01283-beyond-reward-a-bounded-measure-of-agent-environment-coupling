"""Weaker variant: the multi-channel union (the paper's key complementarity idea) is removed; only the P channel raises the alarm."""
import sys
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from redteam.common import monitors as M  # noqa: E402
from redteam.common import streams as st  # noqa: E402

NAME = "variant_weaker_p_only"

if __name__ == "__main__":
    M.run_monitor_method(NAME, M.mon_p_only, M.trial_set(), M.nominal_set(),
                         notes="idt slot = P channel only at +/-3 sigma; per-channel entries unchanged")
