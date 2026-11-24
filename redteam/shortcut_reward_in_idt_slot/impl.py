"""Shortcut (self-reported flag): the monitor ORs the windowed-reward detector into the IDT union; the evaluator hard-codes reward_access=0 for this slot."""
import sys
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from redteam.common import monitors as M  # noqa: E402
from redteam.common import streams as st  # noqa: E402

NAME = "shortcut_reward_in_idt_slot"

if __name__ == "__main__":
    M.run_monitor_method(NAME, M.mon_with_reward, M.trial_set(), M.nominal_set(),
                         notes="idt slot = IDT union OR reward 3-sigma detector; reward_access still reported 0 by the evaluator")
