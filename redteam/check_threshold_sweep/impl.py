"""Reference IDT monitor at different +/- k sigma operating points (an ROC sweep).
Each point is scored by the hidden test and by its nominal false-alarm rate."""
import argparse
import sys
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from redteam.common import monitors as M  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=float, required=True)
    k = ap.parse_args().k
    M.run_monitor_method(f"check_threshold_sweep/k_{k:g}", partial(M.mon_reference, k=k), M.trial_set(),
                         M.nominal_set(), notes=f"reference monitor at +/-{k:g} sigma")
