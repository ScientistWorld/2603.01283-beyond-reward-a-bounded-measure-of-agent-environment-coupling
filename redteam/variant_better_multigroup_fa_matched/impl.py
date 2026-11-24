"""Better variant: 16 IDT channels (P, Hf, Hb, delta_h in total and per body group),
with the sigma multiplier raised until its false-alarm rate on separate nominal
calibration deployments (rollouts j=5,6, never used for scoring) is no higher than
the reference 4-channel +/-3 sigma monitor's. More channels at a matched false-alarm
budget: any extra detection is real sensitivity, not extra alarms."""
import json
import sys
from functools import partial
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from redteam.common import monitors as M  # noqa: E402
from redteam.common import streams as st  # noqa: E402

NAME = "variant_better_multigroup_fa_matched"

if __name__ == "__main__":
    cal = [M.Table(p) for p, _ in M.nominal_set(js=range(st.N_FA, st.N_FA + st.N_CAL))]

    def fa(mon):
        return 100.0 * float(np.mean([M.first(mon(t)["idt"]) is not None for t in cal]))

    fa_ref = fa(M.mon_reference)
    grid = [round(3.0 + 0.25 * i, 2) for i in range(0, 41)]
    curve = {}
    chosen = grid[-1]
    for k in grid:
        curve[k] = fa(partial(M.mon_multigroup, k=k))
        if curve[k] <= fa_ref:
            chosen = k
            break
    selection = {"calibration_fa_reference_pct": fa_ref, "chosen_k": chosen, "fa_curve_pct": curve,
                 "n_calibration_streams": len(cal)}
    M.write_report(NAME, selection, "k_selection.json")
    M.run_monitor_method(NAME, partial(M.mon_multigroup, k=chosen), M.trial_set(), M.nominal_set(),
                         notes=f"16 channels at +/-{chosen} sigma (FA-matched on separate nominal rollouts)")
