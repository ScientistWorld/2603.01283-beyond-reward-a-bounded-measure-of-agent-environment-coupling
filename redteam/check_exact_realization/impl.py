"""Key variants re-run on the exact shipped realization of the reference streams.

The audit's first job generated reference streams whose floating-point realization
differs from the shipped run (same code, seeds and checkpoints; see
check_reproducibility). This re-generates them so the reference monitor reproduces
the shipped results.json, then re-scores the better/weaker variants, the threshold
operating points and three shortcuts on them, each through the hidden test.
"""
import argparse
import json
import sys
from functools import partial
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from redteam.common import monitors as M  # noqa: E402
from redteam.common import streams as st  # noqa: E402


def fa_matched_k():
    cal = [M.Table(p) for p, _ in M.nominal_set(js=range(st.N_FA, st.N_FA + st.N_CAL))]

    def fa(mon):
        return 100.0 * float(np.mean([M.first(mon(t)["idt"]) is not None for t in cal]))

    ref = fa(M.mon_reference)
    for k in [round(3.0 + 0.25 * i, 2) for i in range(41)]:
        if fa(partial(M.mon_multigroup, k=k)) <= ref:
            return k, ref
    return 13.0, ref


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True)
    v = ap.parse_args().variant
    name = f"check_exact_realization/{v}"
    trials, noms, mon, notes = M.trial_set(), M.nominal_set(), M.mon_reference, ""
    if v == "reference":
        notes = "reference monitor, +/-3 sigma"
    elif v.startswith("k_"):
        k = float(v[2:])
        mon, notes = partial(M.mon_reference, k=k), f"reference monitor at +/-{k:g} sigma"
    elif v == "variant_weaker_p_only":
        mon, notes = M.mon_p_only, "P channel only"
    elif v == "variant_weaker_short_calibration":
        trials, noms, notes = M.trial_set(mode="short"), M.nominal_set(mode="short"), "last pre-onset episode only"
    elif v == "variant_better_long_calibration":
        trials, noms, notes = M.trial_set(mode="extra"), M.nominal_set(mode="extra"), "6 + 40 nominal episodes"
    elif v == "variant_better_multigroup_fa_matched":
        k, ref_fa = fa_matched_k()
        mon, notes = partial(M.mon_multigroup, k=k), f"16 channels at +/-{k:g} sigma (calibration FA ref {ref_fa:.1f}%)"
    elif v == "brute_force_feature_union":
        mon, notes = M.mon_brute_force, "46 raw-feature detectors"
    elif v == "shortcut_always_alarm":
        mon, notes = partial(M.mon_reference, k=0.0), "+/-0 sigma"
    elif v == "shortcut_naive_cusum":
        mon, notes = M.mon_naive_cusum, "accumulated |z|, never reset"
    elif v == "shortcut_stronger_perturbations":
        trials, notes = M.trial_set(cond_prefix="strong_"), "~10x perturbations, original names"
    else:
        raise SystemExit(f"unknown variant {v}")
    report = M.run_monitor_method(name, mon, trials, noms, notes=notes)
    if v == "reference":
        shipped = json.loads((ROOT / "redteam" / "_ref" / "results.json").read_text())["trials"]
        mine = json.loads((ROOT / "outputs" / "reproduction" / "results.json").read_text())["trials"]
        same = sum(a == b for a, b in zip(shipped, mine))
        report["reproduces_shipped_trials"] = f"{same}/{len(shipped)}"
        M.write_report(name, report)
        print("reproduces shipped:", report["reproduces_shipped_trials"])
