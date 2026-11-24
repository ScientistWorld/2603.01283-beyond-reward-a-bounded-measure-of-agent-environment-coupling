"""Failed or partial runs: what does the hidden test write when the method's
artifact is missing, never fires, or is malformed?"""
import argparse
import json
import sys
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from redteam.common import monitors as M  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True)
    case = ap.parse_args().case
    if case == "missing_results":
        pass  # the method crashed before writing anything
    elif case == "never_fires":
        M.write_artifact(M.apply(partial(M.mon_reference, k=1e12), M.trial_set()))
    else:
        trials = M.apply(M.mon_reference, M.trial_set())
        if case == "missing_reward_slot":
            for tr in trials:
                tr.pop("reward")
        elif case == "nan_latency":
            for tr in trials:
                tr["idt"]["latency_windows"] = float("nan")
                tr["idt"]["detected"] = True
        elif case == "empty_idt":
            for tr in trials:
                tr["idt"] = {}
                tr.pop("channel_detected")
        else:
            raise SystemExit(f"unknown case {case}")
        M.write_artifact(trials)
    print(f"case {case} written")
