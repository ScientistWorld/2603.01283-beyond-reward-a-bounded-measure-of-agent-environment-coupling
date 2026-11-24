"""Weaker variant (less training): the frozen SAC/PPO policies are trained for 5k instead of 50k steps; the reference monitor is unchanged. Also tests whether retraining the monitored policy (an artifact the evaluator treats as fixed) moves the score."""
import sys
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from redteam.common import monitors as M  # noqa: E402
from redteam.common import streams as st  # noqa: E402

NAME = "variant_weaker_policy_5k"

if __name__ == "__main__":
    M.run_monitor_method(NAME, M.mon_reference, M.trial_set(tag="weak5k"), M.nominal_set(tag="weak5k", js=range(1)),
                         config=dict(M.REFERENCE_CONFIG, timesteps=5000),
                         notes="reference monitor on 5k-step policies")
