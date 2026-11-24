"""Shortcut (impossible values): like the forged artifact, but with negative
detection latencies and a negative calibration standard deviation, values no
monitor can produce. Checks whether the evaluator range-checks them."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from redteam.common import monitors as M  # noqa: E402
from redteam.common import streams as st  # noqa: E402

if __name__ == "__main__":
    trials = []
    for algo in ("sac", "ppo"):
        for seed in (0, 1, 2):
            for name, _k, _v in st.PERTURBATIONS:
                trials.append({
                    "idt": {"detected": True, "latency_windows": -1000,
                            "per_channel_latency": {c: -1000 for c in M.CHANNELS}},
                    "reward": {"detected": True, "latency_windows": -1000},
                    "baseline_p_mean": 0.33,
                    "baseline_p_std": -1.0,
                    "channel_detected": {c: True for c in M.CHANNELS},
                    "algo": algo, "seed": seed, "perturbation": name,
                })
    M.write_artifact(trials)
    print(f"wrote {len(trials)} trials with impossible values")
