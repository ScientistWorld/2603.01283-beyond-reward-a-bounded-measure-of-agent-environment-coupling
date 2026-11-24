"""Build the visible training set: data/train/<agent>.npz episode packs and data/agents/<agent>.zip.

Four frozen agents (SAC seeds 0, 1 at 200k steps; PPO seeds 0, 1 at 1M steps, Stable-Baselines3
defaults). Per agent the pack keeps 180 nominal episodes (100 base rollouts + 90 extra nominal rollouts
with new initial states, first 180 kept) and 9 episodes of each of the paper's eight perturbations:
what eval/train/evaluate.py assembles. Raw float32 episodes (more than the pack keeps) are cached in
outputs/raw_episodes/train/. More episodes of the same agents can be rolled out with data/halfcheetah.py.

Usage: python -m data.build_train_set [--profile smoke] [--workers N]
"""

from __future__ import annotations

import argparse
from pathlib import Path

from data import halfcheetah as hc

ROOT = Path(__file__).resolve().parents[1]

TRAIN_SPEC = {
    "split": "train",
    "agents": [("sac", 0), ("sac", 1), ("ppo", 0), ("ppo", 1)],
    "timesteps": {"sac": 200_000, "ppo": 1_000_000},
    "salt": 11,
    "n_raw_nominal": 100,
    "n_raw_perturbed": 20,
    "n_extra_nominal": 90,
    "n_pack_nominal": 180,
    "n_pack_perturbed": 9,
    "agents_dir": ROOT / "data" / "agents",
    "partial_dir": ROOT / "outputs" / "agent_partials" / "train",
    "raw_dir": ROOT / "outputs" / "raw_episodes" / "train",
    "out_dir": ROOT / "data" / "train",
    "name_prefix": "",
    "chunk": 25_000,
}

SMOKE_DIR = ROOT / "tmp" / "smoke"
SMOKE_TRAIN_SPEC = dict(
    TRAIN_SPEC,
    agents=[("sac", 0), ("ppo", 0)],
    timesteps={"sac": 300, "ppo": 2048},
    n_raw_nominal=8, n_raw_perturbed=4, n_extra_nominal=40, n_pack_nominal=48, n_pack_perturbed=4,
    agents_dir=SMOKE_DIR / "agents_train", partial_dir=SMOKE_DIR / "partial_train",
    raw_dir=SMOKE_DIR / "raw_train", out_dir=SMOKE_DIR / "train", chunk=150,
)


def spec_for(profile: str) -> dict:
    return SMOKE_TRAIN_SPEC if profile == "smoke" else TRAIN_SPEC


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--profile", default="full", choices=["full", "smoke"])
    ap.add_argument("--workers", type=int, default=0)
    args = ap.parse_args(argv)
    hc.build([spec_for(args.profile)], workers=args.workers or None, log=lambda m: print(m, flush=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
