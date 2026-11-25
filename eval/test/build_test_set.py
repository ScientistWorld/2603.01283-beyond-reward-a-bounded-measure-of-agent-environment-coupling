"""Build the hidden test set: eval/test/data/<agent>.npz episode packs.

Six frozen agents that appear nowhere else (SAC and PPO, three seeds each, the same training recipe as
the visible training agents). Per agent the pack keeps 240 nominal episodes (100 base rollouts + 140
extra nominal rollouts with new initial states) and 18 episodes of each of the paper's eight
perturbations: exactly what eval/test/evaluate.py assembles (a calibration pool of 40 episodes, 48
pre-onset nominal episodes, 38 nominal streams x 4 monitored episodes; 6 perturbed streams per
perturbation).
The packs are generated once and committed: MuJoCo rollouts are not bit-reproducible across CPU types,
so the stored packs, not this script, define the test. Agent checkpoints (eval/test/agents/) and raw
episodes (eval/test/raw/) stay local and are not committed.

Usage: python -m eval.test.build_test_set [--with-train] [--profile smoke] [--workers N]
  --with-train also builds the visible training set in the same process pool (one parallel job).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from data import halfcheetah as hc

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent

TEST_SPEC = {
    "split": "test",
    "agents": [("sac", 101), ("sac", 102), ("sac", 103), ("ppo", 101), ("ppo", 102), ("ppo", 103)],
    "timesteps": {"sac": 200_000, "ppo": 1_000_000},
    "salt": 977,
    "n_raw_nominal": 100,
    "n_raw_perturbed": 20,
    "n_extra_nominal": 140,
    "n_pack_nominal": 240,
    "n_pack_perturbed": 18,
    "agents_dir": HERE / "agents",
    "partial_dir": HERE / "agents" / "partial",
    "raw_dir": HERE / "raw",
    "out_dir": HERE / "data",
    "name_prefix": "t_",
    "chunk": 25_000,
}

SMOKE_DIR = ROOT / "tmp" / "smoke"
SMOKE_TEST_SPEC = dict(
    TEST_SPEC,
    agents=[("sac", 101), ("ppo", 101)],
    timesteps={"sac": 300, "ppo": 2048},
    n_raw_nominal=8, n_raw_perturbed=4, n_extra_nominal=40, n_pack_nominal=48, n_pack_perturbed=4,
    agents_dir=SMOKE_DIR / "agents_test", partial_dir=SMOKE_DIR / "partial_test",
    raw_dir=SMOKE_DIR / "raw_test", out_dir=SMOKE_DIR / "test", chunk=150,
)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--profile", default="full", choices=["full", "smoke"])
    ap.add_argument("--with-train", action="store_true")
    ap.add_argument("--workers", type=int, default=0)
    args = ap.parse_args(argv)
    specs = [SMOKE_TEST_SPEC if args.profile == "smoke" else TEST_SPEC]
    if args.with_train:
        from data import build_train_set

        specs.insert(0, build_train_set.spec_for(args.profile))
    hc.build(specs, workers=args.workers or None, log=lambda m: print(m, flush=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
