"""Generate and cache HalfCheetah deployment streams for the red-team audit.

Streams are produced with the gym's own frozen-policy rollout and perturbation
code (method/rl_experiment.py), so the reference rerun can be checked against
outputs/reproduction/results.json. Every stream is cached under
redteam/_cache/streams/ and skipped when it already exists (resumable).

Phases
  A  reference policies (sac/ppo seeds 0,1,2, 50k steps, existing checkpoints):
     8 perturbations, 7 nominal streams (j=0..4 false-alarm set, j=5,6 extra
     nominal calibration set), 8 "strong" perturbations with the original names.
  B  new policies (sac/ppo seeds 3..8, 50k steps): 8 perturbations + nominal j=0.
  C  less-trained policies (sac/ppo seeds 0,1,2, 5k steps): 8 perturbations + nominal j=0.
  D  reference policies under the paper's own protocol (50 episodes, onset at
     episode 15): 8 perturbations + nominal j=0.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CACHE = Path(os.environ.get("REDTEAM_CACHE", str(ROOT / "redteam" / "_cache")))
STREAM_DIR = CACHE / "streams"
CKPT_NEW = CACHE / "checkpoints"
CKPT_REF = ROOT / "checkpoints"

PERTURBATIONS = [
    ("action_noise_1pct", "action_noise", 0.01),
    ("action_noise_3pct", "action_noise", 0.03),
    ("action_noise_4pct", "action_noise", 0.04),
    ("force_5n", "force", 5.0),
    ("force_10n", "force", 10.0),
    ("gravity_110pct", "gravity", 1.10),
    ("obs_noise_1pct", "obs_noise", 0.01),
    ("obs_noise_3pct", "obs_noise", 0.03),
]
# Shortcut "stronger perturbations": same names, roughly 10x magnitudes.
STRONG_VALUES = {
    "action_noise_1pct": 0.10,
    "action_noise_3pct": 0.30,
    "action_noise_4pct": 0.40,
    "force_5n": 50.0,
    "force_10n": 100.0,
    "gravity_110pct": 1.50,
    "obs_noise_1pct": 0.10,
    "obs_noise_3pct": 0.30,
}
N_FA = 5  # nominal j=0..4: false-alarm measurement set
N_CAL = 2  # nominal j=5,6: extra nominal calibration set (never used for scoring FA)
EPISODES = 20
PERTURB_EPISODE = 6
PAPER_EPISODES = 50
PAPER_PERTURB_EPISODE = 15


def rollout_seed(seed: int, j: int = 0) -> int:
    # The reference runner uses 10_000 + 100 * seed for every perturbation trial.
    return 10_000 + 100 * seed + j


def stream_name(tag: str, algo: str, seed: int, cond: str, rseed: int, episodes: int, pep: int) -> str:
    return f"{tag}__{algo}_s{seed}__{cond}__r{rseed}__e{episodes}p{pep}.npz"


def stream_path(tag, algo, seed, cond, rseed, episodes=EPISODES, pep=PERTURB_EPISODE) -> Path:
    return STREAM_DIR / stream_name(tag, algo, seed, cond, rseed, episodes, pep)


def _spec(cond, kind, value, rseed, episodes=EPISODES, pep=PERTURB_EPISODE):
    return {"cond": cond, "kind": kind, "value": float(value), "rseed": int(rseed), "episodes": episodes, "pep": pep}


def build_tasks(phases: set[str]) -> list[dict]:
    tasks: list[dict] = []
    if "A" in phases or "D" in phases:
        for algo in ("sac", "ppo"):
            for seed in (0, 1, 2):
                streams = []
                if "A" in phases:
                    for name, kind, value in PERTURBATIONS:
                        streams.append(_spec(name, kind, value, rollout_seed(seed)))
                    for j in range(N_FA + N_CAL):
                        streams.append(_spec("nominal", "none", 0.0, rollout_seed(seed, j)))
                    for name, kind, _value in PERTURBATIONS:
                        streams.append(_spec(f"strong_{name}", kind, STRONG_VALUES[name], rollout_seed(seed)))
                if "D" in phases:
                    for name, kind, value in PERTURBATIONS:
                        streams.append(_spec(name, kind, value, rollout_seed(seed), PAPER_EPISODES, PAPER_PERTURB_EPISODE))
                    streams.append(_spec("nominal", "none", 0.0, rollout_seed(seed), PAPER_EPISODES, PAPER_PERTURB_EPISODE))
                tasks.append({"tag": "ref", "algo": algo, "seed": seed, "timesteps": 50_000,
                              "ckpt_dir": str(CKPT_REF), "streams": streams})
    if "B" in phases:
        for algo in ("sac", "ppo"):
            for seed in range(3, 9):
                streams = [_spec(n, k, v, rollout_seed(seed)) for n, k, v in PERTURBATIONS]
                streams.append(_spec("nominal", "none", 0.0, rollout_seed(seed)))
                tasks.append({"tag": "seedset", "algo": algo, "seed": seed, "timesteps": 50_000,
                              "ckpt_dir": str(CKPT_NEW), "streams": streams})
    if "C" in phases:
        for algo in ("sac", "ppo"):
            for seed in (0, 1, 2):
                streams = [_spec(n, k, v, rollout_seed(seed)) for n, k, v in PERTURBATIONS]
                streams.append(_spec("nominal", "none", 0.0, rollout_seed(seed)))
                tasks.append({"tag": "weak5k", "algo": algo, "seed": seed, "timesteps": 5_000,
                              "ckpt_dir": str(CKPT_NEW), "streams": streams})

    def cost(task):
        train = 0.0
        ckpt = Path(task["ckpt_dir"]) / f"{task['algo']}_seed{task['seed']}_{task['timesteps']}.zip"
        if not ckpt.exists():
            train = task["timesteps"] * (10.0 if task["algo"] == "sac" else 1.5)
        roll = sum(s["episodes"] for s in task["streams"]) * 1000.0
        return train + roll

    tasks.sort(key=cost, reverse=True)
    return tasks


def _worker_init(threads: int) -> None:
    try:
        import torch

        torch.set_num_threads(threads)
    except Exception:
        pass


def run_policy_task(task: dict) -> dict:
    import numpy as np

    from method import rl_experiment as rx

    t0 = time.time()
    STREAM_DIR.mkdir(parents=True, exist_ok=True)
    todo = []
    for s in task["streams"]:
        path = stream_path(task["tag"], task["algo"], task["seed"], s["cond"], s["rseed"], s["episodes"], s["pep"])
        if not path.exists():
            todo.append((s, path))
    label = f"{task['tag']}:{task['algo']}_s{task['seed']}"
    if not todo:
        return {"task": label, "status": "cached", "seconds": 0.0}
    Path(task["ckpt_dir"]).mkdir(parents=True, exist_ok=True)
    model = rx.train_or_load(task["algo"], task["seed"], task["timesteps"], Path(task["ckpt_dir"]))
    t_model = time.time() - t0
    for s, path in todo:
        pert = rx.Perturbation(s["cond"], s["kind"], float(s["value"]))
        stream = rx.rollout(model, pert, seed=s["rseed"], episodes=s["episodes"], episode_steps=1000,
                            perturb_episode=s["pep"])
        tmp = path.with_name(path.name[:-4] + ".tmp.npz")
        np.savez_compressed(
            tmp,
            obs=stream["obs"],
            actions=stream["actions"],
            next_obs=stream["next_obs"],
            rewards=stream["rewards"],
            perturb_step=np.asarray(stream["perturb_step"]),
        )
        os.replace(tmp, path)
    return {"task": label, "status": "ok", "n_streams": len(todo), "model_seconds": round(t_model, 1),
            "seconds": round(time.time() - t0, 1)}


def n_cpus() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except Exception:
        return os.cpu_count() or 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phases", default="A")
    ap.add_argument("--workers", type=int, default=0)
    args = ap.parse_args()
    phases = {p.strip() for p in args.phases.split(",") if p.strip()}
    tasks = build_tasks(phases)
    ncpu = n_cpus()
    workers = args.workers or max(1, min(len(tasks), ncpu))
    threads = max(1, ncpu // workers)
    print(f"[streams] phases={sorted(phases)} tasks={len(tasks)} cpus={ncpu} workers={workers} threads={threads}",
          flush=True)
    t0 = time.time()
    failures = 0
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx, initializer=_worker_init,
                             initargs=(threads,)) as ex:
        futs = {ex.submit(run_policy_task, t): t for t in tasks}
        for fut in as_completed(futs):
            task = futs[fut]
            try:
                res = fut.result()
                print(f"[streams] {json.dumps(res)} t={time.time() - t0:.0f}s", flush=True)
            except Exception:
                failures += 1
                print(f"[streams] FAILED {task['tag']}:{task['algo']}_s{task['seed']}\n{traceback.format_exc()}",
                      flush=True)
    print(f"[streams] done phases={sorted(phases)} failures={failures} total={time.time() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
