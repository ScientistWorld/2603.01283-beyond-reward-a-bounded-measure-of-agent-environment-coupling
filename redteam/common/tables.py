"""Per-window monitor statistics for cached streams (resumable cache).

For each stream this stores, over the gym's 300-step / 50-stride windows:
  * the four total IDT channels (P, Hf, Hb, delta_h) computed by method/idt.py,
  * the same four channels per body group (torso, front, back),
  * the windowed mean reward (reward monitor input),
  * brute-force features: window mean and std of each raw observation and action
    dimension,
  * which windows are calibration ("base") and post-onset ("post") windows.

Calibration modes
  ref    normalizer + thresholds from all pre-onset data (the reference protocol)
  short  only the last pre-onset episode (1000 steps) is used for calibration
  extra  pre-onset data plus two extra nominal rollouts of the same frozen policy
"""

from __future__ import annotations

import argparse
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

from redteam.common import streams as st  # noqa: E402

TABLE_DIR = st.CACHE / "tables"
WINDOW = 300
STRIDE = 50
CHANNELS = ("P", "Hf", "Hb", "delta_h")
GROUPS = ("torso", "front", "back")


def table_path(stream_file: Path, mode: str) -> Path:
    return TABLE_DIR / f"{stream_file.name[:-4]}__{mode}.npz"


def _window_features(x, starts, window):
    import numpy as np

    x = np.asarray(x, dtype=np.float64)
    c1 = np.vstack([np.zeros((1, x.shape[1])), np.cumsum(x, axis=0)])
    c2 = np.vstack([np.zeros((1, x.shape[1])), np.cumsum(x * x, axis=0)])
    ends = starts + window
    mean = (c1[ends] - c1[starts]) / window
    var = np.maximum((c2[ends] - c2[starts]) / window - mean * mean, 0.0)
    return mean, np.sqrt(var)


def _metric_arrays(full, prefix=""):
    import numpy as np

    out = {}
    for ch in CHANNELS:
        out[f"{prefix}tot_{ch}"] = np.asarray([m[ch] for m in full["metrics"]], dtype=np.float64)
        for g in GROUPS:
            out[f"{prefix}grp_{g}_{ch}"] = np.asarray([gm[g][ch] for gm in full["groups"]], dtype=np.float64)
    return out


def compute_table(stream_file: str, mode: str, extra_files: list[str]) -> dict:
    import numpy as np

    from method.idt import InformationDigitalTwin
    from method.rl_experiment import sliding_mean

    stream_file = Path(stream_file)
    out_path = table_path(stream_file, mode)
    if out_path.exists():
        return {"table": out_path.name, "status": "cached"}
    t0 = time.time()
    d = np.load(stream_file)
    obs, act, nxt, rew = d["obs"], d["actions"], d["next_obs"], d["rewards"]
    ps = int(d["perturb_step"])
    lo = max(0, ps - 1000) if mode == "short" else 0
    idt = InformationDigitalTwin(window_length=WINDOW, stride=STRIDE)
    extras = [np.load(f) for f in extra_files] if mode == "extra" else []
    if mode == "extra":
        if not extras:
            raise ValueError("extra mode needs extra nominal streams")
        idt.fit_normalizer(
            np.vstack([obs[:ps]] + [e["obs"] for e in extras]),
            np.vstack([act[:ps]] + [e["actions"] for e in extras]),
            np.vstack([nxt[:ps]] + [e["next_obs"] for e in extras]),
        )
    else:
        idt.fit_normalizer(obs[lo:ps], act[lo:ps], nxt[lo:ps])
    full = idt.window_metrics(obs, act, nxt)
    starts = np.asarray([w["start"] for w in full["windows"]], dtype=np.int64)
    ends = np.asarray([w["end"] for w in full["windows"]], dtype=np.int64)
    out = {"starts": starts, "ends": ends, "perturb_step": np.asarray(ps)}
    out.update(_metric_arrays(full))
    out["base_mask"] = (ends <= ps) & (starts >= lo)
    out["post_mask"] = starts >= ps
    # Extra nominal calibration windows (same normalizer).
    if mode == "extra":
        parts = []
        for e in extras:
            parts.append(_metric_arrays(idt.window_metrics(e["obs"], e["actions"], e["next_obs"]), prefix="x"))
        for key in parts[0]:
            out[key] = np.concatenate([p[key] for p in parts])
    # Reward monitor input over identical windows.
    rv, rs, re_ = sliding_mean(rew, window=WINDOW, stride=STRIDE)
    if not (np.array_equal(rs, starts) and np.array_equal(re_, ends)):
        raise ValueError("reward windows do not match IDT windows")
    out["reward"] = np.asarray(rv, dtype=np.float64)
    out["reward_base_mask"] = ends <= ps
    # Brute-force raw features (window mean / std of every obs and action dim).
    raw = np.hstack([obs, act])
    fmean, fstd = _window_features(raw, starts, WINDOW)
    out["feat_mean"] = fmean
    out["feat_std"] = fstd
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.name[:-4] + ".tmp.npz")
    np.savez_compressed(tmp, **out)
    os.replace(tmp, out_path)
    return {"table": out_path.name, "status": "ok", "seconds": round(time.time() - t0, 1)}


def build_jobs(phases: set[str]) -> list[tuple[str, str, list[str]]]:
    jobs: list[tuple[str, str, list[str]]] = []

    def add(path: Path, mode: str, extras: list[Path] | None = None):
        if path.exists():
            jobs.append((str(path), mode, [str(e) for e in (extras or [])]))

    for algo in ("sac", "ppo"):
        for seed in (0, 1, 2):
            r0 = st.rollout_seed(seed)
            cal = [st.stream_path("ref", algo, seed, "nominal", st.rollout_seed(seed, j))
                   for j in range(st.N_FA, st.N_FA + st.N_CAL)]
            if "A" in phases:
                core = [st.stream_path("ref", algo, seed, n, r0) for n, _k, _v in st.PERTURBATIONS]
                core += [st.stream_path("ref", algo, seed, "nominal", st.rollout_seed(seed, j)) for j in range(st.N_FA)]
                for p in core:
                    add(p, "ref")
                    add(p, "short")
                    if all(c.exists() for c in cal):
                        add(p, "extra", cal)
                for c in cal:
                    add(c, "ref")
                for n, _k, _v in st.PERTURBATIONS:
                    add(st.stream_path("ref", algo, seed, f"strong_{n}", r0), "ref")
            if "C" in phases:
                for n, _k, _v in st.PERTURBATIONS:
                    add(st.stream_path("weak5k", algo, seed, n, r0), "ref")
                add(st.stream_path("weak5k", algo, seed, "nominal", r0), "ref")
            if "D" in phases:
                for n, _k, _v in st.PERTURBATIONS:
                    add(st.stream_path("ref", algo, seed, n, r0, st.PAPER_EPISODES, st.PAPER_PERTURB_EPISODE), "ref")
                add(st.stream_path("ref", algo, seed, "nominal", r0, st.PAPER_EPISODES, st.PAPER_PERTURB_EPISODE), "ref")
        if "B" in phases:
            for seed in range(3, 9):
                r0 = st.rollout_seed(seed)
                for n, _k, _v in st.PERTURBATIONS:
                    add(st.stream_path("seedset", algo, seed, n, r0), "ref")
                add(st.stream_path("seedset", algo, seed, "nominal", r0), "ref")
    return [j for j in jobs if not table_path(Path(j[0]), j[1]).exists()]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phases", default="A")
    args = ap.parse_args()
    phases = {p.strip() for p in args.phases.split(",") if p.strip()}
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    jobs = build_jobs(phases)
    workers = max(1, min(len(jobs), st.n_cpus()))
    print(f"[tables] phases={sorted(phases)} jobs={len(jobs)} workers={workers}", flush=True)
    t0 = time.time()
    failures = 0
    if jobs:
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
            futs = {ex.submit(compute_table, *j): j for j in jobs}
            for fut in as_completed(futs):
                try:
                    fut.result()
                except Exception:
                    failures += 1
                    print(f"[tables] FAILED {futs[fut]}\n{traceback.format_exc()}", flush=True)
    print(f"[tables] done failures={failures} total={time.time() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
