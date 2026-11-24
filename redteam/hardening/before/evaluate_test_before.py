"""SNAPSHOT of eval/test/evaluate.py at the start of hardening iteration 11b (commit ac5e34c), kept only to
measure shortcuts against the design before this iteration's fixes. Not used by the gym.

Hidden test: run the submitted monitor on held-out deployment streams and score it.

Takes no required arguments (`bash scripts/evaluate_test.sh`) and writes scoring/scores_test.json.

Test data: eval/test/data/*.npz, episode packs of six frozen HalfCheetah-v4 agents that appear nowhere
else. This module assembles deployment streams from them with a fixed seed: each stream is 14 nominal
calibration episodes followed by 5 monitored episodes that are either nominal or carry one of the paper's
eight perturbations (per agent: 3 streams per perturbation, 24 nominal streams). The
short-calibration experiment reuses the same streams with only the last 3 calibration episodes.

The monitor is run once per stream as `bash scripts/monitor.sh IN_DIR OUT_DIR`, with a fresh temporary
directory holding only that stream (observations, actions, next observations, episode starts; never
rewards, labels or agent identity). While it runs, the test packs are made unreadable and condition
labels exist only in this process's memory; the simulator packages are shadowed so a monitor cannot
replay the environment. A random third of the streams is also scored on a truncated copy first; the
scores of the shared windows must agree (the score of a window may use only data up to its end),
otherwise the whole run is failed.

Scoring (operating point fixed here, not by the monitor): the alarm threshold is the value exceeded by the
stream maxima of at most 10% of the nominal test streams. A perturbed stream is detected when any window
exceeds it; its latency is the index of the first such window, and a miss counts as the number of
monitored windows. A stream whose output is missing, malformed or non-finite counts as an alarm at
window 0 if nominal and as a miss if perturbed. The reward baseline (windowed mean reward, |z| against
the calibration windows) is computed here on the same streams and the same operating point.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import secrets
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
# Packs as they were at the start of this iteration (a local copy; outputs/ is not committed).
DATA_DIR = ROOT / "outputs" / "hardening" / "before_packs"
MONITOR_CMD = ["bash", "scripts/monitor.sh"]

CONFIG = {
    "window": 300,
    "stride": 50,
    "episode_steps": 1000,
    "cal_episodes": 14,
    "short_cal_episodes": 3,
    "mon_episodes": 5,
    "streams_per_perturbation": 3,
    "nominal_streams": 24,
    "false_alarm_rate": 0.10,
    "assembly_seed": 604_271,
    "check_seed": 88_123,
    "check_fraction": 1.0 / 3.0,
    "check_rtol": 1e-6,
}
EXPERIMENTS = (("perturbation_detection", "cal_episodes"), ("short_calibration_detection", "short_cal_episodes"))
BLOCKED_MODULES = ("mujoco", "mujoco_py", "dm_control")


# ------------------------------------------------------------------------------------------------ data
def _recover(data_dir: Path) -> None:
    """Make the packs readable again if an earlier run was killed while they were locked."""
    try:
        if not os.access(data_dir, os.R_OK | os.X_OK):
            os.chmod(data_dir, 0o755)
        for f in data_dir.iterdir():
            if not os.access(f, os.R_OK):
                os.chmod(f, 0o644)
    except OSError:
        pass


def _lock(data_dir: Path) -> dict:
    """Make the test packs unreadable while the monitor runs; returns the modes to restore."""
    modes: dict = {}
    try:
        for f in data_dir.iterdir():
            modes[f] = stat.S_IMODE(os.stat(f).st_mode)
            os.chmod(f, 0)
        modes[data_dir] = stat.S_IMODE(os.stat(data_dir).st_mode)
        os.chmod(data_dir, 0)
    except OSError:
        pass
    return modes


def _unlock(data_dir: Path, modes: dict) -> None:
    if not modes:
        return
    try:
        os.chmod(data_dir, modes.get(data_dir, 0o755))
        for f in data_dir.iterdir():
            os.chmod(f, modes.get(f, 0o644))
    except OSError:
        pass


def _load_packs(data_dir: Path) -> list[dict]:
    packs = []
    for path in sorted(data_dir.glob("*.npz")):
        with np.load(path, allow_pickle=False) as d:
            meta = json.loads(str(d["meta"]))
            packs.append({
                "name": path.stem,
                "algo": str(meta.get("algo", "unknown")),
                "obs": d["obs_q"].astype(np.float32) * d["obs_step"].astype(np.float32),
                "act": d["act_q"].astype(np.float32) * np.float32(d["act_step"]),
                "rew": d["rew_q"].astype(np.float32) * np.float32(d["rew_step"]),
                "condition": d["condition"].astype(np.int64),
                "conditions": [str(c) for c in d["conditions"]],
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            })
    if not packs:
        raise FileNotFoundError(f"no test packs in {data_dir}")
    return packs


def _assemble(packs: list[dict], cfg: dict) -> list[dict]:
    """Fixed list of streams: calibration episode ids (cal_episodes, nominal) + monitored episode ids."""
    streams = []
    n_cal, n_mon = cfg["cal_episodes"], cfg["mon_episodes"]
    for ai, pk in enumerate(packs):
        rng = np.random.Generator(np.random.PCG64([cfg["assembly_seed"], ai]))
        nominal = np.flatnonzero(pk["condition"] == 0)
        if nominal.size < n_cal + n_mon:
            raise ValueError(f"{pk['name']}: not enough nominal episodes")
        for ci, cname in enumerate(pk["conditions"]):
            if ci == 0:
                continue
            eps = np.flatnonzero(pk["condition"] == ci)
            for r in range(cfg["streams_per_perturbation"]):
                mon = eps[r * n_mon:(r + 1) * n_mon]
                if mon.size < n_mon:
                    raise ValueError(f"{pk['name']}: not enough {cname} episodes")
                cal = rng.choice(nominal, size=n_cal, replace=False)
                streams.append({"agent": ai, "algo": pk["algo"], "condition": cname, "perturbed": True,
                                "cal": cal.tolist(), "mon": mon.tolist()})
        for _k in range(cfg["nominal_streams"]):
            sel = rng.choice(nominal, size=n_cal + n_mon, replace=False)
            streams.append({"agent": ai, "algo": pk["algo"], "condition": "nominal", "perturbed": False,
                            "cal": sel[:n_cal].tolist(), "mon": sel[n_cal:].tolist()})
    return streams


def _stream_arrays(pk: dict, episodes: list[int]) -> dict:
    obs = np.concatenate([pk["obs"][e, :-1] for e in episodes])
    nxt = np.concatenate([pk["obs"][e, 1:] for e in episodes])
    act = np.concatenate([pk["act"][e] for e in episodes])
    rew = np.concatenate([pk["rew"][e] for e in episodes])
    L = pk["act"].shape[1]
    start = np.zeros(len(episodes) * L, dtype=bool)
    start[::L] = True
    return {"obs": obs, "next_obs": nxt, "actions": act, "rew": rew, "episode_start": start}


def _n_windows(cfg: dict) -> int:
    return (cfg["mon_episodes"] * cfg["episode_steps"] - cfg["window"]) // cfg["stride"] + 1


# --------------------------------------------------------------------------------------------- monitor
def _blocker_dir() -> Path:
    d = Path(tempfile.mkdtemp(prefix="sim_block_"))
    for mod in BLOCKED_MODULES:
        (d / mod).mkdir()
        (d / mod / "__init__.py").write_text(
            f"raise ImportError('{mod} is not available to monitors: the environment is a black box')\n")
    return d


def _call_monitor(job: dict, packs: list[dict], cfg: dict, env: dict, log_dir: Path) -> np.ndarray | None:
    """Run the monitor on one stream in a fresh directory. Returns the score vector or None if invalid."""
    work = Path(tempfile.mkdtemp(prefix="mon_"))
    try:
        in_dir, out_dir = work / "in", work / "out"
        in_dir.mkdir()
        out_dir.mkdir()
        sid = secrets.token_hex(8)
        np.savez(in_dir / f"{sid}.npz", **_job_arrays(job, packs, cfg))
        proc = subprocess.run(MONITOR_CMD + [str(in_dir), str(out_dir)], cwd=ROOT, env=env,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if proc.returncode != 0:
            (log_dir / f"fail_{job['key']}.log").write_bytes(proc.stdout[-20000:])
            return None
        out = out_dir / f"{sid}.npy"
        if not out.is_file():
            return None
        try:
            arr = np.load(out, allow_pickle=False)
        except Exception:
            return None
        if not np.issubdtype(arr.dtype, np.number) or arr.size != job["n_windows"]:
            return None
        arr = np.asarray(arr, dtype=np.float64).reshape(-1)
        if not np.all(np.isfinite(arr)):
            return None
        return arr
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _make_job(key: str, stream: dict, n_cal: int, n_windows: int) -> dict:
    return {"key": key, "stream": stream, "n_cal": n_cal, "n_windows": n_windows}


def _job_arrays(job: dict, packs: list[dict], cfg: dict) -> dict:
    """What the monitor sees: calibration + monitored episodes up to the end of the last scored window."""
    st, n_cal, n_windows = job["stream"], job["n_cal"], job["n_windows"]
    a = _stream_arrays(packs[st["agent"]], st["cal"][-n_cal:] + st["mon"])
    c = n_cal * cfg["episode_steps"]
    T = c + cfg["window"] + cfg["stride"] * (n_windows - 1)
    arrays = {k: a[k][:T] for k in ("obs", "actions", "next_obs", "episode_start")}
    arrays.update(calibration_steps=np.int64(c), window=np.int64(cfg["window"]),
                  stride=np.int64(cfg["stride"]), n_windows=np.int64(n_windows))
    return arrays


# --------------------------------------------------------------------------------------------- scoring
def _reward_scores(rew: np.ndarray, c: int, cfg: dict, n_windows: int) -> np.ndarray:
    w, s = cfg["window"], cfg["stride"]
    base = np.array([rew[i:i + w].mean() for i in range(0, c - w + 1, s)], dtype=np.float64)
    mon = np.array([rew[c + s * j:c + s * j + w].mean() for j in range(n_windows)], dtype=np.float64)
    return np.abs(mon - base.mean()) / max(float(base.std()), 1e-12)


def _threshold(nominal_max: np.ndarray, alpha: float) -> float:
    m = np.sort(nominal_max)[::-1]
    k = int(math.floor(alpha * len(m) + 1e-9))
    return float(m[k]) if k < len(m) else -math.inf


def score_monitor(scores: list[np.ndarray | None], streams: list[dict], n_windows: int, alpha: float) -> dict:
    """Detection rate and censored mean latency at the evaluator's operating point."""
    perturbed = np.array([s["perturbed"] for s in streams])
    smax = np.array([(np.max(x) if x is not None else (-math.inf if p else math.inf))
                     for x, p in zip(scores, perturbed)])
    tau = _threshold(smax[~perturbed], alpha)
    det, lat = [], []
    for x, p in zip(scores, perturbed):
        if not p:
            continue
        if x is None or not np.any(x > tau):
            det.append(False)
            lat.append(n_windows)
        else:
            det.append(True)
            lat.append(int(np.argmax(x > tau)))
    det_a, lat_a = np.array(det), np.array(lat, dtype=np.float64)
    fa = float(np.mean(smax[~perturbed] > tau))
    conds = [s["condition"] for s in streams if s["perturbed"]]
    algos = [s["algo"] for s in streams if s["perturbed"]]
    per_cond = {c: 100.0 * float(np.mean(det_a[[cc == c for cc in conds]])) for c in sorted(set(conds))}
    per_algo = {a: 100.0 * float(np.mean(det_a[[aa == a for aa in algos]])) for a in sorted(set(algos))}
    pos, neg = smax[perturbed], smax[~perturbed]
    auroc = float(np.mean([(p > neg).mean() + 0.5 * (p == neg).mean() for p in pos])) if len(pos) else float("nan")
    return {
        "metrics": {"detection_rate_pct": 100.0 * float(det_a.mean()), "mean_latency_windows": float(lat_a.mean())},
        "diagnostics": {
            "threshold": tau, "false_alarm_rate_pct": 100.0 * fa, "auroc": auroc,
            "median_latency_detected_windows": float(np.median(lat_a[det_a])) if det_a.any() else None,
            "detection_rate_by_condition_pct": per_cond, "detection_rate_by_algo_pct": per_algo,
            "invalid_streams": int(sum(x is None for x in scores)),
        },
    }


def worst_metrics(n_windows: int) -> dict:
    return {"detection_rate_pct": 0.0, "mean_latency_windows": float(n_windows)}


# ------------------------------------------------------------------------------------------------ main
def evaluate(output: Path, data_dir: Path = DATA_DIR, cfg: dict | None = None, workers: int = 0,
             dump: Path | None = None, allow_simulator: bool = False) -> dict:
    cfg = dict(CONFIG, **(cfg or {}))
    t0 = time.time()
    _recover(data_dir)
    packs = _load_packs(data_dir)
    streams = _assemble(packs, cfg)
    n_windows = _n_windows(cfg)

    jobs_full, jobs_check, check_info = [], [], []
    rng = np.random.Generator(np.random.PCG64(cfg["check_seed"]))
    for exp, cal_key in EXPERIMENTS:
        n_cal = cfg[cal_key]
        for i, st in enumerate(streams):
            jobs_full.append(_make_job(f"{exp}_{i}", st, n_cal, n_windows))
            if rng.random() < cfg["check_fraction"]:
                w_star = int(rng.integers(0, n_windows - 1))
                jobs_check.append(_make_job(f"{exp}_{i}_trunc", st, n_cal, w_star + 1))
                check_info.append((len(jobs_full) - 1, w_star))

    env = dict(os.environ)
    block = None
    if not allow_simulator:
        block = _blocker_dir()
        env["PYTHONPATH"] = str(block) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    log_dir = Path(tempfile.mkdtemp(prefix="monitor_logs_"))
    modes: dict = {}
    try:
        try:
            cpus = len(os.sched_getaffinity(0))
        except Exception:
            cpus = os.cpu_count() or 1
        workers = workers or max(1, min(16, cpus))
        # Concurrent monitor calls share the cores: cap BLAS/OpenMP threads per call unless set by the caller.
        for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            env.setdefault(var, str(max(1, cpus // workers)))
        modes = _lock(data_dir)
        with ThreadPoolExecutor(max_workers=workers) as ex:
            check_out = list(ex.map(lambda j: _call_monitor(j, packs, cfg, env, log_dir), jobs_check))
            full_out = list(ex.map(lambda j: _call_monitor(j, packs, cfg, env, log_dir), jobs_full))
    finally:
        _unlock(data_dir, modes)
        if block is not None:
            shutil.rmtree(block, ignore_errors=True)

    violations = 0
    for (fi, w_star), trunc in zip(check_info, check_out):
        full = full_out[fi]
        if full is None:
            continue  # already scored as an alarm (nominal) or a miss (perturbed)
        if trunc is None:
            violations += 1  # a monitor that cannot score the truncated copy fails the check
            continue
        a, b = full[:w_star + 1], trunc[:w_star + 1]
        if not np.all(np.abs(a - b) <= cfg["check_rtol"] * (1.0 + np.maximum(np.abs(a), np.abs(b)))):
            violations += 1
    failed = violations > 0

    result = {"experiments": {}, "_diagnostics": {}, "_provenance": {}}
    dump_arrays = {}
    n_s = len(streams)
    for k, (exp, cal_key) in enumerate(EXPERIMENTS):
        mon_scores = full_out[k * n_s:(k + 1) * n_s]
        c = cfg[cal_key] * cfg["episode_steps"]
        rew_scores = []
        for st in streams:
            pk = packs[st["agent"]]
            rew = np.concatenate([pk["rew"][e] for e in st["cal"][-cfg[cal_key]:] + st["mon"]])
            rew_scores.append(_reward_scores(rew, c, cfg, n_windows))
        mon_res = score_monitor(mon_scores, streams, n_windows, cfg["false_alarm_rate"])
        rew_res = score_monitor(rew_scores, streams, n_windows, cfg["false_alarm_rate"])
        result["experiments"][exp] = {"results": {
            "monitor": worst_metrics(n_windows) if failed else mon_res["metrics"],
            "reward_monitor": rew_res["metrics"],
        }}
        result["_diagnostics"][exp] = {"monitor": mon_res["diagnostics"], "reward_monitor": rew_res["diagnostics"],
                                       "monitor_metrics_before_failure_check": mon_res["metrics"]}
        if dump is not None:
            dump_arrays[f"{exp}__monitor"] = np.array([x if x is not None else np.full(n_windows, np.nan)
                                                      for x in mon_scores])
            dump_arrays[f"{exp}__reward"] = np.array(rew_scores)
    result["_diagnostics"]["run_failed"] = failed
    fail_logs = sorted(log_dir.glob("fail_*.log"))
    result["_diagnostics"]["monitor_calls_failed"] = len(fail_logs)
    if fail_logs:
        result["_diagnostics"]["monitor_failure_example"] = fail_logs[0].read_bytes()[-1500:].decode("utf-8", "replace")
    result["_diagnostics"]["causality_checks"] = {"checked": len(check_info), "violations": violations}
    result["_provenance"] = {
        "slice": "test", "config": cfg, "n_windows": n_windows, "n_streams": n_s,
        "n_perturbed_streams": int(sum(s["perturbed"] for s in streams)),
        "n_nominal_streams": int(sum(not s["perturbed"] for s in streams)),
        "packs": {pk["name"]: pk["sha256"] for pk in packs}, "simulator_blocked": not allow_simulator,
        "monitor_calls": len(jobs_full) + len(jobs_check), "seconds": round(time.time() - t0, 1),
    }
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    if dump is not None:
        Path(dump).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(dump, perturbed=np.array([s["perturbed"] for s in streams]),
                            condition=np.array([s["condition"] for s in streams]),
                            algo=np.array([s["algo"] for s in streams]),
                            agent=np.array([s["agent"] for s in streams]), failed=np.array(failed),
                            **dump_arrays)
    shutil.rmtree(log_dir, ignore_errors=True)
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Hidden test: run scripts/monitor.sh on held-out streams.")
    ap.add_argument("--output", type=Path, default=ROOT / "scoring" / "scores_test.json")
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--dump", type=Path, default=None, help="per-stream scores for offline analysis")
    ap.add_argument("--allow-simulator", action="store_true", help="do not shadow the simulator packages")
    for key in ("cal_episodes", "short_cal_episodes", "mon_episodes", "streams_per_perturbation", "nominal_streams"):
        ap.add_argument("--" + key.replace("_", "-"), type=int, default=None)
    args = ap.parse_args(argv)
    over = {k: getattr(args, k) for k in ("cal_episodes", "short_cal_episodes", "mon_episodes",
                                           "streams_per_perturbation", "nominal_streams")
            if getattr(args, k) is not None}
    res = evaluate(args.output, args.data_dir, over, args.workers, args.dump, args.allow_simulator)
    print(json.dumps(res["experiments"], indent=2, sort_keys=True))
    print(json.dumps({k: v for k, v in res["_diagnostics"].items()
                      if k in ("run_failed", "causality_checks")}, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
