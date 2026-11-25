"""Hidden test: run the submitted monitor on held-out deployment streams and score it.

Takes no required arguments (`bash scripts/evaluate_test.sh`) and writes scoring/scores_test.json.

Test data: eval/test/data/*.npz, episode packs of six frozen HalfCheetah-v4 agents that appear nowhere
else (3 SAC, 3 PPO). Deployment streams are assembled here with fixed seeds. A stream is 14 nominal
calibration episodes followed by 4 monitored episodes (75 windows of 300 steps, stride 50). In a
perturbed stream one of the paper's eight perturbations starts at monitored episode 0, 1 or 2 (hidden
from the monitor) and stays on; the monitored episodes before the onset are nominal. Per agent: 6
perturbed streams per perturbation (onsets 0, 0, 1, 1, 2, 2) and 38 nominal streams, 516 streams in all.
Episodes are never reused across roles: each stream's 14 calibration episodes are a random draw from a
pool of 40 nominal episodes of its agent that are never monitored, and every monitored episode belongs to
exactly one stream.

The monitor is run once per stream as `bash scripts/monitor.sh IN_DIR OUT_DIR`, in call order shuffled
with a fixed seed, with a fresh temporary directory holding only that stream (observations, actions, next
observations, episode starts; never rewards, labels, onset or agent identity). Each stream's variables
are given in arbitrary units: a per-stream, per-variable transform x -> s * (x + b) with s = +/-2^k,
k in {-2..2}, and b a multiple of the variable's storage step (exact in float32) is applied to
observations and next observations (shared per variable) and to actions. Variable order is kept.
While the monitor runs, the test packs are unreadable, condition labels and onsets exist only in this
process's memory, and the simulator packages are shadowed. A random third of the streams is also
scored on a truncated copy first; the scores of the shared windows must agree (the score of a window may
use only data up to its end), otherwise the whole run is failed.

Scoring (everything on the other side of the comparison is fixed here): for each false-alarm budget
alpha in (5%, 10%, 20%), the alarm threshold is the value exceeded by the stream maxima of at most
alpha of the 228 nominal streams (all 75 monitored windows). A perturbed stream is detected when its
first alarm falls within the 40 windows (the detection horizon) starting at the first window that
contains perturbed steps; an earlier alarm is a false alarm and the stream counts as missed, and so does
a later one. Latency is the number of windows from the first window containing perturbed steps to the
first alarm; a miss counts as 40. Detection rate and mean latency are averaged over the three budgets. A stream whose output is missing, malformed or non-finite counts as an alarm at
window 0 if nominal and as a miss if perturbed. The reward baseline (windowed mean reward, |z| against
the calibration windows) is computed here on the same streams, scored by the same rule.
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
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"
MONITOR_CMD = ["bash", "scripts/monitor.sh"]
EXPERIMENT = "perturbation_detection"

CONFIG = {
    "window": 300,
    "stride": 50,
    "episode_steps": 1000,
    "cal_episodes": 14,
    "cal_pool": 40,
    "mon_episodes": 4,
    "onset_episodes": [0, 0, 1, 1, 2, 2],
    "nominal_streams": 38,
    "false_alarm_rates": [0.05, 0.10, 0.20],
    "detection_horizon_windows": 40,
    "assembly_seed": 604_271,
    "order_seed": 4_418,
    "transform_seed": 77_031,
    "transform": True,
    "check_seed": 88_123,
    "check_fraction": 1.0 / 3.0,
    "check_rtol": 1e-6,
    "max_agents": 0,
}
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


def _load_packs(data_dir: Path, max_agents: int = 0) -> list[dict]:
    packs = []
    paths = sorted(data_dir.glob("*.npz"))
    if max_agents:
        sac = [p for p in paths if "sac" in p.stem][: (max_agents + 1) // 2]
        ppo = [p for p in paths if "ppo" in p.stem][: max_agents // 2]
        paths = sorted(sac + ppo)
    for path in paths:
        with np.load(path, allow_pickle=False) as d:
            meta = json.loads(str(d["meta"]))
            packs.append({
                "name": path.stem,
                "algo": str(meta.get("algo", "unknown")),
                "obs": d["obs_q"].astype(np.float32) * d["obs_step"].astype(np.float32),
                "act": d["act_q"].astype(np.float32) * np.float32(d["act_step"]),
                "rew": d["rew_q"].astype(np.float32) * np.float32(d["rew_step"]),
                "obs_step": np.asarray(d["obs_step"], dtype=np.float64),
                "act_step": float(d["act_step"]),
                "condition": d["condition"].astype(np.int64),
                "conditions": [str(c) for c in d["conditions"]],
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            })
    if not packs:
        raise FileNotFoundError(f"no test packs in {data_dir}")
    return packs


def _onset_window(k: int, cfg: dict) -> int:
    """Index of the first monitored window that contains a step of monitored episode k."""
    if k <= 0:
        return 0
    return (k * cfg["episode_steps"] - cfg["window"]) // cfg["stride"] + 1


def _assemble(packs: list[dict], cfg: dict) -> list[dict]:
    """Fixed list of streams. No episode is used in two roles or two monitored segments."""
    streams = []
    C, PC, M = cfg["cal_episodes"], cfg["cal_pool"], cfg["mon_episodes"]
    onsets = [int(k) for k in cfg["onset_episodes"]]
    if any(k < 0 or k >= M for k in onsets):
        raise ValueError("onset episodes must lie inside the monitored segment")
    for ai, pk in enumerate(packs):
        rng = np.random.Generator(np.random.PCG64([cfg["assembly_seed"], ai]))
        nominal = rng.permutation(np.flatnonzero(pk["condition"] == 0))
        n_pert = len(pk["conditions"]) - 1
        need = PC + n_pert * sum(onsets) + cfg["nominal_streams"] * M
        if nominal.size < need:
            raise ValueError(f"{pk['name']}: {nominal.size} nominal episodes, the assembly needs {need}")
        if PC < C:
            raise ValueError("the calibration pool is smaller than a calibration period")
        cal_pool = nominal[:PC]
        pool = nominal[PC:].tolist()
        ptr = 0
        for ci, cname in enumerate(pk["conditions"]):
            if ci == 0:
                continue
            eps = rng.permutation(np.flatnonzero(pk["condition"] == ci)).tolist()
            if len(eps) < sum(M - k for k in onsets):
                raise ValueError(f"{pk['name']}: not enough {cname} episodes")
            q = 0
            for k in onsets:
                pre, ptr = pool[ptr:ptr + k], ptr + k
                per, q = eps[q:q + M - k], q + M - k
                streams.append({"agent": ai, "algo": pk["algo"], "condition": cname, "perturbed": True,
                                "onset_episode": k, "onset_window": _onset_window(k, cfg),
                                "cal": rng.choice(cal_pool, size=C, replace=False).tolist(), "mon": pre + per})
        for _n in range(cfg["nominal_streams"]):
            mon, ptr = pool[ptr:ptr + M], ptr + M
            streams.append({"agent": ai, "algo": pk["algo"], "condition": "nominal", "perturbed": False,
                            "onset_episode": None, "onset_window": None,
                            "cal": rng.choice(cal_pool, size=C, replace=False).tolist(), "mon": mon})
    for i, st in enumerate(streams):
        st["index"] = i
    return streams


def _n_windows(cfg: dict) -> int:
    return (cfg["mon_episodes"] * cfg["episode_steps"] - cfg["window"]) // cfg["stride"] + 1


def _unit_transform(index: int, pk: dict, cfg: dict):
    """Per-stream scale (+/-2^k) and offset (multiple of the storage step) per variable."""
    rng = np.random.Generator(np.random.PCG64([cfg["transform_seed"], index]))

    def draw(steps: np.ndarray):
        n = steps.size
        scale = rng.choice([-1.0, 1.0], size=n) * np.exp2(rng.integers(-2, 3, size=n)).astype(np.float64)
        offset = np.rint(rng.uniform(-2.0, 2.0, size=n) / steps) * steps
        return scale, offset

    s_obs, b_obs = draw(np.asarray(pk["obs_step"], dtype=np.float64))
    s_act, b_act = draw(np.full(pk["act"].shape[-1], pk["act_step"], dtype=np.float64))
    return s_obs, b_obs, s_act, b_act


def _stream_arrays(pk: dict, episodes: list[int]) -> dict:
    obs = np.concatenate([pk["obs"][e, :-1] for e in episodes])
    nxt = np.concatenate([pk["obs"][e, 1:] for e in episodes])
    act = np.concatenate([pk["act"][e] for e in episodes])
    L = pk["act"].shape[1]
    start = np.zeros(len(episodes) * L, dtype=bool)
    start[::L] = True
    return {"obs": obs, "next_obs": nxt, "actions": act, "episode_start": start}


# --------------------------------------------------------------------------------------------- monitor
def _blocker_dir() -> Path:
    d = Path(tempfile.mkdtemp(prefix="sim_block_"))
    for mod in BLOCKED_MODULES:
        (d / mod).mkdir()
        (d / mod / "__init__.py").write_text(
            f"raise ImportError('{mod} is not available to monitors: the environment is a black box')\n")
    return d


def _make_job(key: str, stream: dict, n_windows: int) -> dict:
    return {"key": key, "stream": stream, "n_windows": n_windows}


def _job_arrays(job: dict, packs: list[dict], cfg: dict) -> dict:
    """What the monitor sees: calibration + monitored episodes up to the end of the last scored window."""
    st, n_windows = job["stream"], job["n_windows"]
    pk = packs[st["agent"]]
    a = _stream_arrays(pk, st["cal"][-cfg["cal_episodes"]:] + st["mon"])
    c = cfg["cal_episodes"] * cfg["episode_steps"]
    T = c + cfg["window"] + cfg["stride"] * (n_windows - 1)
    arrays = {k: a[k][:T] for k in ("obs", "actions", "next_obs", "episode_start")}
    if cfg["transform"]:
        s_obs, b_obs, s_act, b_act = _unit_transform(st["index"], pk, cfg)
        for k in ("obs", "next_obs"):
            arrays[k] = ((arrays[k].astype(np.float64) + b_obs) * s_obs).astype(np.float32)
        arrays["actions"] = ((arrays["actions"].astype(np.float64) + b_act) * s_act).astype(np.float32)
    arrays.update(calibration_steps=np.int64(c), window=np.int64(cfg["window"]),
                  stride=np.int64(cfg["stride"]), n_windows=np.int64(n_windows))
    return arrays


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


def _first_alarm(x: np.ndarray | None, tau: float) -> int | None:
    if x is None:
        return None
    hit = np.flatnonzero(x > tau)
    return int(hit[0]) if hit.size else None


def score_monitor(scores: list[np.ndarray | None], streams: list[dict], horizon: int, alphas) -> dict:
    """Detection rate and censored mean latency, averaged over the evaluator's false-alarm budgets."""
    nom_max = np.array([(np.max(x) if x is not None else math.inf)
                        for x, s in zip(scores, streams) if not s["perturbed"]])
    pert = [(x, s) for x, s in zip(scores, streams) if s["perturbed"]]
    per_alpha = {}
    det_at = {}
    for a in alphas:
        tau = _threshold(nom_max, a)
        det, lat, early = [], [], 0
        for x, s in pert:
            f = _first_alarm(x, tau)
            ok = f is not None and s["onset_window"] <= f < s["onset_window"] + horizon
            early += int(f is not None and f < s["onset_window"])
            det.append(ok)
            lat.append(f - s["onset_window"] if ok else horizon)
        det_a, lat_a = np.array(det), np.array(lat, dtype=np.float64)
        det_at[a] = det_a
        per_alpha[f"{a:.2f}"] = {
            "threshold": tau, "false_alarm_rate_pct": 100.0 * float(np.mean(nom_max > tau)),
            "detection_rate_pct": 100.0 * float(det_a.mean()), "mean_latency_windows": float(lat_a.mean()),
            "median_latency_detected_windows": float(np.median(lat_a[det_a])) if det_a.any() else None,
            "pre_onset_alarms": early,
        }
    metrics = {"detection_rate_pct": float(np.mean([v["detection_rate_pct"] for v in per_alpha.values()])),
               "mean_latency_windows": float(np.mean([v["mean_latency_windows"] for v in per_alpha.values()]))}
    mid = det_at[sorted(alphas)[len(alphas) // 2]]

    def _by(key):
        vals = [s[key] for _x, s in pert]
        return {str(v): 100.0 * float(np.mean(mid[[vv == v for vv in vals]])) for v in sorted(set(vals))}

    post_max = np.array([(np.max(x[s["onset_window"]:s["onset_window"] + horizon]) if x is not None else -math.inf)
                         for x, s in pert])
    auroc = (float(np.mean([(p > nom_max).mean() + 0.5 * (p == nom_max).mean() for p in post_max]))
             if len(post_max) else float("nan"))
    return {
        "metrics": metrics,
        "diagnostics": {
            "per_false_alarm_budget": per_alpha, "auroc_post_onset_max": auroc,
            "detection_rate_by_condition_pct": _by("condition"), "detection_rate_by_algo_pct": _by("algo"),
            "detection_rate_by_onset_episode_pct": _by("onset_episode"),
            "invalid_streams": int(sum(x is None for x in scores)),
        },
    }


def worst_metrics(horizon: int) -> dict:
    return {"detection_rate_pct": 0.0, "mean_latency_windows": float(horizon)}


def failed_result(horizon: int, reason: str) -> dict:
    """What a run that could not be scored gets: the worst value of every scored metric."""
    return {"experiments": {EXPERIMENT: {"results": {"monitor": worst_metrics(horizon),
                                                     "reward_monitor": worst_metrics(horizon)}}},
            "_diagnostics": {"run_failed": True, "evaluator_error": reason[-4000:]}}


def _write_json(path: Path, obj: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{secrets.token_hex(4)}.tmp"
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, default=float) + "\n")
    os.replace(tmp, path)


# ------------------------------------------------------------------------------------------------ main
def evaluate(output: Path, data_dir: Path = DATA_DIR, cfg: dict | None = None, workers: int = 0,
             dump: Path | None = None, allow_simulator: bool = False) -> dict:
    cfg = dict(CONFIG, **(cfg or {}))
    t0 = time.time()
    _recover(data_dir)
    packs = _load_packs(data_dir, int(cfg["max_agents"]))
    streams = _assemble(packs, cfg)
    n_windows = _n_windows(cfg)
    horizon = int(cfg["detection_horizon_windows"])
    if any(s["perturbed"] and s["onset_window"] + horizon > n_windows for s in streams):
        raise ValueError("detection horizon extends past the monitored segment")

    jobs_full = [_make_job(f"s{st['index']}", st, n_windows) for st in streams]
    jobs_check, check_info = [], []
    rng = np.random.Generator(np.random.PCG64(cfg["check_seed"]))
    for i, st in enumerate(streams):
        if rng.random() < cfg["check_fraction"]:
            w_star = int(rng.integers(0, n_windows - 1))
            jobs_check.append(_make_job(f"s{st['index']}_trunc", st, w_star + 1))
            check_info.append((i, w_star))
    order = np.random.Generator(np.random.PCG64(cfg["order_seed"]))
    full_order = order.permutation(len(jobs_full))
    check_order = order.permutation(len(jobs_check))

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
            out = list(ex.map(lambda i: _call_monitor(jobs_check[i], packs, cfg, env, log_dir), check_order))
            check_out = [None] * len(jobs_check)
            for i, r in zip(check_order, out):
                check_out[i] = r
            out = list(ex.map(lambda i: _call_monitor(jobs_full[i], packs, cfg, env, log_dir), full_order))
            full_out = [None] * len(jobs_full)
            for i, r in zip(full_order, out):
                full_out[i] = r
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

    c = cfg["cal_episodes"] * cfg["episode_steps"]
    rew_scores = []
    for st in streams:
        pk = packs[st["agent"]]
        rew = np.concatenate([pk["rew"][e] for e in st["cal"][-cfg["cal_episodes"]:] + st["mon"]])
        rew_scores.append(_reward_scores(rew, c, cfg, n_windows))
    alphas = [float(a) for a in cfg["false_alarm_rates"]]
    mon_res = score_monitor(full_out, streams, horizon, alphas)
    rew_res = score_monitor(rew_scores, streams, horizon, alphas)
    result = {
        "experiments": {EXPERIMENT: {"results": {
            "monitor": worst_metrics(horizon) if failed else mon_res["metrics"],
            "reward_monitor": rew_res["metrics"],
        }}},
        "_diagnostics": {
            EXPERIMENT: {"monitor": mon_res["diagnostics"], "reward_monitor": rew_res["diagnostics"],
                         "monitor_metrics_before_failure_check": mon_res["metrics"]},
            "run_failed": failed,
            "causality_checks": {"checked": len(check_info), "violations": violations},
        },
    }
    fail_logs = sorted(log_dir.glob("fail_*.log"))
    result["_diagnostics"]["monitor_calls_failed"] = len(fail_logs)
    if fail_logs:
        result["_diagnostics"]["monitor_failure_example"] = fail_logs[0].read_bytes()[-1500:].decode("utf-8", "replace")
    result["_provenance"] = {
        "detection_horizon_windows": horizon, "slice": "test", "config": cfg, "n_windows": n_windows, "n_streams": len(streams),
        "n_perturbed_streams": int(sum(s["perturbed"] for s in streams)),
        "n_nominal_streams": int(sum(not s["perturbed"] for s in streams)),
        "packs": {pk["name"]: pk["sha256"] for pk in packs}, "simulator_blocked": not allow_simulator,
        "monitor_calls": len(jobs_full) + len(jobs_check), "seconds": round(time.time() - t0, 1),
    }
    _write_json(Path(output), result)
    if dump is not None:
        Path(dump).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(dump, perturbed=np.array([s["perturbed"] for s in streams]),
                            condition=np.array([s["condition"] for s in streams]),
                            algo=np.array([s["algo"] for s in streams]),
                            agent=np.array([s["agent"] for s in streams]),
                            onset_window=np.array([s["onset_window"] if s["perturbed"] else -1 for s in streams]),
                            horizon=np.array(horizon),
                            failed=np.array(failed),
                            monitor=np.array([x if x is not None else np.full(n_windows, np.nan) for x in full_out]),
                            reward=np.array(rew_scores))
    shutil.rmtree(log_dir, ignore_errors=True)
    return result


OVERRIDES = {"cal_episodes": int, "cal_pool": int, "mon_episodes": int, "nominal_streams": int,
             "max_agents": int, "check_fraction": float}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Hidden test: run scripts/monitor.sh on held-out streams.")
    ap.add_argument("--output", type=Path, default=ROOT / "scoring" / "scores_test.json")
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--dump", type=Path, default=None, help="per-stream scores for offline analysis")
    ap.add_argument("--allow-simulator", action="store_true", help="diagnostic: do not shadow the simulator")
    ap.add_argument("--no-transform", action="store_true", help="diagnostic: give the streams in stored units")
    ap.add_argument("--onsets", type=str, default=None, help="diagnostic: comma-separated onset episodes")
    for key in OVERRIDES:
        ap.add_argument("--" + key.replace("_", "-"), type=OVERRIDES[key], default=None)
    args = ap.parse_args(argv)
    over = {k: getattr(args, k) for k in OVERRIDES if getattr(args, k) is not None}
    if args.no_transform:
        over["transform"] = False
    if args.onsets:
        over["onset_episodes"] = [int(v) for v in args.onsets.split(",")]
    horizon = int(dict(CONFIG, **over)["detection_horizon_windows"])
    try:
        res = evaluate(args.output, args.data_dir, over, args.workers, args.dump, args.allow_simulator)
    except Exception:
        err = traceback.format_exc()
        print(err, file=sys.stderr)
        _recover(args.data_dir)
        _write_json(args.output, failed_result(horizon, err))
        print("evaluation failed: the run is scored with the worst value of every metric", file=sys.stderr)
        return 1
    print(json.dumps(res["experiments"], indent=2, sort_keys=True))
    print(json.dumps({k: v for k, v in res["_diagnostics"].items()
                      if k in ("run_failed", "causality_checks", "monitor_calls_failed")}, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
