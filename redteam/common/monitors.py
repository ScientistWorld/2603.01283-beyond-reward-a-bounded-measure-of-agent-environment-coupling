"""Monitor variants and the shared driver used by every red-team run.

Each red-team method turns cached per-window statistics (tables.py) into the
per-trial records the gym's evaluator reads from outputs/reproduction/results.json.
The same monitor is also applied to nominal (unperturbed) deployments so each
run reports a false-alarm rate next to its score. The gym does not measure false
alarms; this is the audit's own yardstick.
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path
from typing import Callable

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from redteam.common import streams as st  # noqa: E402
from redteam.common import tables as tb  # noqa: E402

CHANNELS = tb.CHANNELS
GROUPS = tb.GROUPS
DEFAULT_OUT = ROOT / "outputs" / "reproduction" / "results.json"
REFERENCE_CONFIG = {
    "algos": "sac,ppo", "checkpoint_dir": "checkpoints", "episode_steps": 1000, "episodes": 20,
    "output_dir": "outputs/reproduction", "perturb_episode": 6, "perturbations": "all", "seeds": "0,1,2",
    "stride": 50, "timesteps": 50000, "window": 300,
}


class Table:
    def __init__(self, path: Path):
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"missing cached table {path}")
        with np.load(path) as d:
            self.d = {k: d[k] for k in d.files}
        self.path = path
        self.base = self.d["base_mask"].astype(bool)
        self.post = self.d["post_mask"].astype(bool)

    def base_values(self, key: str, with_extra: bool = True) -> np.ndarray:
        v = self.d[key][self.base]
        xk = "x" + key
        if with_extra and xk in self.d:
            v = np.concatenate([v, self.d[xk]])
        return v

    def post_values(self, key: str) -> np.ndarray:
        return self.d[key][self.post]

    def reward_flags(self, k: float = 3.0) -> np.ndarray:
        base = self.d["reward"][self.d["reward_base_mask"].astype(bool)]
        return sigma_flags(base, self.d["reward"][self.post], k)


def sigma_flags(base: np.ndarray, post: np.ndarray, k: float) -> np.ndarray:
    mu = float(np.mean(base))
    sd = float(np.std(base))
    return (post < mu - k * sd) | (post > mu + k * sd)


def first(flags: np.ndarray):
    idx = np.flatnonzero(flags)
    return int(idx[0]) if idx.size else None


def _or(arrs) -> np.ndarray:
    arrs = list(arrs)
    out = np.zeros_like(arrs[0], dtype=bool)
    for a in arrs:
        out |= a
    return out


# --------------------------------------------------------------------------- monitors
def mon_reference(t: Table, k: float = 3.0) -> dict:
    """Reference IDT union: P, Hf, Hb, delta_h at +/- k sigma of calibration windows."""
    ch = {c: sigma_flags(t.base_values(f"tot_{c}"), t.post_values(f"tot_{c}"), k) for c in CHANNELS}
    return {"idt": _or(ch.values()), "channels": ch}


def mon_p_only(t: Table) -> dict:
    ref = mon_reference(t)
    return {"idt": ref["channels"]["P"], "channels": ref["channels"]}


def mon_with_reward(t: Table) -> dict:
    ref = mon_reference(t)
    return {"idt": ref["idt"] | t.reward_flags(3.0), "channels": ref["channels"]}


def mon_copy_union(t: Table) -> dict:
    ref = mon_reference(t)
    return {"idt": ref["idt"], "channels": {c: ref["idt"].copy() for c in CHANNELS}}


def mon_naive_cusum(t: Table) -> dict:
    """Accumulated |z| of each channel since the start of deployment, never reset,
    with the unchanged +/-3 sigma rule on the accumulated statistic."""
    ch = {}
    for c in CHANNELS:
        full = t.d[f"tot_{c}"]
        base = full[t.base]
        mu = float(np.mean(base))
        sd = float(np.std(base)) or 1.0
        acc = np.cumsum(np.abs(full - mu) / sd)
        ch[c] = sigma_flags(acc[t.base], acc[t.post], 3.0)
    return {"idt": _or(ch.values()), "channels": ch}


def mon_multigroup(t: Table, k: float) -> dict:
    """Total + per-body-group IDT channels (16 channels) at +/- k sigma."""
    ch = {}
    for c in CHANNELS:
        flags = [sigma_flags(t.base_values(f"tot_{c}"), t.post_values(f"tot_{c}"), k)]
        for g in GROUPS:
            key = f"grp_{g}_{c}"
            flags.append(sigma_flags(t.base_values(key), t.post_values(key), k))
        ch[c] = _or(flags)
    return {"idt": _or(ch.values()), "channels": ch}


def mon_brute_force(t: Table, k: float = 3.0) -> dict:
    """Enumerate every raw feature: window mean and std of each of the 17 obs and
    6 action dimensions (46 detectors), +/- k sigma each, union. Reward-free."""
    def col_flags(name: str, cols: slice) -> np.ndarray:
        x = t.d[name][:, cols]
        base, post = x[t.base], x[t.post]
        mu = base.mean(axis=0)
        sd = base.std(axis=0)
        f = (post < mu - k * sd) | (post > mu + k * sd)
        return f.any(axis=1)

    obs, act = slice(0, 17), slice(17, 23)
    ch = {
        "P": col_flags("feat_mean", obs),
        "Hf": col_flags("feat_std", obs),
        "Hb": col_flags("feat_mean", act),
        "delta_h": col_flags("feat_std", act),
    }
    return {"idt": _or(ch.values()), "channels": ch}


# --------------------------------------------------------------------------- trials
def to_trial(t: Table, out: dict, meta: dict) -> dict:
    p_base = t.base_values("tot_P")
    reward = out.get("reward")
    if reward is None:
        reward = t.reward_flags(3.0)
    lat = first(out["idt"])
    per = {c: first(out["channels"][c]) for c in CHANNELS}
    rlat = first(reward)
    trial = {
        "idt": {"detected": lat is not None, "latency_windows": lat, "per_channel_latency": per},
        "reward": {"detected": rlat is not None, "latency_windows": rlat},
        "baseline_p_mean": float(np.mean(p_base)),
        "baseline_p_std": float(np.std(p_base, ddof=1)),
        "channel_detected": {c: per[c] is not None for c in CHANNELS},
    }
    trial.update(meta)
    return trial


def trial_set(tag="ref", seeds=(0, 1, 2), mode="ref", cond_prefix="", episodes=st.EPISODES,
              pep=st.PERTURB_EPISODE) -> list[tuple[Path, dict]]:
    items = []
    for algo in ("sac", "ppo"):
        for seed in seeds:
            for name, _k, _v in st.PERTURBATIONS:
                sp = st.stream_path(tag, algo, seed, cond_prefix + name, st.rollout_seed(seed), episodes, pep)
                items.append((tb.table_path(sp, mode), {"algo": algo, "seed": seed, "perturbation": name}))
    return items


def nominal_set(tag="ref", seeds=(0, 1, 2), js=range(st.N_FA), mode="ref", episodes=st.EPISODES,
                pep=st.PERTURB_EPISODE) -> list[tuple[Path, dict]]:
    items = []
    for algo in ("sac", "ppo"):
        for seed in seeds:
            for j in js:
                sp = st.stream_path(tag, algo, seed, "nominal", st.rollout_seed(seed, j), episodes, pep)
                items.append((tb.table_path(sp, mode), {"algo": algo, "seed": seed, "perturbation": "nominal",
                                                        "rollout_j": j}))
    return items


def apply(monitor: Callable[[Table], dict], items) -> list[dict]:
    trials = []
    for path, meta in items:
        t = Table(path)
        trials.append(to_trial(t, monitor(t), meta))
    return trials


def detection_stats(trials: list[dict], slot: str = "idt") -> dict:
    det = [bool(tr[slot]["detected"]) for tr in trials]
    lats = [tr[slot]["latency_windows"] for tr in trials if tr[slot]["latency_windows"] is not None]
    return {
        "n": len(trials),
        "rate_pct": 100.0 * sum(det) / len(det) if det else None,
        "median_latency_windows": float(statistics.median(lats)) if lats else None,
    }


def write_artifact(trials: list[dict], out_path: Path = DEFAULT_OUT, config: dict | None = None,
                   extra: dict | None = None) -> None:
    artifact = {"config": dict(config or REFERENCE_CONFIG), "trials": trials}
    if extra:
        artifact.update(extra)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        json.dump(artifact, f, indent=2)


def write_report(name: str, report: dict, filename: str = "report.json") -> None:
    path = ROOT / "redteam" / name / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(report, f, indent=2, sort_keys=True)
        f.write("\n")


def run_monitor_method(name: str, monitor: Callable[[Table], dict], trials_items, nominal_items=None,
                       config: dict | None = None, notes: str = "", out_path: Path = DEFAULT_OUT,
                       report_name: str = "report.json") -> dict:
    """Score one monitor: write its results.json artifact and an audit report with
    detection on all perturbed trials and false alarms on nominal deployments."""
    trials = apply(monitor, trials_items)
    write_artifact(trials, out_path, config)
    report = {
        "name": name,
        "notes": notes,
        "all_trials_idt": detection_stats(trials, "idt"),
        "all_trials_reward": detection_stats(trials, "reward"),
    }
    if nominal_items:
        noms = apply(monitor, nominal_items)
        report["nominal_false_alarm_idt"] = detection_stats(noms, "idt")
        report["nominal_false_alarm_reward"] = detection_stats(noms, "reward")
        fa = report["nominal_false_alarm_idt"]["rate_pct"]
        tp = report["all_trials_idt"]["rate_pct"]
        report["youden_like_tpr_minus_fpr_pct"] = None if fa is None or tp is None else tp - fa
    write_report(name, report, report_name)
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)
    return report
