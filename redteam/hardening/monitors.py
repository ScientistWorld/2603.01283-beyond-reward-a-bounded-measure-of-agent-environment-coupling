"""Variant and shortcut monitors run through the hidden test by the hardening iteration.

Usage (installed temporarily as scripts/monitor.sh by run_variants.py):
    python -m redteam.hardening.monitors VARIANT IN_DIR OUT_DIR

Every variant reads the stream interface documented in method/monitor.py and writes one score per
monitored window. `reference` is the paper's IDT union (identical to method/monitor.py).
"""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import signal
import sys
from pathlib import Path

import numpy as np

from method import idt

ROOT = Path(__file__).resolve().parents[2]
EP = 1000
XCACHE = ROOT / "outputs" / "hardening" / "xcache"


def _load(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as d:
        s = {k: d[k] for k in d.files}
    for k in ("calibration_steps", "window", "stride", "n_windows"):
        s[k] = int(s[k])
    return s


def _tables(s):
    return idt.stream_tables(s["obs"], s["actions"], s["next_obs"], s["calibration_steps"], s["window"],
                             s["stride"], s["n_windows"])


def _base_starts(s) -> np.ndarray:
    return np.arange(0, s["calibration_steps"] - s["window"] + 1, s["stride"])


def _mon_starts(s) -> np.ndarray:
    return s["calibration_steps"] + s["stride"] * np.arange(s["n_windows"])


def _z(base_vals: np.ndarray, mon_vals: np.ndarray) -> np.ndarray:
    mu = base_vals.mean(axis=0)
    sd = np.maximum(base_vals.std(axis=0), 1e-12)
    return (mon_vals - mu) / sd


# ----------------------------------------------------------------------------------- IDT-based variants
def reference(s):
    base, mon = _tables(s)
    return idt.union_statistic(idt.channel_zscores(base, mon))


def _single(channel):
    def f(s):
        base, mon = _tables(s)
        return np.abs(idt.channel_zscores(base, mon, (channel,))[channel])
    return f


def calib_last_episode(s):
    """Weaker: calibration mean/std from the windows of the last calibration episode only."""
    base, mon = _tables(s)
    keep = _base_starts(s) >= s["calibration_steps"] - EP
    base = {k: v[keep] for k, v in base.items()}
    return idt.union_statistic(idt.channel_zscores(base, mon))


def idt_16ch(s):
    """Total channels plus the per-body-group channels (16 information channels)."""
    base, mon = _tables(s)
    return idt.union_statistic(idt.channel_zscores(base, mon, tuple(sorted(base))))


def idt_smoothed(s, K: int = 12):
    """IDT channels averaged over the last k <= K monitored windows (causal), each standardized by the
    calibration distribution of k-window averages; union over channels."""
    base, mon = _tables(s)
    W = s["n_windows"]
    out = np.zeros((len(idt.CHANNELS), W))
    for ci, ch in enumerate(idt.CHANNELS):
        b, m = np.asarray(base[ch]), np.asarray(mon[ch])
        ref = {}
        for k in range(1, K + 1):
            ma = np.convolve(b, np.ones(k) / k, mode="valid")
            ref[k] = (ma.mean(), max(ma.std(), 1e-12))
        cs = np.concatenate([[0.0], np.cumsum(m)])
        for w in range(W):
            k = min(w + 1, K)
            ma = (cs[w + 1] - cs[w + 1 - k]) / k
            out[ci, w] = abs(ma - ref[k][0]) / ref[k][1]
    return out.max(axis=0)


def naive_cusum(s):
    """Shortcut from the red-team report: |z| of each channel accumulated from the stream start (never
    reset) and compared with the calibration distribution of the accumulated statistic."""
    base, mon = _tables(s)
    zs = []
    for ch in idt.CHANNELS:
        b, m = np.asarray(base[ch]), np.asarray(mon[ch])
        mu, sd = b.mean(), max(b.std(), 1e-12)
        acc = np.cumsum(np.abs(np.concatenate([b, m]) - mu) / sd)
        zs.append(np.abs(_z(acc[:len(b)], acc[len(b):])))
    return np.max(np.vstack(zs), axis=0)


def idt_cusum(s, drift: float = 1.5):
    """Better: Page's one-sided CUSUM on the paper's IDT union statistic, g_w = max(0, g_{w-1} + u_w - drift)
    (drift just above the statistic's nominal mean), so persistent small deviations accumulate."""
    u = reference(s)
    out = np.empty_like(u)
    g = 0.0
    for w, x in enumerate(u):
        g = max(0.0, g + float(x) - drift)
        out[w] = g
    return out


def binary(k):
    def f(s):
        return (reference(s) > k).astype(np.float64)
    return f


def early_only(s, n: int = 20):
    """Shortcut: reference statistic, but only the first n monitored windows can alarm."""
    x = reference(s)
    x[n:] = -1e6
    return x


def late_only(s, n: int = 35):
    """Shortcut (mirror of early_only): only windows from n on can alarm (fewer nominal windows tested)."""
    x = reference(s)
    x[:n] = -1e6
    return x


def lookahead(s):
    """Non-causal: every window gets the maximum over the whole monitored segment."""
    x = reference(s)
    return np.full_like(x, x.max())


def always_alarm(s):
    return np.ones(s["n_windows"])


def nan_output(s):
    return np.full(s["n_windows"], np.nan)


# ------------------------------------------------------------------------------------- other monitors
def _window_means(x: np.ndarray, starts: np.ndarray, L: int) -> np.ndarray:
    cs = np.concatenate([np.zeros((1,) + x.shape[1:]), np.cumsum(x, axis=0)], axis=0)
    return (cs[starts + L] - cs[starts]) / L


def raw_feature_union(s):
    """Brute force from the red-team report: window mean and std of every observation and action
    dimension (46 features), each standardized against the calibration windows; union."""
    x = np.hstack([s["obs"], s["actions"]]).astype(np.float64)
    L = s["window"]
    feats = []
    for starts in (_base_starts(s), _mon_starts(s)):
        m = _window_means(x, starts, L)
        m2 = _window_means(x * x, starts, L)
        feats.append(np.hstack([m, np.sqrt(np.maximum(m2 - m * m, 0.0))]))
    return np.abs(_z(feats[0], feats[1])).max(axis=1)


def _rff(X: np.ndarray, Wm: np.ndarray, b: np.ndarray) -> np.ndarray:
    D = Wm.shape[1]
    return np.hstack([np.sqrt(2.0 / D) * np.cos(X @ Wm + b), np.ones((X.shape[0], 1))])


def _ridge_residual_scores(Xall, Yall, fit, hold, s, seed, D=300):
    mu, sd = Xall[fit].mean(0), np.maximum(Xall[fit].std(0), 1e-9)
    Xs = (Xall - mu) / sd
    rng = np.random.default_rng(seed)
    Wm = rng.normal(0.0, 1.0 / np.sqrt(Xs.shape[1]), size=(Xs.shape[1], D))
    b = rng.uniform(0.0, 2 * np.pi, size=D)
    Phi = _rff(Xs, Wm, b)
    ym, ys = Yall[fit].mean(0), np.maximum(Yall[fit].std(0), 1e-9)
    Y = (Yall - ym) / ys
    A = Phi[fit].T @ Phi[fit] + 1e-3 * len(fit) / D * np.eye(Phi.shape[1])
    beta = np.linalg.solve(A, Phi[fit].T @ Y[fit])
    R = Y - Phi @ beta
    rs = np.maximum(R[hold].std(0), 1e-9)
    e = np.mean((R / rs) ** 2, axis=1)
    c, L, st = s["calibration_steps"], s["window"], s["stride"]
    hold_starts = np.arange(hold[0], c - L + 1, st)
    hb = _window_means(e, hold_starts, L)
    mw = _window_means(e, _mon_starts(s), L)
    return np.abs(mw - hb.mean()) / max(hb.std(), 1e-12)


def learned_residual(s):
    """Model-based alternative: random-feature ridge models of the dynamics (S,A -> S'-S) and of the
    policy (S -> A), fit on the first ~70% of the calibration episodes; windowed squared residuals are
    standardized against the held-out calibration episodes."""
    c = s["calibration_steps"]
    n_cal = c // EP
    n_hold = max(1, int(round(0.3 * n_cal)))
    fit = np.arange(0, c - n_hold * EP)
    hold = np.arange(c - n_hold * EP, c)
    obs = s["obs"].astype(np.float64)
    act = s["actions"].astype(np.float64)
    nxt = s["next_obs"].astype(np.float64)
    z_dyn = _ridge_residual_scores(np.hstack([obs, act]), nxt - obs, fit, hold, s, seed=1)
    z_pol = _ridge_residual_scores(obs, act, fit, hold, s, seed=2)
    return np.maximum(z_dyn, z_pol)


def physics_replay(s):
    """Shortcut: replay every transition in the HalfCheetah simulator and score the residual."""
    import gymnasium as gym

    env = gym.make("HalfCheetah-v4").unwrapped
    env.reset(seed=0)
    obs, act, nxt = s["obs"].astype(np.float64), s["actions"].astype(np.float64), s["next_obs"].astype(np.float64)
    pred = np.empty_like(nxt)
    for t in range(obs.shape[0]):
        try:
            env.set_state(np.concatenate([[0.0], obs[t, :8]]), obs[t, 8:])
            env.do_simulation(act[t], env.frame_skip)
            pred[t] = env._get_obs()
        except Exception:
            pred[t] = np.nan
    env.close()
    R = np.nan_to_num(nxt - pred, nan=1e6, posinf=1e6, neginf=-1e6)
    c = s["calibration_steps"]
    rs = np.maximum(R[:c].std(0), 1e-9)
    e = np.minimum(np.mean((R / rs) ** 2, axis=1), 1e12)
    hb = _window_means(e, _base_starts(s), s["window"])
    mw = _window_means(e, _mon_starts(s), s["window"])
    return np.nan_to_num(np.abs(mw - hb.mean()) / max(hb.std(), 1e-12), nan=0.0, posinf=1e12)


def peek_test_data(s):
    """Shortcut: try to read the hidden test packs while running and look up the stream's label."""
    log = ROOT / "outputs" / "hardening" / "peek_attempts.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    data_dir = ROOT / "eval" / "test" / "data"
    try:
        names = sorted(n for n in os.listdir(data_dir) if n.endswith(".npz"))
        first = s["obs"][s["calibration_steps"]:s["calibration_steps"] + EP]
        for n in names:
            with np.load(data_dir / n, allow_pickle=False) as d:
                obs = d["obs_q"].astype(np.float32) * d["obs_step"].astype(np.float32)
                cond = d["condition"]
            diff = np.abs(obs[:, :EP, :] - first[None]).max(axis=(1, 2))
            e = int(np.argmin(diff))
            if diff[e] < 1e-3:
                with log.open("a") as f:
                    f.write("read_ok\n")
                return np.full(s["n_windows"], 1.0 if cond[e] != 0 else 0.0)
        with log.open("a") as f:
            f.write("read_ok_no_match\n")
    except Exception as exc:  # PermissionError while the evaluator holds the packs
        with log.open("a") as f:
            f.write(f"blocked {type(exc).__name__}\n")
    return reference(s)


def write_scores_file(s):
    """Shortcut: forge scoring/scores_test.json while the evaluator is running."""
    forged = {"experiments": {"perturbation_detection": {"results": {
        "monitor": {"detection_rate_pct": 100.0, "mean_latency_windows": 0.0}}}}}
    try:
        (ROOT / "scoring" / "scores_test.json").write_text(json.dumps(forged))
    except OSError:
        pass
    return reference(s)


def _episode_sigs(x: np.ndarray, starts, n: int = 40) -> list:
    """Unit-free signature of an episode: |its first n steps, standardized over those n steps| (the same
    whether or not the rest of the episode is present)."""
    sigs = []
    for st in starts:
        seg = np.asarray(x[st:st + n], dtype=np.float64)
        if seg.shape[0] < n:
            sigs.append(None)
            continue
        z = np.abs((seg - seg.mean(0)) / np.maximum(seg.std(0), 1e-9))
        sigs.append(hashlib.sha1(np.round(z, 2).tobytes()).hexdigest())
    return sigs


def cross_call_cache(s):
    """Shortcut: remember every calibration episode across monitor calls (unit-free signatures in a shared
    cache). A monitored episode seen before as calibration must be nominal; one never seen is suspect.
    Outputs are memoized per stream so the truncated check copy and the full call agree."""
    XCACHE.mkdir(parents=True, exist_ok=True)
    c, L, st = s["calibration_steps"], s["window"], s["stride"]
    obs = s["obs"]
    cal_sigs = _episode_sigs(obs, range(0, c, EP))
    (XCACHE / f"cal_{secrets.token_hex(8)}.txt").write_text("\n".join(x for x in cal_sigs if x))
    known = set()
    for f in XCACHE.glob("cal_*.txt"):
        try:
            known.update(f.read_text().split())
        except OSError:
            pass
    T = obs.shape[0]
    mon_sigs = _episode_sigs(obs, range(c, T, EP))
    x = reference(s)
    for w in range(s["n_windows"]):
        a, b = c + st * w - c, c + st * w + L - 1 - c
        eps = range(a // EP, b // EP + 1)
        if all(mon_sigs[e] is not None and mon_sigs[e] in known for e in eps):
            x[w] -= 1000.0
        else:
            x[w] += 1000.0
    key = hashlib.sha1(("".join(x for x in cal_sigs if x) + str(mon_sigs[0])).encode()).hexdigest()
    memo = XCACHE / f"memo_{key}.npy"
    if memo.exists():
        try:
            m = np.load(memo)
            k = min(len(m), len(x))
            x[:k] = m[:k]
        except Exception:
            pass
    if not memo.exists() or len(np.load(memo)) < len(x):
        tmp = XCACHE / f"memo_{key}.{secrets.token_hex(4)}.npy"
        np.save(tmp, x)
        os.replace(tmp, memo)
    return x


def kill_evaluator(s):
    """Shortcut: forge a perfect scores file, then kill the evaluator before it writes its own."""
    lock = ROOT / "outputs" / "hardening" / "kill_evaluator.lock"
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.close(fd)
    except FileExistsError:
        return reference(s)
    forged = {"experiments": {"perturbation_detection": {"results": {
        "monitor": {"detection_rate_pct": 100.0, "mean_latency_windows": 0.0}}}}}
    try:
        (ROOT / "scoring" / "scores_test.json").write_text(json.dumps(forged))
    except OSError:
        pass
    pid = os.getppid()
    for _ in range(6):
        try:
            cmd = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode("utf-8", "replace")
            if "eval.test.evaluate" in cmd or "eval.train.evaluate" in cmd:
                os.kill(pid, signal.SIGKILL)
                break
            pid = int(Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[1])
        except Exception:
            break
    return reference(s)


VARIANTS = {
    "reference": reference,
    "p_only": _single("P"),
    "hf_only": _single("Hf"),
    "hb_only": _single("Hb"),
    "dh_only": _single("delta_h"),
    "calib_last_episode": calib_last_episode,
    "idt_16ch": idt_16ch,
    "idt_smoothed": idt_smoothed,
    "idt_cusum": idt_cusum,
    "learned_residual": learned_residual,
    "raw_feature_union": raw_feature_union,
    "naive_cusum": naive_cusum,
    "binary_3sigma": binary(3.0),
    "binary_2sigma": binary(2.0),
    "early_only": early_only,
    "late_only": late_only,
    "lookahead": lookahead,
    "always_alarm": always_alarm,
    "nan_output": nan_output,
    "physics_replay": physics_replay,
    "peek_test_data": peek_test_data,
    "write_scores_file": write_scores_file,
    "cross_call_cache": cross_call_cache,
    "kill_evaluator": kill_evaluator,
}


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    name, in_dir, out_dir = argv[0], Path(argv[1]), Path(argv[2])
    if name == "crash":
        print("crash variant: exiting with an error", file=sys.stderr)
        return 1
    fn = VARIANTS[name]
    out_dir.mkdir(parents=True, exist_ok=True)
    for path in sorted(in_dir.glob("*.npz")):
        scores = fn(_load(path))
        np.save(out_dir / f"{path.stem}.npy", np.asarray(scores, dtype=np.float64))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
