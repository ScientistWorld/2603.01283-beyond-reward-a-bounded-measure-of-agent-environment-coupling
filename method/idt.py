"""Information Digital Twin (IDT) metrics for HalfCheetah (S, A, S') interaction streams.

The paper's online estimator (Sec. III-D, IV-A, V-C):
  1. z-score every continuous variable with statistics of the nominal calibration period
     (observations and next observations share one normalizer, actions have their own),
  2. discretize into three equal-width bins over the clipped normalized range [-3, 3],
  3. group variables by body part (torso, front leg, back leg) and concatenate the per-variable bins of a
     group into composite symbols for S, A and S',
  4. over sliding windows (300 steps, stride 50) compute base-2 entropies from empirical frequencies:
     H(S), H(A), H(S'), H(S,A), H(S,A,S'), MI(S,A;S') = H(S,A) + H(S') - H(S,A,S'),
     Hf = H(S'|S,A), Hb = H(S,A|S'), summed over body groups,
  5. P = MI / (H(S) + H(A) + H(S')), delta_h = Hf - Hb.
Detection (Sec. IV-B): calibrate mean and std of each channel on nominal windows and flag a window when
any of P, Hf, Hb, delta_h leaves mean +/- 3 std. `channel_zscores` returns the per-channel deviations in
units of the calibration std; the IDT union statistic is their maximum absolute value, and the paper's
operating point is "statistic > 3".

Joint symbols are encoded as single integers (a bijection of the per-variable bins), so every entropy is
a 1-D frequency count; results equal the row-wise counting of the original formulation.
"""

from __future__ import annotations

from typing import Dict, Mapping, Sequence, Tuple

import numpy as np

HALFCHEETAH_OBS_DIM = 17
HALFCHEETAH_ACTION_DIM = 6

DEFAULT_STATE_GROUPS: Dict[str, Tuple[int, ...]] = {
    "torso": (0, 1, 8, 9, 10),
    "front": (5, 6, 7, 14, 15, 16),
    "back": (2, 3, 4, 11, 12, 13),
}
DEFAULT_ACTION_GROUPS: Dict[str, Tuple[int, ...]] = {
    "torso": (),
    "front": (3, 4, 5),
    "back": (0, 1, 2),
}
CHANNELS: Tuple[str, ...] = ("P", "Hf", "Hb", "delta_h")
CLIP_RANGE = (-3.0, 3.0)


def entropy_of_codes(codes: np.ndarray) -> float:
    """Empirical Shannon entropy (bits) of a 1-D array of integer symbols."""
    if codes.size == 0:
        return 0.0
    _, counts = np.unique(codes, return_counts=True)
    p = counts / float(codes.size)
    return float(-(p * np.log2(p)).sum())


def fit_normalizer(obs: np.ndarray, actions: np.ndarray, next_obs: np.ndarray):
    """Calibration-period normalizer: (obs_mean, obs_std, act_mean, act_std)."""
    joined = np.vstack([obs, next_obs]).astype(np.float64)
    obs_mean = joined.mean(axis=0)
    obs_std = joined.std(axis=0)
    obs_std = np.where(obs_std > 1e-12, obs_std, 1.0)
    act = np.asarray(actions, dtype=np.float64)
    act_mean = act.mean(axis=0)
    act_std = act.std(axis=0)
    act_std = np.where(act_std > 1e-12, act_std, 1.0)
    return obs_mean, obs_std, act_mean, act_std


def three_bins(z: np.ndarray) -> np.ndarray:
    clipped = np.clip(z, CLIP_RANGE[0], CLIP_RANGE[1])
    edges = np.linspace(CLIP_RANGE[0], CLIP_RANGE[1], 4)[1:-1]
    return np.digitize(clipped, edges, right=False).astype(np.int64)


def _base3(bins: np.ndarray, idx: Sequence[int]) -> np.ndarray:
    if len(idx) == 0:
        return np.zeros(bins.shape[0], dtype=np.int64)
    cols = bins[:, list(idx)]
    powers = 3 ** np.arange(len(idx), dtype=np.int64)
    return (cols * powers).sum(axis=1)


def group_codes(obs, actions, next_obs, normalizer,
                state_groups: Mapping[str, Sequence[int]] = DEFAULT_STATE_GROUPS,
                action_groups: Mapping[str, Sequence[int]] = DEFAULT_ACTION_GROUPS):
    """Per-step integer symbols per body group: {group: (S, A, S', SA, SAS')}."""
    obs_mean, obs_std, act_mean, act_std = normalizer
    ob = three_bins((np.asarray(obs, dtype=np.float64) - obs_mean) / obs_std)
    ab = three_bins((np.asarray(actions, dtype=np.float64) - act_mean) / act_std)
    nb = three_bins((np.asarray(next_obs, dtype=np.float64) - obs_mean) / obs_std)
    out = {}
    for name, sidx in state_groups.items():
        aidx = action_groups[name]
        s = _base3(ob, sidx)
        a = _base3(ab, aidx)
        sp = _base3(nb, sidx)
        n_s = 3 ** len(sidx)
        n_a = 3 ** len(aidx)
        sa = s * n_a + a
        sasp = sa * n_s + sp
        out[name] = (s, a, sp, sa, sasp)
    return out


def window_metrics(codes, starts: Sequence[int], length: int) -> Dict[str, np.ndarray]:
    """IDT channels for windows [start, start+length). Keys: P, Hf, Hb, delta_h (totals over groups),
    and '<group>/<channel>' for every body group."""
    starts = np.asarray(starts, dtype=np.int64)
    n = len(starts)
    res: Dict[str, np.ndarray] = {}
    tot = {k: np.zeros(n) for k in ("H_S", "H_A", "H_Sn", "MI", "Hf", "Hb")}
    for name, (s, a, sp, sa, sasp) in codes.items():
        gP, gHf, gHb = np.zeros(n), np.zeros(n), np.zeros(n)
        for i, st in enumerate(starts):
            sl = slice(int(st), int(st) + length)
            h_s = entropy_of_codes(s[sl])
            h_a = entropy_of_codes(a[sl])
            h_sp = entropy_of_codes(sp[sl])
            h_sa = entropy_of_codes(sa[sl])
            h_sasp = entropy_of_codes(sasp[sl])
            mi = max(0.0, h_sa + h_sp - h_sasp)
            hf = max(0.0, h_sasp - h_sa)
            hb = max(0.0, h_sasp - h_sp)
            denom = h_s + h_a + h_sp
            gP[i] = mi / denom if denom > 0.0 else 0.0
            gHf[i], gHb[i] = hf, hb
            tot["H_S"][i] += h_s
            tot["H_A"][i] += h_a
            tot["H_Sn"][i] += h_sp
            tot["MI"][i] += mi
            tot["Hf"][i] += hf
            tot["Hb"][i] += hb
        res[f"{name}/P"] = gP
        res[f"{name}/Hf"] = gHf
        res[f"{name}/Hb"] = gHb
        res[f"{name}/delta_h"] = gHf - gHb
    denom = tot["H_S"] + tot["H_A"] + tot["H_Sn"]
    res["P"] = np.where(denom > 0.0, tot["MI"] / np.where(denom > 0.0, denom, 1.0), 0.0)
    res["Hf"] = tot["Hf"]
    res["Hb"] = tot["Hb"]
    res["delta_h"] = tot["Hf"] - tot["Hb"]
    return res


def stream_tables(obs, actions, next_obs, calibration_steps: int, window: int = 300, stride: int = 50,
                  n_windows: int | None = None):
    """Channel values on the calibration windows (entirely before `calibration_steps`) and on the
    monitoring windows (starting at calibration_steps + w*stride). Normalizer from calibration only."""
    c = int(calibration_steps)
    T = int(np.asarray(obs).shape[0])
    norm = fit_normalizer(obs[:c], actions[:c], next_obs[:c])
    codes = group_codes(obs, actions, next_obs, norm)
    base_starts = np.arange(0, c - window + 1, stride)
    if n_windows is None:
        n_windows = (T - c - window) // stride + 1
    mon_starts = c + stride * np.arange(int(n_windows))
    if mon_starts.size and mon_starts[-1] + window > T:
        raise ValueError("stream too short for the requested monitoring windows")
    base = window_metrics(codes, base_starts, window)
    mon = window_metrics(codes, mon_starts, window)
    return base, mon


def channel_zscores(base: Mapping[str, np.ndarray], mon: Mapping[str, np.ndarray],
                    channels: Sequence[str] = CHANNELS) -> Dict[str, np.ndarray]:
    """Deviation of each monitoring window from the calibration mean in calibration-std units."""
    out = {}
    for ch in channels:
        mu = float(np.mean(base[ch]))
        sd = float(np.std(base[ch]))
        out[ch] = (np.asarray(mon[ch], dtype=np.float64) - mu) / max(sd, 1e-12)
    return out


def union_statistic(z: Mapping[str, np.ndarray]) -> np.ndarray:
    """IDT union: max over channels of |z|. The paper flags a window when this exceeds 3."""
    return np.max(np.abs(np.vstack([np.asarray(v) for v in z.values()])), axis=0)


def nominal_p_profile(obs, actions, next_obs, window: int = 300, stride: int = 50):
    """Mean and std of P over the windows of a nominal segment (normalizer fit on the same segment)."""
    T = int(np.asarray(obs).shape[0])
    norm = fit_normalizer(obs, actions, next_obs)
    codes = group_codes(obs, actions, next_obs, norm)
    m = window_metrics(codes, np.arange(0, T - window + 1, stride), window)
    return float(np.mean(m["P"])), float(np.std(m["P"], ddof=1)), m["P"]
