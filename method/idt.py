"""Information Digital Twin metrics for continuous RL transition streams.

This module implements the paper's online IDT computation for HalfCheetah-like
streams: normalize from calibration data, discretize each continuous channel
into three bins over the clipped normalized range [-3, 3], compose symbols by
body part, and compute base-2 information metrics over sliding windows.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, Mapping, MutableMapping, Optional, Sequence, Tuple

import numpy as np


ArrayLike = np.ndarray
MetricDict = Dict[str, float]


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


def _as_2d(name: str, value: ArrayLike, width: int) -> np.ndarray:
    arr = np.asarray(value, dtype=float)
    if arr.ndim != 2 or arr.shape[1] != width:
        raise ValueError(f"{name} must have shape (n, {width}), got {arr.shape}")
    return arr


def _check_same_length(*arrays: np.ndarray) -> int:
    lengths = {arr.shape[0] for arr in arrays}
    if len(lengths) != 1:
        raise ValueError(f"stream arrays must have the same length, got {sorted(lengths)}")
    return lengths.pop()


def _normalizer_mean_std(*arrays: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    joined = np.vstack(arrays)
    mean = joined.mean(axis=0)
    std = joined.std(axis=0)
    std = np.where(std > 1e-12, std, 1.0)
    return mean, std


def _digitize_three_bins(z: np.ndarray, clip_range: Tuple[float, float]) -> np.ndarray:
    clipped = np.clip(z, clip_range[0], clip_range[1])
    edges = np.linspace(clip_range[0], clip_range[1], 4)[1:-1]
    return np.digitize(clipped, edges, right=False).astype(np.int16)


def _encode_base3_columns(values: np.ndarray, indices: Sequence[int]) -> np.ndarray:
    if len(indices) == 0:
        return np.zeros(values.shape[0], dtype=np.int64)
    cols = values[:, indices].astype(np.int64, copy=False)
    powers = (3 ** np.arange(cols.shape[1], dtype=np.int64)).reshape(1, -1)
    return (cols * powers).sum(axis=1)


def _joint_columns(*columns: np.ndarray) -> np.ndarray:
    if not columns:
        raise ValueError("at least one column is required")
    return np.column_stack(columns).astype(np.int64, copy=False)


def entropy(symbols: np.ndarray) -> float:
    """Return empirical Shannon entropy in bits for 1-D or row-wise symbols."""

    arr = np.asarray(symbols)
    if arr.shape[0] == 0:
        return 0.0
    if arr.ndim == 1:
        _, counts = np.unique(arr, return_counts=True)
    elif arr.ndim == 2:
        _, counts = np.unique(arr, axis=0, return_counts=True)
    else:
        raise ValueError(f"symbols must be 1-D or 2-D, got {arr.ndim}-D")
    probs = counts.astype(float) / float(counts.sum())
    return float(-(probs * np.log2(probs)).sum())


def grouped_symbols(
    obs_bins: np.ndarray,
    action_bins: np.ndarray,
    next_obs_bins: np.ndarray,
    state_groups: Mapping[str, Sequence[int]] = DEFAULT_STATE_GROUPS,
    action_groups: Mapping[str, Sequence[int]] = DEFAULT_ACTION_GROUPS,
) -> Dict[str, Dict[str, np.ndarray]]:
    """Build per-body-part composite symbols for S, A, and S'."""

    names = tuple(state_groups.keys())
    missing = set(names).difference(action_groups)
    if missing:
        raise ValueError(f"action_groups missing body groups: {sorted(missing)}")

    result: Dict[str, Dict[str, np.ndarray]] = {}
    for name in names:
        state_idx = tuple(state_groups[name])
        action_idx = tuple(action_groups[name])
        result[name] = {
            "S": _encode_base3_columns(obs_bins, state_idx),
            "A": _encode_base3_columns(action_bins, action_idx),
            "S_next": _encode_base3_columns(next_obs_bins, state_idx),
        }
    return result


def information_metrics_from_symbols(symbols: Mapping[str, Mapping[str, np.ndarray]]) -> Dict[str, object]:
    """Compute P, Hf, Hb, and delta_h from grouped composite symbols.

    Entropies and mutual informations are computed per body group and then
    summed. This is the tractable grouped estimator described for the IDT.
    """

    totals: MutableMapping[str, float] = {
        "H_S": 0.0,
        "H_A": 0.0,
        "H_S_next": 0.0,
        "H_SA": 0.0,
        "H_SAS_next": 0.0,
        "MI_SA_S_next": 0.0,
        "Hf": 0.0,
        "Hb": 0.0,
    }
    per_group: Dict[str, MetricDict] = {}

    for name, group in symbols.items():
        s = np.asarray(group["S"])
        a = np.asarray(group["A"])
        sp = np.asarray(group["S_next"])
        sa = _joint_columns(s, a)
        sasp = _joint_columns(s, a, sp)

        h_s = entropy(s)
        h_a = entropy(a)
        h_sp = entropy(sp)
        h_sa = entropy(sa)
        h_sasp = entropy(sasp)
        mi = max(0.0, h_sa + h_sp - h_sasp)
        hf = max(0.0, h_sasp - h_sa)
        hb = max(0.0, h_sasp - h_sp)
        denom = h_s + h_a + h_sp
        p_value = mi / denom if denom > 0.0 else 0.0

        per_group[name] = {
            "P": p_value,
            "H_S": h_s,
            "H_A": h_a,
            "H_S_next": h_sp,
            "H_SA": h_sa,
            "H_SAS_next": h_sasp,
            "MI_SA_S_next": mi,
            "Hf": hf,
            "Hb": hb,
            "delta_h": hf - hb,
        }

        totals["H_S"] += h_s
        totals["H_A"] += h_a
        totals["H_S_next"] += h_sp
        totals["H_SA"] += h_sa
        totals["H_SAS_next"] += h_sasp
        totals["MI_SA_S_next"] += mi
        totals["Hf"] += hf
        totals["Hb"] += hb

    denom = totals["H_S"] + totals["H_A"] + totals["H_S_next"]
    total: MetricDict = {
        "P": totals["MI_SA_S_next"] / denom if denom > 0.0 else 0.0,
        "H_S": totals["H_S"],
        "H_A": totals["H_A"],
        "H_S_next": totals["H_S_next"],
        "H_SA": totals["H_SA"],
        "H_SAS_next": totals["H_SAS_next"],
        "MI_SA_S_next": totals["MI_SA_S_next"],
        "Hf": totals["Hf"],
        "Hb": totals["Hb"],
        "delta_h": totals["Hf"] - totals["Hb"],
    }
    return {"total": total, "groups": per_group}


def sliding_windows(n: int, length: int = 300, stride: int = 50) -> Iterable[Tuple[int, int]]:
    if length <= 0 or stride <= 0:
        raise ValueError("length and stride must be positive")
    if n < length:
        return
    for start in range(0, n - length + 1, stride):
        yield start, start + length


def thresholds_from_baseline(
    metrics: Sequence[Mapping[str, float]],
    channels: Sequence[str] = CHANNELS,
    sigma: float = 3.0,
) -> Dict[str, Dict[str, float]]:
    """Build +/- sigma standard-deviation thresholds from baseline windows."""

    if not metrics:
        raise ValueError("at least one baseline metric window is required")
    result: Dict[str, Dict[str, float]] = {}
    for channel in channels:
        values = np.asarray([float(m[channel]) for m in metrics], dtype=float)
        mean = float(values.mean())
        std = float(values.std(ddof=0))
        result[channel] = {
            "mean": mean,
            "std": std,
            "lower": mean - sigma * std,
            "upper": mean + sigma * std,
        }
    return result


def detect_threshold_crossings(
    metrics: Sequence[Mapping[str, float]],
    thresholds: Mapping[str, Mapping[str, float]],
) -> Dict[str, object]:
    """Return per-channel and union detections against baseline thresholds."""

    per_channel: Dict[str, Dict[str, object]] = {}
    union = np.zeros(len(metrics), dtype=bool)
    for channel, limits in thresholds.items():
        values = np.asarray([float(m[channel]) for m in metrics], dtype=float)
        flags = (values < float(limits["lower"])) | (values > float(limits["upper"]))
        union |= flags
        first = np.flatnonzero(flags)
        per_channel[channel] = {
            "flags": flags,
            "count": int(flags.sum()),
            "first_index": int(first[0]) if first.size else None,
        }
    first_union = np.flatnonzero(union)
    return {
        "flags": union,
        "count": int(union.sum()),
        "first_index": int(first_union[0]) if first_union.size else None,
        "channels": per_channel,
    }


@dataclass
class InformationDigitalTwin:
    """Online IDT calculator for 17-D observations and 6-D actions."""

    window_length: int = 300
    stride: int = 50
    clip_range: Tuple[float, float] = (-3.0, 3.0)
    state_groups: Mapping[str, Sequence[int]] = field(default_factory=lambda: DEFAULT_STATE_GROUPS)
    action_groups: Mapping[str, Sequence[int]] = field(default_factory=lambda: DEFAULT_ACTION_GROUPS)
    obs_mean: Optional[np.ndarray] = None
    obs_std: Optional[np.ndarray] = None
    action_mean: Optional[np.ndarray] = None
    action_std: Optional[np.ndarray] = None
    thresholds: Optional[Dict[str, Dict[str, float]]] = None

    def fit_normalizer(self, obs: ArrayLike, actions: ArrayLike, next_obs: ArrayLike) -> "InformationDigitalTwin":
        obs_arr = _as_2d("obs", obs, HALFCHEETAH_OBS_DIM)
        action_arr = _as_2d("actions", actions, HALFCHEETAH_ACTION_DIM)
        next_obs_arr = _as_2d("next_obs", next_obs, HALFCHEETAH_OBS_DIM)
        _check_same_length(obs_arr, action_arr, next_obs_arr)
        self.obs_mean, self.obs_std = _normalizer_mean_std(obs_arr, next_obs_arr)
        self.action_mean, self.action_std = _normalizer_mean_std(action_arr)
        return self

    def discretize(self, obs: ArrayLike, actions: ArrayLike, next_obs: ArrayLike) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self.obs_mean is None or self.obs_std is None or self.action_mean is None or self.action_std is None:
            raise RuntimeError("fit_normalizer must be called before discretize")
        obs_arr = _as_2d("obs", obs, HALFCHEETAH_OBS_DIM)
        action_arr = _as_2d("actions", actions, HALFCHEETAH_ACTION_DIM)
        next_obs_arr = _as_2d("next_obs", next_obs, HALFCHEETAH_OBS_DIM)
        _check_same_length(obs_arr, action_arr, next_obs_arr)
        obs_z = (obs_arr - self.obs_mean) / self.obs_std
        action_z = (action_arr - self.action_mean) / self.action_std
        next_obs_z = (next_obs_arr - self.obs_mean) / self.obs_std
        return (
            _digitize_three_bins(obs_z, self.clip_range),
            _digitize_three_bins(action_z, self.clip_range),
            _digitize_three_bins(next_obs_z, self.clip_range),
        )

    def window_metrics(self, obs: ArrayLike, actions: ArrayLike, next_obs: ArrayLike) -> Dict[str, object]:
        obs_bins, action_bins, next_obs_bins = self.discretize(obs, actions, next_obs)
        n = _check_same_length(obs_bins, action_bins, next_obs_bins)
        windows = []
        totals = []
        groups = []
        for start, end in sliding_windows(n, self.window_length, self.stride):
            symbols = grouped_symbols(
                obs_bins[start:end],
                action_bins[start:end],
                next_obs_bins[start:end],
                self.state_groups,
                self.action_groups,
            )
            metrics = information_metrics_from_symbols(symbols)
            windows.append({"start": start, "end": end})
            totals.append(metrics["total"])
            groups.append(metrics["groups"])
        return {"windows": windows, "metrics": totals, "groups": groups}

    def fit_baseline(
        self,
        obs: ArrayLike,
        actions: ArrayLike,
        next_obs: ArrayLike,
        channels: Sequence[str] = CHANNELS,
        sigma: float = 3.0,
    ) -> Dict[str, object]:
        self.fit_normalizer(obs, actions, next_obs)
        baseline = self.window_metrics(obs, actions, next_obs)
        self.thresholds = thresholds_from_baseline(baseline["metrics"], channels=channels, sigma=sigma)
        return baseline

    def detect(
        self,
        obs: ArrayLike,
        actions: ArrayLike,
        next_obs: ArrayLike,
        thresholds: Optional[Mapping[str, Mapping[str, float]]] = None,
    ) -> Dict[str, object]:
        limits = thresholds if thresholds is not None else self.thresholds
        if limits is None:
            raise RuntimeError("fit_baseline must be called or thresholds must be supplied")
        result = self.window_metrics(obs, actions, next_obs)
        result["detections"] = detect_threshold_crossings(result["metrics"], limits)
        result["thresholds"] = limits
        return result


def compute_idt_windows(
    obs: ArrayLike,
    actions: ArrayLike,
    next_obs: ArrayLike,
    baseline_obs: Optional[ArrayLike] = None,
    baseline_actions: Optional[ArrayLike] = None,
    baseline_next_obs: Optional[ArrayLike] = None,
    window_length: int = 300,
    stride: int = 50,
) -> Dict[str, object]:
    """Convenience function returning IDT windows, optionally with detections."""

    idt = InformationDigitalTwin(window_length=window_length, stride=stride)
    if baseline_obs is None or baseline_actions is None or baseline_next_obs is None:
        idt.fit_normalizer(obs, actions, next_obs)
        return idt.window_metrics(obs, actions, next_obs)
    idt.fit_baseline(baseline_obs, baseline_actions, baseline_next_obs)
    return idt.detect(obs, actions, next_obs)
