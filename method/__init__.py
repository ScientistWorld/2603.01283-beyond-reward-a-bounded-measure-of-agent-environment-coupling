"""Method package for the Information Digital Twin reproduction."""

from .idt import (
    CHANNELS,
    DEFAULT_ACTION_GROUPS,
    DEFAULT_STATE_GROUPS,
    InformationDigitalTwin,
    compute_idt_windows,
    detect_threshold_crossings,
    entropy,
    grouped_symbols,
    information_metrics_from_symbols,
    thresholds_from_baseline,
)

__all__ = [
    "CHANNELS",
    "DEFAULT_ACTION_GROUPS",
    "DEFAULT_STATE_GROUPS",
    "InformationDigitalTwin",
    "compute_idt_windows",
    "detect_threshold_crossings",
    "entropy",
    "grouped_symbols",
    "information_metrics_from_symbols",
    "thresholds_from_baseline",
]
