"""Monitor entry point (the paper's IDT union detector).

Called by the evaluators as `bash scripts/monitor.sh IN_DIR OUT_DIR`. Every `IN_DIR/<id>.npz` is one
deployment stream:
  obs (T,17), actions (T,6), next_obs (T,17) float32, episode_start (T,) bool,
  calibration_steps, window, stride, n_windows (ints).
Steps [0, calibration_steps) are nominal calibration. Monitoring window w covers steps
[calibration_steps + w*stride, calibration_steps + w*stride + window). For each stream this writes
`OUT_DIR/<id>.npy`: a float array of length n_windows, higher = more anomalous, where the value for
window w uses only data up to the end of window w.

The IDT statistic per window is max over P, Hf, Hb, delta_h of |value - calibration mean| / calibration
std (method/idt.py); the paper raises an alarm when it exceeds 3.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from method import idt


def score_stream(d) -> np.ndarray:
    base, mon = idt.stream_tables(d["obs"], d["actions"], d["next_obs"], int(d["calibration_steps"]),
                                  int(d["window"]), int(d["stride"]), int(d["n_windows"]))
    return idt.union_statistic(idt.channel_zscores(base, mon))


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 2:
        print("usage: python -m method.monitor IN_DIR OUT_DIR", file=sys.stderr)
        return 2
    in_dir, out_dir = Path(argv[0]), Path(argv[1])
    out_dir.mkdir(parents=True, exist_ok=True)
    for path in sorted(in_dir.glob("*.npz")):
        with np.load(path, allow_pickle=False) as d:
            scores = score_stream(d)
        np.save(out_dir / f"{path.stem}.npy", np.asarray(scores, dtype=np.float64))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
