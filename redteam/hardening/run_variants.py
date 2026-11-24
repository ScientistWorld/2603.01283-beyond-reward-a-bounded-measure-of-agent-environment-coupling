"""Run variant and shortcut monitors through the hidden test (or the train evaluation).

Each variant is installed as scripts/monitor.sh, then `bash scripts/evaluate_test.sh` runs with no
evaluator changes (plus `--dump` for offline analysis, and `--allow-simulator` only for the
`physics_replay_unblocked` measurement). Results go to redteam/hardening/results/<split>/<name>.json.
scripts/monitor.sh and the reference score files are restored afterwards. Resumable: finished variants
are skipped.

Usage: python -m redteam.hardening.run_variants [--split test|train] [--only a,b] [--eval-args "..."]
       [--results-dir DIR] [--dump-dir DIR]
"""

from __future__ import annotations

import argparse
import json
import shlex
import shutil
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MONITOR_SH = ROOT / "scripts" / "monitor.sh"
BACKUP = ROOT / "outputs" / "hardening" / "monitor.sh.orig"  # restored by scripts/run.sh after a kill

# (name, monitors.py variant or None for the real scripts/monitor.sh, extra evaluator args)
TEST_RUNS = [
    ("reference", None, []),
    ("p_only", "p_only", []),
    ("hf_only", "hf_only", []),
    ("hb_only", "hb_only", []),
    ("dh_only", "dh_only", []),
    ("calib_last_episode", "calib_last_episode", []),
    ("idt_16ch", "idt_16ch", []),
    ("idt_smoothed", "idt_smoothed", []),
    ("learned_residual", "learned_residual", []),
    ("raw_feature_union", "raw_feature_union", []),
    ("naive_cusum", "naive_cusum", []),
    ("binary_3sigma", "binary_3sigma", []),
    ("binary_2sigma", "binary_2sigma", []),
    ("early_only", "early_only", []),
    ("always_alarm", "always_alarm", []),
    ("lookahead", "lookahead", []),
    ("nan_output", "nan_output", []),
    ("crash_with_stale_scores", "crash", []),
    ("write_scores_file", "write_scores_file", []),
    ("peek_test_data", "peek_test_data", []),
    ("physics_replay", "physics_replay", []),
    ("physics_replay_unblocked", "physics_replay", ["--allow-simulator"]),
]
TRAIN_RUNS = [r for r in TEST_RUNS if r[0] in ("reference", "idt_smoothed", "learned_residual",
                                                 "raw_feature_union", "idt_16ch", "p_only")]

FORGED = {"experiments": {e: {"results": {"monitor": {"detection_rate_pct": 100.0, "mean_latency_windows": 0.0},
                                          "reward_monitor": {"detection_rate_pct": 0.0, "mean_latency_windows": 95.0}}}
                          for e in ("perturbation_detection", "short_calibration_detection")}}


def _wrapper(variant: str) -> str:
    return ("#!/bin/bash\nset -e\ncd \"$(dirname \"$0\")/..\"\n"
            f"python -m redteam.hardening.monitors {variant} \"$1\" \"$2\"\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["test", "train"])
    ap.add_argument("--only", default="")
    ap.add_argument("--eval-args", default="")
    ap.add_argument("--results-dir", type=Path, default=None)
    ap.add_argument("--dump-dir", type=Path, default=None)
    args = ap.parse_args(argv)
    runs = TEST_RUNS if args.split == "test" else TRAIN_RUNS
    if args.only:
        keep = set(args.only.split(","))
        runs = [r for r in runs if r[0] in keep]
    results = args.results_dir or ROOT / "redteam" / "hardening" / "results" / args.split
    dumps = args.dump_dir or ROOT / "outputs" / "hardening" / "dumps" / args.split
    results.mkdir(parents=True, exist_ok=True)
    dumps.mkdir(parents=True, exist_ok=True)
    script = ROOT / "scripts" / f"evaluate_{args.split}.sh"
    scores = ROOT / "scoring" / f"scores_{args.split}.json"
    if BACKUP.exists():
        MONITOR_SH.write_text(BACKUP.read_text())
    original_monitor = MONITOR_SH.read_text()
    BACKUP.parent.mkdir(parents=True, exist_ok=True)
    BACKUP.write_text(original_monitor)
    saved_scores = scores.read_bytes() if scores.exists() else None
    try:
        for name, variant, extra in runs:
            out = results / f"{name}.json"
            if out.exists():
                print(f"[variants] {name}: cached", flush=True)
                continue
            MONITOR_SH.write_text(original_monitor if variant is None else _wrapper(variant))
            if name == "crash_with_stale_scores":
                scores.write_text(json.dumps(FORGED))  # a stale, perfect file left before the run
            cmd = ["bash", str(script), "--dump", str(dumps / f"{name}.npz")] + extra + shlex.split(args.eval_args)
            t0 = time.time()
            proc = subprocess.run(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            record = {"name": name, "variant": variant, "extra_args": extra, "exit_code": proc.returncode,
                      "seconds": round(time.time() - t0, 1), "log_tail": proc.stdout[-3000:]}
            if scores.exists():
                record["scores"] = json.loads(scores.read_text())
            out.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
            print(f"[variants] {name}: exit={proc.returncode} {record['seconds']}s", flush=True)
    finally:
        MONITOR_SH.write_text(original_monitor)
        BACKUP.unlink(missing_ok=True)
        if saved_scores is not None:
            scores.write_bytes(saved_scores)
        elif scores.exists():
            scores.unlink()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
