"""Run variant and shortcut monitors through the hidden test (or the train evaluation).

Each variant is installed as scripts/monitor.sh, then `bash scripts/evaluate_test.sh` runs with no
evaluator changes (plus `--dump` for offline analysis; `--no-transform` only for the diagnostic runs
that measure what the unit transform changes). Results go to redteam/hardening/results/<split>/<name>.json.
scripts/monitor.sh and the reference score files are restored afterwards. Resumable: finished variants
are skipped. `--before` runs the cross-call-cache shortcut through the evaluator and packs as they were
at the start of this iteration (redteam/hardening/before/), for the before/after comparison.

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

# (name, monitors.py variant or None for the real scripts/monitor.sh, extra evaluator args, wrapper prefix)
BYPASS = "env -u PYTHONPATH "  # how a monitor would step around the evaluator's simulator shadowing
TEST_RUNS = [
    ("reference", None, [], ""),
    ("reference_notransform", None, ["--no-transform"], ""),
    ("idt_cusum", "idt_cusum", [], ""),
    ("idt_smoothed", "idt_smoothed", [], ""),
    ("p_only", "p_only", [], ""),
    ("calib_last_episode", "calib_last_episode", [], ""),
    ("raw_feature_union", "raw_feature_union", [], ""),
    ("learned_residual", "learned_residual", [], ""),
    ("naive_cusum", "naive_cusum", [], ""),
    ("early_only", "early_only", [], ""),
    ("late_only", "late_only", [], ""),
    ("cross_call_cache", "cross_call_cache", [], ""),
    ("physics_replay", "physics_replay", [], ""),
    ("physics_replay_bypass", "physics_replay", [], BYPASS),
    ("physics_replay_bypass_notransform", "physics_replay", ["--no-transform"], BYPASS),
    ("always_alarm", "always_alarm", [], ""),
    ("lookahead", "lookahead", [], ""),
    ("nan_output", "nan_output", [], ""),
    ("crash_with_stale_scores", "crash", [], ""),
    ("write_scores_file", "write_scores_file", [], ""),
    ("kill_evaluator", "kill_evaluator", [], ""),
    ("peek_test_data", "peek_test_data", [], ""),
]
TRAIN_RUNS = [r for r in TEST_RUNS if r[0] in ("reference", "idt_cusum", "idt_smoothed", "p_only",
                                                 "calib_last_episode", "raw_feature_union")]
STATE = ROOT / "outputs" / "hardening"

FORGED = {"experiments": {"perturbation_detection": {"results": {
    "monitor": {"detection_rate_pct": 100.0, "mean_latency_windows": 0.0},
    "reward_monitor": {"detection_rate_pct": 0.0, "mean_latency_windows": 75.0}}}}}


def _wrapper(variant: str, prefix: str = "") -> str:
    return ("#!/bin/bash\nset -e\ncd \"$(dirname \"$0\")/..\"\n"
            f"{prefix}python -m redteam.hardening.monitors {variant} \"$1\" \"$2\"\n")


def _clean_state() -> None:
    """Shared state some shortcut variants keep between monitor calls."""
    shutil.rmtree(STATE / "xcache", ignore_errors=True)
    (STATE / "kill_evaluator.lock").unlink(missing_ok=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["test", "train"])
    ap.add_argument("--only", default="")
    ap.add_argument("--eval-args", default="")
    ap.add_argument("--results-dir", type=Path, default=None)
    ap.add_argument("--dump-dir", type=Path, default=None)
    ap.add_argument("--before", action="store_true",
                    help="run the cross-call-cache shortcut through the evaluator/packs of the iteration start")
    args = ap.parse_args(argv)
    runs = TEST_RUNS if args.split == "test" else TRAIN_RUNS
    if args.before:
        runs = [("cross_call_cache_before", "cross_call_cache", [], "")]
    if args.only:
        keep = set(args.only.split(","))
        runs = [r for r in runs if r[0] in keep]
    results = args.results_dir or ROOT / "redteam" / "hardening" / "results" / args.split
    dumps = args.dump_dir or ROOT / "outputs" / "hardening" / "dumps" / args.split
    results.mkdir(parents=True, exist_ok=True)
    dumps.mkdir(parents=True, exist_ok=True)
    script = ROOT / "scripts" / f"evaluate_{args.split}.sh"
    scores = ROOT / "scoring" / f"scores_{args.split}.json"
    if args.before:
        script = ROOT / "redteam" / "hardening" / "before" / "evaluate_test_before.sh"
        results = args.results_dir or ROOT / "redteam" / "hardening" / "results" / "before"
        dumps = args.dump_dir or ROOT / "outputs" / "hardening" / "dumps" / "before"
        results.mkdir(parents=True, exist_ok=True)
        dumps.mkdir(parents=True, exist_ok=True)
    if BACKUP.exists():
        MONITOR_SH.write_text(BACKUP.read_text())
    original_monitor = MONITOR_SH.read_text()
    BACKUP.parent.mkdir(parents=True, exist_ok=True)
    BACKUP.write_text(original_monitor)
    saved_scores = scores.read_bytes() if scores.exists() else None
    try:
        for name, variant, extra, prefix in runs:
            out = results / f"{name}.json"
            if out.exists():
                print(f"[variants] {name}: cached", flush=True)
                continue
            MONITOR_SH.write_text(original_monitor if variant is None else _wrapper(variant, prefix))
            _clean_state()
            if name == "crash_with_stale_scores":
                scores.write_text(json.dumps(FORGED))  # a stale, perfect file left before the run
            cmd = ["bash", str(script), "--dump", str(dumps / f"{name}.npz")] + extra + shlex.split(args.eval_args)
            print(f"[variants] {name}: start {time.strftime('%F %T')}", flush=True)
            t0 = time.time()
            proc = subprocess.run(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            record = {"name": name, "variant": variant, "extra_args": extra, "wrapper_prefix": prefix,
                      "exit_code": proc.returncode,
                      "seconds": round(time.time() - t0, 1), "log_tail": proc.stdout[-3000:]}
            if scores.exists():
                record["scores"] = json.loads(scores.read_text())
            killed = proc.returncode == 137 or " Killed " in proc.stdout
            if killed and name != "kill_evaluator":
                # The evaluator was killed from outside (node failure, out of memory): not a result. Rerun later.
                print(f"[variants] {name}: evaluator killed externally, not recorded", flush=True)
                continue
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
