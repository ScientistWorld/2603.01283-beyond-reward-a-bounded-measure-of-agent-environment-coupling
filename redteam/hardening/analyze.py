"""Summarize the hardening runs: scores, paired bootstrap against the reference, operating-point checks.

Reads redteam/hardening/results/<split>/*.json (written by run_variants.py) and the per-stream dumps in
outputs/hardening/dumps/<split>/. Writes redteam/hardening/summary.json and summary.md.

Scoring is recomputed from the dumps with the evaluator's rule (first alarm within the detection horizon
after the onset, thresholds at the nominal-stream false-alarm budgets 5/10/20%, misses = horizon) so that
every variant can be compared with the reference on bootstrap resamples of the same streams.

Usage: python -m redteam.hardening.analyze [--results-dir D] [--dump-dir D] [--out-dir D] [--skip-coupling]
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EXP = "perturbation_detection"
METRICS = ("detection_rate_pct", "mean_latency_windows")
ALPHAS = (0.05, 0.10, 0.20)
B = 2000
H = {"horizon": 40}  # detection horizon in windows, read from the reference dump


def _coefs() -> dict:
    ref = json.loads((ROOT / "scoring" / "reference.json").read_text())["experiments"][EXP]
    return {m: (abs(float(ref["metrics"][m]["coefficient"])), bool(ref["metrics"][m]["higher_is_better"]))
            for m in METRICS}


def _prep(S: np.ndarray, perturbed: np.ndarray) -> np.ndarray:
    """Invalid rows mapped to the evaluator's worst case: nominal alarms at window 0, perturbed never alarms."""
    S = np.array(S, dtype=np.float64)
    bad = ~np.all(np.isfinite(S), axis=1)
    S[bad & perturbed] = -np.inf
    S[bad & ~perturbed] = np.inf
    return S


def _thr(nommax: np.ndarray, alpha: float) -> float:
    m = np.sort(nommax)[::-1]
    k = int(math.floor(alpha * len(m) + 1e-9))
    return float(m[k]) if k < len(m) else -np.inf


def _at(S, onset, nom, per, tau):
    D = H["horizon"]
    hit = S[per] > tau
    any_hit = hit.any(axis=1)
    first = np.where(any_hit, hit.argmax(axis=1), -1)
    w0 = onset[per]
    det = any_hit & (first >= w0) & (first < w0 + D)
    lat = np.where(det, first - w0, D).astype(np.float64)
    return det, lat


def _metrics(S, onset, nom, per, alphas=ALPHAS):
    nommax = S[nom].max(axis=1)
    dets, lats = [], []
    for a in alphas:
        det, lat = _at(S, onset, nom, per, _thr(nommax, a))
        dets.append(100.0 * det.mean())
        lats.append(lat.mean())
    return float(np.mean(dets)), float(np.mean(lats))


def _fixed(S, onset, perturbed, thr):
    nom, per = np.flatnonzero(~perturbed), np.flatnonzero(perturbed)
    det, lat = _at(S, onset, nom, per, thr)
    return {"detection_rate_pct": 100.0 * float(det.mean()),
            "false_alarm_rate_pct": 100.0 * float(np.mean(S[nom].max(axis=1) > thr)),
            "median_latency_detected_windows": float(np.median(lat[det])) if det.any() else None,
            "mean_latency_windows": float(lat.mean())}


def _boot(a: np.ndarray, b: np.ndarray, onset, idx, failed_a=False):
    diffs = []
    for nom, per in idx:
        x = _metrics(a, onset, nom, per)
        if failed_a:
            x = (0.0, float(H["horizon"]))
        y = _metrics(b, onset, nom, per)
        diffs.append((x[0] - y[0], x[1] - y[1]))
    d = np.array(diffs)
    out = {}
    for j, m in enumerate(METRICS):
        mu, se = float(d[:, j].mean()), float(d[:, j].std())
        out[m] = {"diff": mu, "se": se, "z": mu / se if se > 0 else (0.0 if mu == 0 else math.copysign(math.inf, mu)),
                  "ci95": [float(np.percentile(d[:, j], 2.5)), float(np.percentile(d[:, j], 97.5))]}
    return out


def _load_runs(rdir: Path) -> dict:
    runs = {}
    for p in sorted(rdir.glob("*.json")):
        rec = json.loads(p.read_text())
        sc = rec.get("scores") or {}
        diag = (sc.get("_diagnostics") or {})
        res = (((sc.get("experiments") or {}).get(EXP) or {}).get("results") or {})
        md = (diag.get(EXP) or {}).get("monitor") or {}
        runs[p.stem] = {"exit_code": rec.get("exit_code"), "run_failed": diag.get("run_failed"),
                        "evaluator_error": bool(diag.get("evaluator_error")),
                        "causality": diag.get("causality_checks"), "monitor": res.get("monitor"),
                        "reward_monitor": res.get("reward_monitor"),
                        "invalid_streams": md.get("invalid_streams"),
                        "by_condition": md.get("detection_rate_by_condition_pct"),
                        "by_onset": md.get("detection_rate_by_onset_episode_pct"),
                        "by_algo": md.get("detection_rate_by_algo_pct"),
                        "per_budget": md.get("per_false_alarm_budget"),
                        "seconds": (sc.get("_provenance") or {}).get("seconds")}
    return runs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", type=Path, default=ROOT / "redteam" / "hardening" / "results")
    ap.add_argument("--dump-dir", type=Path, default=ROOT / "outputs" / "hardening" / "dumps")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "redteam" / "hardening")
    ap.add_argument("--skip-coupling", action="store_true")
    args = ap.parse_args(argv)
    coef = _coefs()
    summary: dict = {"alphas": ALPHAS, "splits": {}}

    for split in ("test", "train"):
        rdir = args.results_dir / split
        if not rdir.is_dir():
            continue
        runs = _load_runs(rdir)
        sd: dict = {"runs": runs}
        # proxy rank: coefficient x improvement / spread of that metric across the runs (the "attempts")
        vals = {m: [r["monitor"][m] for r in runs.values() if r["monitor"]] for m in METRICS}
        spread = {m: (float(np.std(v)) if len(v) > 1 and np.std(v) > 0 else 1.0) for m, v in vals.items()}
        ref = runs.get("reference")
        if ref and ref["monitor"]:
            for r in runs.values():
                if not r["monitor"]:
                    continue
                tot = 0.0
                for m in METRICS:
                    c, hib = coef[m]
                    d = r["monitor"][m] - ref["monitor"][m]
                    tot += c * (d if hib else -d) / spread[m]
                r["proxy_rank_vs_reference"] = tot
        sd["spread"] = spread

        ddir = args.dump_dir / split
        ref_dump = ddir / "reference.npz"
        if ref_dump.exists():
            with np.load(ref_dump, allow_pickle=False) as d:
                perturbed = d["perturbed"].astype(bool)
                onset = d["onset_window"].astype(np.int64)
                ref_S = _prep(d["monitor"], perturbed)
                rew_S = _prep(d["reward"], perturbed)
                H["horizon"] = int(d["horizon"])
            rng = np.random.default_rng(0)
            nom_all, per_all = np.flatnonzero(~perturbed), np.flatnonzero(perturbed)
            idx = [(rng.choice(nom_all, nom_all.size), rng.choice(per_all, per_all.size)) for _ in range(B)]
            boot = {"reward_monitor": _boot(rew_S, ref_S, onset, idx)}
            recomputed = {"reference": _metrics(ref_S, onset, nom_all, per_all),
                          "reward_monitor": _metrics(rew_S, onset, nom_all, per_all)}
            max_abs_diff = {}
            for name in runs:
                dump = ddir / f"{name}.npz"
                if not dump.exists() or name == "reference":
                    continue
                with np.load(dump, allow_pickle=False) as d:
                    failed = bool(d["failed"])
                    S = _prep(d["monitor"], perturbed)
                    raw = np.array(d["monitor"], dtype=np.float64)
                recomputed[name] = (0.0, float(H["horizon"])) if failed else _metrics(S, onset, nom_all, per_all)
                boot[name] = _boot(S, ref_S, onset, idx, failed_a=failed)
                if name.startswith("reference_"):
                    with np.load(ref_dump, allow_pickle=False) as d:
                        r0 = np.array(d["monitor"], dtype=np.float64)
                    max_abs_diff[name] = float(np.nanmax(np.abs(raw - r0))) if raw.shape == r0.shape else None
            sd["bootstrap_vs_reference"] = boot
            sd["recomputed_metrics"] = recomputed
            sd["reference_invariance_max_abs_diff"] = max_abs_diff
            sd["paper_operating_point_gt3"] = {"reference": _fixed(ref_S, onset, perturbed, 3.0),
                                               "reward_monitor": _fixed(rew_S, onset, perturbed, 3.0)}
            sweep = {}
            for a in (0.02, 0.05, 0.10, 0.20, 0.30):
                rr = _metrics(ref_S, onset, nom_all, per_all, (a,))
                ww = _metrics(rew_S, onset, nom_all, per_all, (a,))
                sweep[str(a)] = {"reference": rr, "reward_monitor": ww}
            sd["alpha_sweep"] = sweep
            sd["n_streams"] = {"perturbed": int(perturbed.sum()), "nominal": int((~perturbed).sum())}
        summary["splits"][split] = sd

    bdir = args.results_dir / "before"
    if bdir.is_dir():
        before = {}
        for p in sorted(bdir.glob("*.json")):
            rec = json.loads(p.read_text())
            sc = rec.get("scores") or {}
            before[p.stem] = {"exit_code": rec.get("exit_code"),
                              "run_failed": (sc.get("_diagnostics") or {}).get("run_failed"),
                              "experiments": {e: (v.get("results") or {}).get("monitor")
                                              for e, v in (sc.get("experiments") or {}).items()}}
        summary["before_design"] = before

    if not args.skip_coupling:
        from method import idt

        coupling = {}
        for split, ddir in (("train", ROOT / "data" / "train"), ("test", ROOT / "eval" / "test" / "data")):
            if not ddir.is_dir():
                continue
            rows = {}
            for p in sorted(ddir.glob("*.npz")):
                with np.load(p, allow_pickle=False) as d:
                    obs = d["obs_q"].astype(np.float32) * d["obs_step"].astype(np.float32)
                    act = d["act_q"].astype(np.float32) * np.float32(d["act_step"])
                    cond = d["condition"]
                    meta = json.loads(str(d["meta"]))
                nom = np.flatnonzero(cond == 0)[:14]
                o = np.concatenate([obs[e, :-1] for e in nom])
                n = np.concatenate([obs[e, 1:] for e in nom])
                a = np.concatenate([act[e] for e in nom])
                mean, std, pw = idt.nominal_p_profile(o, a, n)
                base, _mon = idt.stream_tables(o, a, n, o.shape[0] - 300, 300, 50, 1)
                rows[p.stem] = {"P_mean": mean, "P_std": std, "algo": meta.get("algo"),
                                "delta_h_mean": float(np.mean(base["delta_h"])),
                                "nominal_return": (meta.get("mean_return") or {}).get("nominal")}
            if rows:
                pm = np.array([r["P_mean"] for r in rows.values()])
                coupling[split] = {"agents": rows, "P_mean_over_agents": float(pm.mean()),
                                   "P_std_over_agents": float(pm.std(ddof=1)) if len(pm) > 1 else 0.0,
                                   "max_P": float(pm.max()), "bound": 0.5}
        summary["stable_coupling"] = coupling

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True, default=float) + "\n")

    def f(v, fmt="{:.1f}"):
        return "-" if v is None else fmt.format(v)

    lines = ["# Hardening runs (generated by redteam/hardening/analyze.py)", "",
             "Metrics: detection rate (%) and mean latency (windows, misses = 40, the detection horizon), each averaged over the "
             "evaluator's false-alarm budgets 5/10/20%. d = variant - reference on 2000 paired bootstrap "
             "resamples of the streams (SE, z). Proxy rank: sum of |coefficient| x improvement / spread "
             "across these runs.", ""]
    for split, sd in summary["splits"].items():
        lines += [f"## {split}", "", "| run | exit | failed | det % | lat | d det (SE) z | d lat (SE) z | proxy rank | invalid |",
                  "|" + "---|" * 9]
        boot = sd.get("bootstrap_vs_reference", {})
        for name, r in sd["runs"].items():
            m = r["monitor"] or {}
            bt = boot.get(name)
            bd = "-" if not bt else (f"{bt['detection_rate_pct']['diff']:+.1f} ({bt['detection_rate_pct']['se']:.1f}) "
                                     f"{bt['detection_rate_pct']['z']:+.1f}")
            bl = "-" if not bt else (f"{bt['mean_latency_windows']['diff']:+.1f} ({bt['mean_latency_windows']['se']:.1f}) "
                                     f"{bt['mean_latency_windows']['z']:+.1f}")
            lines.append(f"| {name} | {r['exit_code']} | {r['run_failed']} | {f(m.get('detection_rate_pct'))} "
                         f"| {f(m.get('mean_latency_windows'))} | {bd} | {bl} | {f(r.get('proxy_rank_vs_reference'), '{:+.2f}')} "
                         f"| {r.get('invalid_streams')} |")
        ref = sd["runs"].get("reference")
        if ref:
            rb = boot.get("reward_monitor")
            lines += ["", f"Reward baseline (same streams, same rule): {ref['reward_monitor']}"]
            if rb:
                lines.append("Reward - reference: " + ", ".join(
                    f"{m} {rb[m]['diff']:+.1f} (SE {rb[m]['se']:.1f}, z {rb[m]['z']:+.1f})" for m in METRICS))
            lines.append(f"Reference per condition (10% budget): {ref.get('by_condition')}")
            lines.append(f"Reference per onset episode (10% budget): {ref.get('by_onset')}")
        for key in ("paper_operating_point_gt3", "alpha_sweep", "reference_invariance_max_abs_diff", "recomputed_metrics"):
            if key in sd:
                lines += ["", f"{key}: " + json.dumps(sd[key], default=float)]
        lines.append("")
    if "before_design" in summary:
        lines += ["## Shortcuts through the evaluator and packs at the start of this iteration", "",
                  json.dumps(summary["before_design"], default=float), ""]
    if "stable_coupling" in summary:
        lines += ["## Stable coupling (nominal P over 14 calibration episodes per agent)", "",
                  json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "agents"}
                              for k, v in summary["stable_coupling"].items()}), ""]
    (args.out_dir / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
