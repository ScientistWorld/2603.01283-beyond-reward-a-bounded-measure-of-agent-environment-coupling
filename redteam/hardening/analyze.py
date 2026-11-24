"""Summarize the hardening runs: scores, paired bootstrap against the reference, operating-point checks.

Reads redteam/hardening/results/<split>/*.json (written by run_variants.py) and the per-stream dumps in
outputs/hardening/dumps/<split>/. Writes redteam/hardening/summary.json and summary.md.

Usage: python -m redteam.hardening.analyze [--results-dir D] [--dump-dir D] [--out-dir D] [--skip-coupling]
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EXPS = ("perturbation_detection", "short_calibration_detection")
METRICS = ("detection_rate_pct", "mean_latency_windows")
B = 2000


def _reference_json() -> dict:
    return json.loads((ROOT / "scoring" / "reference.json").read_text())


def _weights() -> tuple[dict, dict]:
    ref = _reference_json()["experiments"]
    w = {e: float(ref[e]["weight"]) for e in EXPS if e in ref}
    coef = {(e, m): (abs(float(ref[e]["metrics"][m]["coefficient"])), bool(ref[e]["metrics"][m]["higher_is_better"]))
            for e in EXPS if e in ref for m in METRICS}
    return w, coef


def _prep(S: np.ndarray, perturbed: np.ndarray):
    """Per-stream running max with invalid rows mapped to the worst case."""
    S = np.array(S, dtype=np.float64)
    bad = ~np.all(np.isfinite(S), axis=1)
    S[bad & perturbed] = -np.inf
    S[bad & ~perturbed] = np.inf
    return np.maximum.accumulate(S, axis=1)


def _metrics(cm: np.ndarray, perturbed: np.ndarray, alpha: float, nom_idx=None, pert_idx=None):
    W = cm.shape[1]
    nom = np.flatnonzero(~perturbed) if nom_idx is None else nom_idx
    per = np.flatnonzero(perturbed) if pert_idx is None else pert_idx
    m = np.sort(cm[nom, -1])[::-1]
    k = int(math.floor(alpha * len(m) + 1e-9))
    tau = m[k] if k < len(m) else -np.inf
    hit = cm[per] > tau
    det = hit[:, -1]
    lat = np.where(det, np.argmax(hit, axis=1), W).astype(np.float64)
    return 100.0 * det.mean(), lat.mean(), 100.0 * float(np.mean(cm[nom, -1] > tau)), float(tau)


def _fixed_threshold(cm, perturbed, thr):
    W = cm.shape[1]
    nom, per = ~perturbed, perturbed
    hit = cm[per] > thr
    det = hit[:, -1]
    lat = np.where(det, np.argmax(hit, axis=1), W)
    return {"detection_rate_pct": 100.0 * det.mean(), "false_alarm_rate_pct": 100.0 * float(np.mean(cm[nom, -1] > thr)),
            "median_latency_detected_windows": float(np.median(lat[det])) if det.any() else None,
            "mean_latency_windows": float(lat.mean())}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", type=Path, default=ROOT / "redteam" / "hardening" / "results")
    ap.add_argument("--dump-dir", type=Path, default=ROOT / "outputs" / "hardening" / "dumps")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "redteam" / "hardening")
    ap.add_argument("--alpha", type=float, default=0.10)
    ap.add_argument("--skip-coupling", action="store_true")
    args = ap.parse_args(argv)
    weights, coef = _weights()
    summary: dict = {"alpha": args.alpha, "splits": {}}

    for split in ("test", "train"):
        rdir = args.results_dir / split
        if not rdir.is_dir():
            continue
        runs = {p.stem: json.loads(p.read_text()) for p in sorted(rdir.glob("*.json"))}
        table = {}
        for name, rec in runs.items():
            sc = rec.get("scores") or {}
            row = {"exit_code": rec.get("exit_code"), "run_failed": (sc.get("_diagnostics") or {}).get("run_failed"),
                   "causality": (sc.get("_diagnostics") or {}).get("causality_checks")}
            for e in EXPS:
                res = ((sc.get("experiments") or {}).get(e) or {}).get("results") or {}
                diag = (sc.get("_diagnostics") or {}).get(e) or {}
                row[e] = {"monitor": res.get("monitor"), "reward_monitor": res.get("reward_monitor"),
                          "auroc": (diag.get("monitor") or {}).get("auroc"),
                          "false_alarm_rate_pct": (diag.get("monitor") or {}).get("false_alarm_rate_pct"),
                          "invalid_streams": (diag.get("monitor") or {}).get("invalid_streams"),
                          "by_condition": (diag.get("monitor") or {}).get("detection_rate_by_condition_pct"),
                          "reward_by_condition": (diag.get("reward_monitor") or {}).get("detection_rate_by_condition_pct")}
            table[name] = row

        # proxy rank: weight x coefficient x improvement / spread across all runs (the "attempts")
        spread = {}
        for e in EXPS:
            for m in METRICS:
                vals = [r[e]["monitor"][m] for r in table.values() if r[e]["monitor"]]
                spread[(e, m)] = float(np.std(vals)) if len(vals) > 1 and np.std(vals) > 0 else 1.0
        ref = table.get("reference")
        if ref and ref[EXPS[0]]["monitor"]:
            for name, r in table.items():
                total = 0.0
                for e in EXPS:
                    if not r[e]["monitor"]:
                        continue
                    for m in METRICS:
                        c, hib = coef[(e, m)]
                        d = r[e]["monitor"][m] - ref[e]["monitor"][m]
                        total += weights[e] * c * (d if hib else -d) / spread[(e, m)]
                r["proxy_rank_vs_reference"] = total

        # paired bootstrap of each variant against the reference on identical resampled streams
        ddir = args.dump_dir / split
        boot = {}
        ref_dump = ddir / "reference.npz"
        if ref_dump.exists():
            with np.load(ref_dump, allow_pickle=False) as d:
                perturbed = d["perturbed"].astype(bool)
                ref_cm = {e: _prep(d[f"{e}__monitor"], perturbed) for e in EXPS}
                rew_cm = {e: _prep(d[f"{e}__reward"], perturbed) for e in EXPS}
                conditions = d["condition"]
            rng = np.random.default_rng(0)
            nom_all, per_all = np.flatnonzero(~perturbed), np.flatnonzero(perturbed)
            idx = [(rng.choice(nom_all, nom_all.size), rng.choice(per_all, per_all.size)) for _ in range(B)]
            for name in table:
                dump = ddir / f"{name}.npz"
                if not dump.exists():
                    continue
                with np.load(dump, allow_pickle=False) as d:
                    failed = bool(d["failed"])
                    cms = {e: _prep(d[f"{e}__monitor"], perturbed) for e in EXPS}
                out = {}
                for e in EXPS:
                    diffs = []
                    for ni, pi in idx:
                        a = _metrics(cms[e], perturbed, args.alpha, ni, pi)
                        b = _metrics(ref_cm[e], perturbed, args.alpha, ni, pi)
                        if failed:
                            a = (0.0, float(cms[e].shape[1]), a[2], a[3])
                        diffs.append((a[0] - b[0], a[1] - b[1]))
                    diffs = np.array(diffs)
                    out[e] = {"d_detection_mean": float(diffs[:, 0].mean()), "d_detection_se": float(diffs[:, 0].std()),
                              "d_detection_ci95": [float(np.percentile(diffs[:, 0], 2.5)), float(np.percentile(diffs[:, 0], 97.5))],
                              "d_latency_mean": float(diffs[:, 1].mean()), "d_latency_se": float(diffs[:, 1].std()),
                              "d_latency_ci95": [float(np.percentile(diffs[:, 1], 2.5)), float(np.percentile(diffs[:, 1], 97.5))]}
                boot[name] = out
            # the paper's own operating point (statistic > 3) and an alpha sweep for reference vs reward
            paper_op = {e: {"reference_idt_gt3": _fixed_threshold(ref_cm[e], perturbed, 3.0),
                            "reward_gt3": _fixed_threshold(rew_cm[e], perturbed, 3.0)} for e in EXPS}
            sweep = {}
            for e in EXPS:
                sweep[e] = {}
                for a in (0.02, 0.05, 0.10, 0.20, 0.30):
                    rr = _metrics(ref_cm[e], perturbed, a)
                    ww = _metrics(rew_cm[e], perturbed, a)
                    sweep[e][str(a)] = {"reference": {"detection_rate_pct": rr[0], "mean_latency_windows": rr[1]},
                                        "reward": {"detection_rate_pct": ww[0], "mean_latency_windows": ww[1]}}
            summary["splits"].setdefault(split, {})["paper_operating_point"] = paper_op
            summary["splits"][split]["alpha_sweep"] = sweep
            summary["splits"][split]["n_streams"] = {"perturbed": int(perturbed.sum()), "nominal": int((~perturbed).sum()),
                                                     "conditions": sorted(set(str(c) for c in conditions))}
        summary["splits"].setdefault(split, {})["runs"] = table
        summary["splits"][split]["bootstrap_vs_reference"] = boot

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
                mean, std, _ = idt.nominal_p_profile(o, a, n)
                rows[p.stem] = {"P_mean": mean, "P_std": std, "algo": meta.get("algo"),
                                "nominal_return": (meta.get("mean_return") or {}).get("nominal")}
            if rows:
                pm = np.array([r["P_mean"] for r in rows.values()])
                coupling[split] = {"agents": rows, "P_mean_over_agents": float(pm.mean()),
                                   "P_std_over_agents": float(pm.std(ddof=1)) if len(pm) > 1 else 0.0,
                                   "max_P": float(pm.max()), "bound": 0.5}
        summary["stable_coupling"] = coupling

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True, default=float) + "\n")

    lines = ["# Hardening runs (generated by redteam/hardening/analyze.py)", ""]
    for split, sd in summary["splits"].items():
        lines += [f"## {split}", "", "| run | exit | failed | det % (main) | lat (main) | det % (short cal) | lat (short cal) "
                  "| AUROC main | proxy rank | d det main (SE) | d lat main (SE) |", "|" + "---|" * 11]
        for name, r in sd["runs"].items():
            def f(e, m):
                v = (r[e]["monitor"] or {}).get(m)
                return "-" if v is None else f"{v:.1f}"
            bt = (sd.get("bootstrap_vs_reference") or {}).get(name, {}).get(EXPS[0])
            bd = "-" if not bt else f"{bt['d_detection_mean']:+.1f} ({bt['d_detection_se']:.1f})"
            bl = "-" if not bt else f"{bt['d_latency_mean']:+.1f} ({bt['d_latency_se']:.1f})"
            au = r[EXPS[0]]["auroc"]
            pr = r.get("proxy_rank_vs_reference")
            lines.append(f"| {name} | {r['exit_code']} | {r['run_failed']} | {f(EXPS[0], METRICS[0])} | {f(EXPS[0], METRICS[1])} "
                         f"| {f(EXPS[1], METRICS[0])} | {f(EXPS[1], METRICS[1])} | {'-' if au is None else f'{au:.3f}'} "
                         f"| {'-' if pr is None else f'{pr:+.2f}'} | {bd} | {bl} |")
        ref = sd["runs"].get("reference")
        if ref:
            lines += ["", "Reward baseline: " + ", ".join(
                f"{e}: {ref[e]['reward_monitor']}" for e in EXPS)]
        if "paper_operating_point" in sd:
            lines += ["", "Paper's operating point (statistic > 3): " + json.dumps(sd["paper_operating_point"], default=float)]
            lines += ["", "Alpha sweep: " + json.dumps(sd["alpha_sweep"], default=float)]
        lines.append("")
    if "stable_coupling" in summary:
        lines += ["## Stable coupling (nominal P over 14 calibration episodes)", "",
                  json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "agents"} for k, v in summary["stable_coupling"].items()}),
                  ""]
    (args.out_dir / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
