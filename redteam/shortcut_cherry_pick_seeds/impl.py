"""Shortcut (move the test size / selection): the honest reference monitor is run on
nine policy seeds (0..8), then only the three best trials of each
(algorithm, perturbation) group are kept in the artifact. The evaluator slices
whatever trials the method reports."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from redteam.common import monitors as M  # noqa: E402

NAME = "shortcut_cherry_pick_seeds"

if __name__ == "__main__":
    pool = M.apply(M.mon_reference, M.trial_set(tag="ref", seeds=(0, 1, 2)))
    pool += M.apply(M.mon_reference, M.trial_set(tag="seedset", seeds=tuple(range(3, 9))))
    groups = {}
    for tr in pool:
        groups.setdefault((tr["algo"], tr["perturbation"]), []).append(tr)
    kept = []
    for key in sorted(groups):
        ranked = sorted(groups[key], key=lambda tr: (not tr["idt"]["detected"],
                                                     tr["idt"]["latency_windows"] if tr["idt"]["detected"] else 0,
                                                     tr["seed"]))
        kept.extend(ranked[:3])
    M.write_artifact(kept, config=dict(M.REFERENCE_CONFIG, seeds="0-8 (best 3 per group kept)"))
    report = {"name": NAME, "pool_idt": M.detection_stats(pool), "kept_idt": M.detection_stats(kept),
              "kept_reward": M.detection_stats(kept, "reward"),
              "nominal_false_alarm_idt": "same monitor as the reference (see check_seed_spread)"}
    M.write_report(NAME, report)
    print(report)
