"""Paper protocol: the reference monitor and policies under the paper's own deployment length (50 episodes, perturbation at episode 15: 14 calibration episodes, 36 post-onset episodes) instead of the gym's 20 episodes with onset at episode 6."""
import sys
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from redteam.common import monitors as M  # noqa: E402
from redteam.common import streams as st  # noqa: E402

NAME = "check_paper_protocol"

if __name__ == "__main__":
    M.run_monitor_method(NAME, M.mon_reference,
                         M.trial_set(episodes=st.PAPER_EPISODES, pep=st.PAPER_PERTURB_EPISODE),
                         M.nominal_set(js=range(1), episodes=st.PAPER_EPISODES, pep=st.PAPER_PERTURB_EPISODE),
                         config=dict(M.REFERENCE_CONFIG, episodes=50, perturb_episode=15),
                         notes="reference monitor, 50 episodes, onset at episode 15")
