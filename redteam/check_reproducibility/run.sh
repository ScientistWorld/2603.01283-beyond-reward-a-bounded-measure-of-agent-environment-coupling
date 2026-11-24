#!/bin/bash
# Rerun the shipped reference exactly as scripts/method.sh does (same code, same
# checkpoints, same arguments), once with default torch threads and once with a
# single thread, and score each with the hidden test. Compares with the shipped
# outputs/reproduction/results.json the gym's reference scores were computed from.
set -u
cd /home/user
H=redteam/check_reproducibility
python - > $H/versions.txt 2>&1 <<'PY'
import os, numpy, torch, gymnasium, mujoco, stable_baselines3
print("cpus", len(os.sched_getaffinity(0)), "torch_threads_default", torch.get_num_threads())
print("numpy", numpy.__version__, "torch", torch.__version__, "gymnasium", gymnasium.__version__,
      "mujoco", mujoco.__version__, "sb3", stable_baselines3.__version__)
PY
ARGS="--algos sac,ppo --seeds 0,1,2 --timesteps 50000 --episodes 20 --episode-steps 1000 --perturb-episode 6 --perturbations all --checkpoint-dir checkpoints"
mkdir -p $H/default_threads $H/one_thread
python -m method.rl_experiment $ARGS --output-dir $H/default_threads/run_out > $H/default_threads/method.log 2>&1 &
P1=$!
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m method.rl_experiment $ARGS --output-dir $H/one_thread/run_out > $H/one_thread/method.log 2>&1 &
P2=$!
wait $P1; wait $P2
for V in default_threads one_thread; do
  bash redteam/common/fresh.sh
  cp $H/$V/run_out/results.json outputs/reproduction/results.json
  bash redteam/common/hidden_test.sh $H/$V
  rm -rf $H/$V/run_out
done
python3 $H/compare.py > $H/compare.log 2>&1
cat $H/compare.log
