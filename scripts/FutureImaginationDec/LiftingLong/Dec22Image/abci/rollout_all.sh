#!/bin/bash
#PBS -q rt_HG
#PBS -l select=1
#PBS -l walltime=30:00:00
#PBS -P gag51454

set -e

source ~/miniconda3/bin/activate
conda activate robo_diff_FI

cd ~/projects/ForceImagination/RoboManipBaselines/

scripts_dir=scripts/FutureImaginationDec/LiftingLong/Dec22Image
source "$scripts_dir/paths.sh"

# Headless MuJoCo rendering and four policies sharing one GPU.
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export MPLBACKEND=Agg
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export LIFTING_CAMERA_MODE=right_rgb

log_dir="$results/logs/$PBS_JOBID"
mkdir -p "$log_dir"
echo "Rollout logs: $log_dir"

# Each script evaluates seeds 42, 52 and 62 sequentially, then scores 165 trials.
bash "$scripts_dir/state/rollout_baseline.sh" > "$log_dir/baseline.log" 2>&1 &
baseline_pid=$!

bash "$scripts_dir/state/rollout_baseline_16obs.sh" > "$log_dir/baseline_16obs.log" 2>&1 &
baseline_16obs_pid=$!

bash "$scripts_dir/state/rollout_constant.sh" > "$log_dir/state_constant.log" 2>&1 &
state_pid=$!

bash "$scripts_dir/image/rollout_constant.sh" > "$log_dir/image_constant.log" 2>&1 &
image_pid=$!

# Wait for all four methods before comparing their results.
status=0
wait "$baseline_pid" || status=1
wait "$baseline_16obs_pid" || status=1
wait "$state_pid" || status=1
wait "$image_pid" || status=1

if [ "$status" -ne 0 ]; then
  echo "Rollout or evaluation failed. Check $log_dir" >&2
  exit 1
fi

python "$scripts_dir/abci/summarize_rollouts.py" "$results"
