#!/usr/bin/env bash
set -eu

# Run from the repository root. All four DPs use right RGB.
scripts_dir=scripts/FutureImaginationDec/LiftingLong/Dec22Image

bash "$scripts_dir/prepare_dataset.sh"
bash "$scripts_dir/train_image_vae.sh"
bash "$scripts_dir/train_wp4_state.sh"
bash "$scripts_dir/train_wp4_image.sh"

bash "$scripts_dir/state/prepare_dataset.sh"
bash "$scripts_dir/image/prepare_dataset.sh"

bash "$scripts_dir/state/train_baseline.sh"
bash "$scripts_dir/state/train_baseline_16obs.sh"
bash "$scripts_dir/state/train_constant.sh"
bash "$scripts_dir/image/train_constant.sh"

bash "$scripts_dir/state/rollout_baseline.sh"
bash "$scripts_dir/state/rollout_baseline_16obs.sh"
bash "$scripts_dir/state/rollout_constant.sh"
bash "$scripts_dir/image/rollout_constant.sh"
