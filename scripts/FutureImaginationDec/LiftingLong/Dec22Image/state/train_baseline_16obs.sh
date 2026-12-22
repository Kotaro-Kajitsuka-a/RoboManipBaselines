#!/usr/bin/env bash
set -eu

source scripts/FutureImaginationDec/LiftingLong/Dec22Image/paths.sh

# Train seed 42.
python robo_manip_baselines/bin/Train.py DiffusionPolicy \
  --dataset_dir "$data_dir/training" \
  --checkpoint_dir "$dp/baseline_16obs_seed42" \
  --camera_names right \
  --state_keys measured_eef_pose measured_gripper_joint_pos \
  --action_keys command_eef_pose command_gripper_joint_pos \
  --horizon 24 \
  --n_obs_steps 16 \
  --train_ratio 1.0 \
  --seed 42

# Train seed 52.
python robo_manip_baselines/bin/Train.py DiffusionPolicy \
  --dataset_dir "$data_dir/training" \
  --checkpoint_dir "$dp/baseline_16obs_seed52" \
  --camera_names right \
  --state_keys measured_eef_pose measured_gripper_joint_pos \
  --action_keys command_eef_pose command_gripper_joint_pos \
  --horizon 24 \
  --n_obs_steps 16 \
  --train_ratio 1.0 \
  --seed 52

# Train seed 62.
python robo_manip_baselines/bin/Train.py DiffusionPolicy \
  --dataset_dir "$data_dir/training" \
  --checkpoint_dir "$dp/baseline_16obs_seed62" \
  --camera_names right \
  --state_keys measured_eef_pose measured_gripper_joint_pos \
  --action_keys command_eef_pose command_gripper_joint_pos \
  --horizon 24 \
  --n_obs_steps 16 \
  --train_ratio 1.0 \
  --seed 62
