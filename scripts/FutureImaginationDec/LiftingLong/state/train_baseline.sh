#!/usr/bin/env bash
set -eu

# Train seed 42.
python robo_manip_baselines/bin/Train.py DiffusionPolicy \
  --dataset_dir robo_manip_baselines/dataset/DatasetMujocoUR5eLiftingiLong/training \
  --checkpoint_dir "robo_manip_baselines/checkpoint/DiffusionPolicy/DatasetMujocoUR5eLiftingiLong_EefPose_state_baseline_seed42" \
  --camera_names \
  --state_keys measured_eef_pose measured_gripper_joint_pos measured_tblock_pose \
  --action_keys command_eef_pose command_gripper_joint_pos \
  --train_ratio 1.0 \
  --seed 42

# Train seed 52.
python robo_manip_baselines/bin/Train.py DiffusionPolicy \
  --dataset_dir robo_manip_baselines/dataset/DatasetMujocoUR5eLiftingiLong/training \
  --checkpoint_dir "robo_manip_baselines/checkpoint/DiffusionPolicy/DatasetMujocoUR5eLiftingiLong_EefPose_state_baseline_seed52" \
  --camera_names \
  --state_keys measured_eef_pose measured_gripper_joint_pos measured_tblock_pose \
  --action_keys command_eef_pose command_gripper_joint_pos \
  --train_ratio 1.0 \
  --seed 52

# Train seed 62.
python robo_manip_baselines/bin/Train.py DiffusionPolicy \
  --dataset_dir robo_manip_baselines/dataset/DatasetMujocoUR5eLiftingiLong/training \
  --checkpoint_dir "robo_manip_baselines/checkpoint/DiffusionPolicy/DatasetMujocoUR5eLiftingiLong_EefPose_state_baseline_seed62" \
  --camera_names \
  --state_keys measured_eef_pose measured_gripper_joint_pos measured_tblock_pose \
  --action_keys command_eef_pose command_gripper_joint_pos \
  --train_ratio 1.0 \
  --seed 62
