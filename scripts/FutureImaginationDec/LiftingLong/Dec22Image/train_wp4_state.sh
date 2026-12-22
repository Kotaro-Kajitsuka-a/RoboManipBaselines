#!/usr/bin/env bash
set -eu

source scripts/FutureImaginationDec/LiftingLong/Dec22Image/paths.sh

# Only state WP4 uses the simulator's object pose.
python robo_manip_baselines/bin/Train.py WrenchPredictor4 \
  --dataset_dir "$data_dir/training" \
  --val_dataset_dir "$data_dir/validation" \
  --checkpoint_dir "$state_wp4" \
  --camera_names \
  --state_keys measured_eef_pose measured_gripper_joint_pos \
  --action_keys command_eef_pose command_gripper_joint_pos \
  --image_feature_key measured_tblock_pose \
  --wrench_source_key measured_eef_wrench \
  --pb_dim 1 \
  --wrench_loss_weight 0.0 \
  --num_epochs 500

python "$wp4/EvalWrenchPredictor4SweepDir.py" \
  "$state_wp4/policy_best.ckpt" "$data_dir/validation" \
  --material_object_ids 0 1 2 3 4
