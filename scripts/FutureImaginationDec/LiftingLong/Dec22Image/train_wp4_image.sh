#!/usr/bin/env bash
set -eu

source scripts/FutureImaginationDec/LiftingLong/Dec22Image/paths.sh

python robo_manip_baselines/bin/Train.py WrenchPredictor4 \
  --dataset_dir "$data_dir/training" \
  --val_dataset_dir "$data_dir/validation" \
  --checkpoint_dir "$image_wp4" \
  --camera_names \
  --state_keys measured_joint_pos \
  --action_keys command_joint_pos \
  --image_feature_key image_vae_right_9 \
  --wrench_source_key measured_eef_wrench \
  --pb_dim 1 \
  --wrench_loss_weight 0.0 \
  --num_epochs 500

python "$wp4/EvalWrenchPredictor4ImageFeatureSweepDir.py" \
  "$image_wp4/policy_best.ckpt" "$data_dir/validation" \
  --material_object_ids 0 1 2 3 4
