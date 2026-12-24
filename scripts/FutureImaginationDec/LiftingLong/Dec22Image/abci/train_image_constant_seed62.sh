#!/bin/bash
#PBS -q rt_HG
#PBS -l select=1
#PBS -l walltime=30:00:00
#PBS -P gag51454

set -e

source ~/miniconda3/bin/activate
conda activate robo_diff_FI

cd ~/projects/ForceImagination/RoboManipBaselines/

source scripts/FutureImaginationDec/LiftingLong/Dec22Image/paths.sh

python robo_manip_baselines/bin/Train.py DiffusionPolicy \
  --dataset_dir "$data_dir/image_constant" \
  --checkpoint_dir "$dp/image_constant_seed62" \
  --camera_names right \
  --state_keys measured_eef_pose measured_gripper_joint_pos material_property \
  --action_keys command_eef_pose command_gripper_joint_pos \
  --train_ratio 1.0 \
  --seed 62
