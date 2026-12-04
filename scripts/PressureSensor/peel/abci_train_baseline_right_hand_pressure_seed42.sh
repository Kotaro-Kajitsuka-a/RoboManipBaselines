#!/bin/bash
#PBS -q rt_HG
#PBS -l select=1
#PBS -l walltime=30:00:00
#PBS -P gag51454

source ~/miniconda3/bin/activate
conda activate Flex

cd ~/projects/FlexiblePressureSensor/RoboManipBaselines/

set -e

# Train right/hand-image Diffusion Policy with wrench and pressure using seed 42.
dataset_dir=robo_manip_baselines/dataset/Datasets/1125_peel/
checkpoint_dir=robo_manip_baselines/checkpoint/DiffusionPolicy/1125_peel_right_hand_pressure_seed42/

python robo_manip_baselines/bin/Train.py DiffusionPolicy \
  --dataset_dir "$dataset_dir" \
  --checkpoint_dir "$checkpoint_dir" \
  --camera_names right hand \
  --state_keys measured_eef_pose measured_gripper_joint_pos measured_eef_wrench main_pressure_sensor \
  --action_keys command_eef_pose command_gripper_joint_pos \
  --train_ratio 1.0 \
  --val_ratio 0.01
