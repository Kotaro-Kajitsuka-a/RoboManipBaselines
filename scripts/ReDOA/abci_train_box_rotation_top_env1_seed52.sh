#!/bin/bash
#PBS -q rt_HG
#PBS -l select=1
#PBS -l walltime=30:00:00
#PBS -P gag51454

source ~/miniconda3/bin/activate
conda activate rmb

source ~/projects/HumanfreeIL/RoboManipBaselines/.venv/bin/activate

cd ~/projects/HumanfreeIL/RoboManipBaselines/

set -e

# Train Diffusion Policy on marker-removed front images and joint positions.
dataset_dir=robo_manip_baselines/dataset/BoxRotationTopEnv1_board_removed/
checkpoint_dir=robo_manip_baselines/checkpoint/DiffusionPolicy/BoxRotationTopEnv1_board_removed_front_joint_seed52/

python robo_manip_baselines/bin/Train.py DiffusionPolicy \
  --dataset_dir "$dataset_dir" \
  --checkpoint_dir "$checkpoint_dir" \
  --camera_names front \
  --scheduler ddim \
  --train_ratio 1.0 \
  --val_ratio 0.01 \
  --num_epochs 1000 \
  --seed 52
