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

# Train Diffusion Policy on front images from human demonstrations and joint positions.
# The appearance of the images is randomized online using box masks.
dataset_dir=robo_manip_baselines/dataset/HumanDemoBoxRotation_with_mask/HumanDemoBoxRotation/
checkpoint_dir=robo_manip_baselines/checkpoint/DiffusionPolicy/HumanDemoBoxRotation_front_joint_appearance_aug_seed62/

python robo_manip_baselines/bin/Train.py DiffusionPolicy \
  --dataset_dir "$dataset_dir" \
  --checkpoint_dir "$checkpoint_dir" \
  --camera_names front \
  --box_appearance_aug \
  --scheduler ddim \
  --train_ratio 1.0 \
  --val_ratio 0.01 \
  --num_epochs 1000 \
  --seed 62
