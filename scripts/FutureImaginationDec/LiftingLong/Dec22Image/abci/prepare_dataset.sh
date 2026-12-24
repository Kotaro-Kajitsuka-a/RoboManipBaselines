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

bash "$scripts_dir/prepare_dataset.sh"
bash "$scripts_dir/train_image_vae.sh"
bash "$scripts_dir/train_wp4_state.sh"
bash "$scripts_dir/train_wp4_image.sh"

bash "$scripts_dir/state/prepare_dataset.sh"
bash "$scripts_dir/image/prepare_dataset.sh"
