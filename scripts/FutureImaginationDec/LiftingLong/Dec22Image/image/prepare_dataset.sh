#!/usr/bin/env bash
set -eu

source scripts/FutureImaginationDec/LiftingLong/Dec22Image/paths.sh

mkdir -p "$data_dir/image_constant"
cp -aL --reflink=auto "$data_dir/training/." "$data_dir/image_constant"
python robo_manip_baselines/policy/wrench_predictor4_online/AddConstantPbToDataset.py \
  "$data_dir/image_constant" \
  --checkpoint "$image_wp4/policy_best.ckpt" \
  --overwrite
