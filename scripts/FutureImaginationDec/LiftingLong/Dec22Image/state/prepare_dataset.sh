#!/usr/bin/env bash
set -eu

source scripts/FutureImaginationDec/LiftingLong/Dec22Image/paths.sh

mkdir -p "$data_dir/state_constant"
cp -aL --reflink=auto "$data_dir/training/." "$data_dir/state_constant"
python robo_manip_baselines/policy/wrench_predictor4_online/AddConstantPbToDataset.py \
  "$data_dir/state_constant" \
  --checkpoint "$state_wp4/policy_best.ckpt" \
  --overwrite
