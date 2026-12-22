#!/usr/bin/env bash
set -eu

source_dir=robo_manip_baselines/dataset/DatasetMujocoUR5eLiftingiLong/training
constant_dir=robo_manip_baselines/dataset/DatasetMujocoUR5eLiftingiLong_EefPose_state_constant_pb/training
wp4_checkpoint=robo_manip_baselines/checkpoint/WrenchPredictor4/DatasetMujocoUR5eLiftingiLong_EefPose_no_wrench/policy_best.ckpt

mkdir -p "$constant_dir"
cp -aL --reflink=auto "$source_dir/." "$constant_dir/"

python robo_manip_baselines/policy/wrench_predictor4_online/AddConstantPbToDataset.py \
  "$constant_dir" --checkpoint "$wp4_checkpoint" --overwrite
