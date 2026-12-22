#!/usr/bin/env bash
set -eu

source scripts/FutureImaginationDec/LiftingLong/Dec22Image/paths.sh

echo "Run: $run_id"
echo "DP checkpoints: $dp"
echo "Rollouts: $results"
# Feature extraction and PB annotation modify RMB files in place.
mkdir -p "$data_dir"
cp -aL --reflink=auto "$source_dir/training" "$source_dir/validation" "$data_dir/"
