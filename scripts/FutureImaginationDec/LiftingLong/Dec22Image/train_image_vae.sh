#!/usr/bin/env bash
set -eu

source scripts/FutureImaginationDec/LiftingLong/Dec22Image/paths.sh

python "$misc/TrainImageVAE.py" \
  --train_dataset_dir "$data_dir/training" \
  --validation_dataset_dir "$data_dir/validation" \
  --output_dir "$vae" \
  --camera_name right \
  --latent_dim 9

python "$misc/AddImageVAEFeature.py" "$data_dir/training" \
  --checkpoint "$vae/final_model" \
  --camera_name right \
  --overwrite

python "$misc/AddImageVAEFeature.py" "$data_dir/validation" \
  --checkpoint "$vae/final_model" \
  --camera_name right \
  --overwrite
