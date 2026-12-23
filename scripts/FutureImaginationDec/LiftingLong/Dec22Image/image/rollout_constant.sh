#!/usr/bin/env bash
set -eu

# Set LIFTING_CAMERA_MODE=all to render and save every RGB and depth view.
camera_mode=${LIFTING_CAMERA_MODE:-right_rgb}

source scripts/FutureImaginationDec/LiftingLong/Dec22Image/paths.sh

eval_dir="$results/image_constant"
mkdir -p "$eval_dir"

# Evaluate one seed at a time.
rollout_dirs=()
for seed in 42 52 62; do
  checkpoint_path="$dp/image_constant_seed$seed/policy_last.ckpt"

  python robo_manip_baselines/bin/Rollout.py \
    DiffusionPolicyOnlinePb MujocoUR5eLiftingi_I0_long \
    --camera_mode "$camera_mode" \
    --demo_name "MujocoUR5eLiftingi_I0_long_${run_id}_image_constant_trainseed${seed}" \
    --checkpoint "$checkpoint_path" \
    --wp4_checkpoint "$image_wp4/policy_best.ckpt" \
    --image_vae_checkpoint "$vae/final_model" \
    --image_vae_camera_name right \
    --initial_object_id 2 \
    --online_pb_lr 8e-3 \
    --seed 42 \
    --world_idx_list {70..74} \
    --auto_exit \
    --max_duration 30 \
    --save_rollout \
    --result_filename "$eval_dir/trainseed${seed}_I0.yaml" \
    --no_plot \
    --no_render

  python robo_manip_baselines/bin/Rollout.py \
    DiffusionPolicyOnlinePb MujocoUR5eLiftingi_I1_long \
    --camera_mode "$camera_mode" \
    --demo_name "MujocoUR5eLiftingi_I1_long_${run_id}_image_constant_trainseed${seed}" \
    --checkpoint "$checkpoint_path" \
    --wp4_checkpoint "$image_wp4/policy_best.ckpt" \
    --image_vae_checkpoint "$vae/final_model" \
    --image_vae_camera_name right \
    --initial_object_id 2 \
    --online_pb_lr 8e-3 \
    --seed 42 \
    --world_idx_list {170..174} \
    --auto_exit \
    --max_duration 30 \
    --save_rollout \
    --result_filename "$eval_dir/trainseed${seed}_I1.yaml" \
    --no_plot \
    --no_render

  python robo_manip_baselines/bin/Rollout.py \
    DiffusionPolicyOnlinePb MujocoUR5eLiftingi_I2_long \
    --camera_mode "$camera_mode" \
    --demo_name "MujocoUR5eLiftingi_I2_long_${run_id}_image_constant_trainseed${seed}" \
    --checkpoint "$checkpoint_path" \
    --wp4_checkpoint "$image_wp4/policy_best.ckpt" \
    --image_vae_checkpoint "$vae/final_model" \
    --image_vae_camera_name right \
    --initial_object_id 2 \
    --online_pb_lr 8e-3 \
    --seed 42 \
    --world_idx_list {270..274} \
    --auto_exit \
    --max_duration 30 \
    --save_rollout \
    --result_filename "$eval_dir/trainseed${seed}_I2.yaml" \
    --no_plot \
    --no_render

  python robo_manip_baselines/bin/Rollout.py \
    DiffusionPolicyOnlinePb MujocoUR5eLiftingi_I3_long \
    --camera_mode "$camera_mode" \
    --demo_name "MujocoUR5eLiftingi_I3_long_${run_id}_image_constant_trainseed${seed}" \
    --checkpoint "$checkpoint_path" \
    --wp4_checkpoint "$image_wp4/policy_best.ckpt" \
    --image_vae_checkpoint "$vae/final_model" \
    --image_vae_camera_name right \
    --initial_object_id 2 \
    --online_pb_lr 8e-3 \
    --seed 42 \
    --world_idx_list {370..374} \
    --auto_exit \
    --max_duration 30 \
    --save_rollout \
    --result_filename "$eval_dir/trainseed${seed}_I3.yaml" \
    --no_plot \
    --no_render

  python robo_manip_baselines/bin/Rollout.py \
    DiffusionPolicyOnlinePb MujocoUR5eLiftingi_I4_long \
    --camera_mode "$camera_mode" \
    --demo_name "MujocoUR5eLiftingi_I4_long_${run_id}_image_constant_trainseed${seed}" \
    --checkpoint "$checkpoint_path" \
    --wp4_checkpoint "$image_wp4/policy_best.ckpt" \
    --image_vae_checkpoint "$vae/final_model" \
    --image_vae_camera_name right \
    --initial_object_id 2 \
    --online_pb_lr 8e-3 \
    --seed 42 \
    --world_idx_list {470..474} \
    --auto_exit \
    --max_duration 30 \
    --save_rollout \
    --result_filename "$eval_dir/trainseed${seed}_I4.yaml" \
    --no_plot \
    --no_render

  python robo_manip_baselines/bin/Rollout.py \
    DiffusionPolicyOnlinePb MujocoUR5eLiftingi_I5_long \
    --camera_mode "$camera_mode" \
    --demo_name "MujocoUR5eLiftingi_I5_long_${run_id}_image_constant_trainseed${seed}" \
    --checkpoint "$checkpoint_path" \
    --wp4_checkpoint "$image_wp4/policy_best.ckpt" \
    --image_vae_checkpoint "$vae/final_model" \
    --image_vae_camera_name right \
    --initial_object_id 2 \
    --online_pb_lr 8e-3 \
    --seed 42 \
    --world_idx_list {570..574} \
    --auto_exit \
    --max_duration 30 \
    --save_rollout \
    --result_filename "$eval_dir/trainseed${seed}_I5.yaml" \
    --no_plot \
    --no_render

  python robo_manip_baselines/bin/Rollout.py \
    DiffusionPolicyOnlinePb MujocoUR5eLiftingi_I6_long \
    --camera_mode "$camera_mode" \
    --demo_name "MujocoUR5eLiftingi_I6_long_${run_id}_image_constant_trainseed${seed}" \
    --checkpoint "$checkpoint_path" \
    --wp4_checkpoint "$image_wp4/policy_best.ckpt" \
    --image_vae_checkpoint "$vae/final_model" \
    --image_vae_camera_name right \
    --initial_object_id 2 \
    --online_pb_lr 8e-3 \
    --seed 42 \
    --world_idx_list {670..674} \
    --auto_exit \
    --max_duration 30 \
    --save_rollout \
    --result_filename "$eval_dir/trainseed${seed}_I6.yaml" \
    --no_plot \
    --no_render

  python robo_manip_baselines/bin/Rollout.py \
    DiffusionPolicyOnlinePb MujocoUR5eLiftingi_I7_long \
    --camera_mode "$camera_mode" \
    --demo_name "MujocoUR5eLiftingi_I7_long_${run_id}_image_constant_trainseed${seed}" \
    --checkpoint "$checkpoint_path" \
    --wp4_checkpoint "$image_wp4/policy_best.ckpt" \
    --image_vae_checkpoint "$vae/final_model" \
    --image_vae_camera_name right \
    --initial_object_id 2 \
    --online_pb_lr 8e-3 \
    --seed 42 \
    --world_idx_list {770..774} \
    --auto_exit \
    --max_duration 30 \
    --save_rollout \
    --result_filename "$eval_dir/trainseed${seed}_I7.yaml" \
    --no_plot \
    --no_render

  python robo_manip_baselines/bin/Rollout.py \
    DiffusionPolicyOnlinePb MujocoUR5eLiftingi_I8_long \
    --camera_mode "$camera_mode" \
    --demo_name "MujocoUR5eLiftingi_I8_long_${run_id}_image_constant_trainseed${seed}" \
    --checkpoint "$checkpoint_path" \
    --wp4_checkpoint "$image_wp4/policy_best.ckpt" \
    --image_vae_checkpoint "$vae/final_model" \
    --image_vae_camera_name right \
    --initial_object_id 2 \
    --online_pb_lr 8e-3 \
    --seed 42 \
    --world_idx_list {870..874} \
    --auto_exit \
    --max_duration 30 \
    --save_rollout \
    --result_filename "$eval_dir/trainseed${seed}_I8.yaml" \
    --no_plot \
    --no_render

  python robo_manip_baselines/bin/Rollout.py \
    DiffusionPolicyOnlinePb MujocoUR5eLiftingi_I9_long \
    --camera_mode "$camera_mode" \
    --demo_name "MujocoUR5eLiftingi_I9_long_${run_id}_image_constant_trainseed${seed}" \
    --checkpoint "$checkpoint_path" \
    --wp4_checkpoint "$image_wp4/policy_best.ckpt" \
    --image_vae_checkpoint "$vae/final_model" \
    --image_vae_camera_name right \
    --initial_object_id 2 \
    --online_pb_lr 8e-3 \
    --seed 42 \
    --world_idx_list {970..974} \
    --auto_exit \
    --max_duration 30 \
    --save_rollout \
    --result_filename "$eval_dir/trainseed${seed}_I9.yaml" \
    --no_plot \
    --no_render

  python robo_manip_baselines/bin/Rollout.py \
    DiffusionPolicyOnlinePb MujocoUR5eLiftingi_I10_long \
    --camera_mode "$camera_mode" \
    --demo_name "MujocoUR5eLiftingi_I10_long_${run_id}_image_constant_trainseed${seed}" \
    --checkpoint "$checkpoint_path" \
    --wp4_checkpoint "$image_wp4/policy_best.ckpt" \
    --image_vae_checkpoint "$vae/final_model" \
    --image_vae_camera_name right \
    --initial_object_id 2 \
    --online_pb_lr 8e-3 \
    --seed 42 \
    --world_idx_list {1070..1074} \
    --auto_exit \
    --max_duration 30 \
    --save_rollout \
    --result_filename "$eval_dir/trainseed${seed}_I10.yaml" \
    --no_plot \
    --no_render

  # Keep prior results on disk, but score only this run.
  for object_id in {0..10}; do
    object_dir="$eval_dir/rmb/WrenchPredObject$object_id"
    mkdir -p "$object_dir"
    demo="MujocoUR5eLiftingi_I${object_id}_long_${run_id}_image_constant_trainseed${seed}"
    for rollout in "$dataset/RolloutDiffusionPolicyOnlinePb_${demo}_"*; do
      mv "$rollout" "$object_dir/"
      rollout_dirs+=("$object_dir/${rollout##*/}")
    done
  done
done

python "$misc/AnalyzeLiftingLongSuccess.py" "${rollout_dirs[@]}" \
  --output_dir "$eval_dir" \
  --expected_episode_count 165
