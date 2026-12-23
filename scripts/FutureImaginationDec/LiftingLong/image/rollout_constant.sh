#!/usr/bin/env bash
set -eu

# Set LIFTING_CAMERA_MODE=all to render and save every RGB and depth view.
camera_mode=${LIFTING_CAMERA_MODE:-right_rgb}

# Run from the repository root after train_constant.sh.
# The DP trained with object-specific constant PBs uses online PB adaptation during rollout.
eval_timestamp=$(date +%Y%m%d_%H%M%S)
# The LR sweep supplies the Adam learning rate and a separate result directory.
online_pb_lr=${1:-8e-3}
eval_dir=${2:-"robo_manip_baselines/dataset/tests/FutureImaginationDec/LiftingLong/eef_image_constant_${eval_timestamp}_$$"}
rmb_dir="$eval_dir/rmb"
wp4_checkpoint=robo_manip_baselines/checkpoint/WrenchPredictor4/DatasetMujocoUR5eLiftingiLong_right_image_vae_9_joint_pos_no_wrench/policy_best.ckpt
image_vae_checkpoint=robo_manip_baselines/checkpoint/ImageVAE/DatasetMujocoUR5eLiftingiLong_right_9/final_model
mkdir -p "$rmb_dir"

pids=()
for train_seed in 42 52 62; do
  (
    checkpoint="robo_manip_baselines/checkpoint/DiffusionPolicy/DatasetMujocoUR5eLiftingiLong_EefPose_image_constant_seed${train_seed}/policy_last.ckpt"

    python robo_manip_baselines/bin/Rollout.py \
      DiffusionPolicyOnlinePb MujocoUR5eLiftingi_I0_long \
      --camera_mode "$camera_mode" \
      --demo_name "MujocoUR5eLiftingi_I0_long_eef_image_constant_trainseed${train_seed}_${eval_timestamp}_$$" \
      --checkpoint "$checkpoint" \
      --wp4_checkpoint "$wp4_checkpoint" \
      --image_vae_checkpoint "$image_vae_checkpoint" \
      --image_vae_camera_name right \
      --initial_object_id 2 \
      --online_pb_lr "$online_pb_lr" \
      --seed 42 \
      --world_idx_list {70..74} \
      --auto_exit \
      --max_duration 30 \
      --save_rollout \
      --result_filename "$eval_dir/trainseed${train_seed}_I0.yaml" \
      --no_plot \
      --no_render

    python robo_manip_baselines/bin/Rollout.py \
      DiffusionPolicyOnlinePb MujocoUR5eLiftingi_I1_long \
      --camera_mode "$camera_mode" \
      --demo_name "MujocoUR5eLiftingi_I1_long_eef_image_constant_trainseed${train_seed}_${eval_timestamp}_$$" \
      --checkpoint "$checkpoint" \
      --wp4_checkpoint "$wp4_checkpoint" \
      --image_vae_checkpoint "$image_vae_checkpoint" \
      --image_vae_camera_name right \
      --initial_object_id 2 \
      --online_pb_lr "$online_pb_lr" \
      --seed 42 \
      --world_idx_list {170..174} \
      --auto_exit \
      --max_duration 30 \
      --save_rollout \
      --result_filename "$eval_dir/trainseed${train_seed}_I1.yaml" \
      --no_plot \
      --no_render

    python robo_manip_baselines/bin/Rollout.py \
      DiffusionPolicyOnlinePb MujocoUR5eLiftingi_I2_long \
      --camera_mode "$camera_mode" \
      --demo_name "MujocoUR5eLiftingi_I2_long_eef_image_constant_trainseed${train_seed}_${eval_timestamp}_$$" \
      --checkpoint "$checkpoint" \
      --wp4_checkpoint "$wp4_checkpoint" \
      --image_vae_checkpoint "$image_vae_checkpoint" \
      --image_vae_camera_name right \
      --initial_object_id 2 \
      --online_pb_lr "$online_pb_lr" \
      --seed 42 \
      --world_idx_list {270..274} \
      --auto_exit \
      --max_duration 30 \
      --save_rollout \
      --result_filename "$eval_dir/trainseed${train_seed}_I2.yaml" \
      --no_plot \
      --no_render

    python robo_manip_baselines/bin/Rollout.py \
      DiffusionPolicyOnlinePb MujocoUR5eLiftingi_I3_long \
      --camera_mode "$camera_mode" \
      --demo_name "MujocoUR5eLiftingi_I3_long_eef_image_constant_trainseed${train_seed}_${eval_timestamp}_$$" \
      --checkpoint "$checkpoint" \
      --wp4_checkpoint "$wp4_checkpoint" \
      --image_vae_checkpoint "$image_vae_checkpoint" \
      --image_vae_camera_name right \
      --initial_object_id 2 \
      --online_pb_lr "$online_pb_lr" \
      --seed 42 \
      --world_idx_list {370..374} \
      --auto_exit \
      --max_duration 30 \
      --save_rollout \
      --result_filename "$eval_dir/trainseed${train_seed}_I3.yaml" \
      --no_plot \
      --no_render

    python robo_manip_baselines/bin/Rollout.py \
      DiffusionPolicyOnlinePb MujocoUR5eLiftingi_I4_long \
      --camera_mode "$camera_mode" \
      --demo_name "MujocoUR5eLiftingi_I4_long_eef_image_constant_trainseed${train_seed}_${eval_timestamp}_$$" \
      --checkpoint "$checkpoint" \
      --wp4_checkpoint "$wp4_checkpoint" \
      --image_vae_checkpoint "$image_vae_checkpoint" \
      --image_vae_camera_name right \
      --initial_object_id 2 \
      --online_pb_lr "$online_pb_lr" \
      --seed 42 \
      --world_idx_list {470..474} \
      --auto_exit \
      --max_duration 30 \
      --save_rollout \
      --result_filename "$eval_dir/trainseed${train_seed}_I4.yaml" \
      --no_plot \
      --no_render

    python robo_manip_baselines/bin/Rollout.py \
      DiffusionPolicyOnlinePb MujocoUR5eLiftingi_I5_long \
      --camera_mode "$camera_mode" \
      --demo_name "MujocoUR5eLiftingi_I5_long_eef_image_constant_trainseed${train_seed}_${eval_timestamp}_$$" \
      --checkpoint "$checkpoint" \
      --wp4_checkpoint "$wp4_checkpoint" \
      --image_vae_checkpoint "$image_vae_checkpoint" \
      --image_vae_camera_name right \
      --initial_object_id 2 \
      --online_pb_lr "$online_pb_lr" \
      --seed 42 \
      --world_idx_list {570..574} \
      --auto_exit \
      --max_duration 30 \
      --save_rollout \
      --result_filename "$eval_dir/trainseed${train_seed}_I5.yaml" \
      --no_plot \
      --no_render

    python robo_manip_baselines/bin/Rollout.py \
      DiffusionPolicyOnlinePb MujocoUR5eLiftingi_I6_long \
      --camera_mode "$camera_mode" \
      --demo_name "MujocoUR5eLiftingi_I6_long_eef_image_constant_trainseed${train_seed}_${eval_timestamp}_$$" \
      --checkpoint "$checkpoint" \
      --wp4_checkpoint "$wp4_checkpoint" \
      --image_vae_checkpoint "$image_vae_checkpoint" \
      --image_vae_camera_name right \
      --initial_object_id 2 \
      --online_pb_lr "$online_pb_lr" \
      --seed 42 \
      --world_idx_list {670..674} \
      --auto_exit \
      --max_duration 30 \
      --save_rollout \
      --result_filename "$eval_dir/trainseed${train_seed}_I6.yaml" \
      --no_plot \
      --no_render

    python robo_manip_baselines/bin/Rollout.py \
      DiffusionPolicyOnlinePb MujocoUR5eLiftingi_I7_long \
      --camera_mode "$camera_mode" \
      --demo_name "MujocoUR5eLiftingi_I7_long_eef_image_constant_trainseed${train_seed}_${eval_timestamp}_$$" \
      --checkpoint "$checkpoint" \
      --wp4_checkpoint "$wp4_checkpoint" \
      --image_vae_checkpoint "$image_vae_checkpoint" \
      --image_vae_camera_name right \
      --initial_object_id 2 \
      --online_pb_lr "$online_pb_lr" \
      --seed 42 \
      --world_idx_list {770..774} \
      --auto_exit \
      --max_duration 30 \
      --save_rollout \
      --result_filename "$eval_dir/trainseed${train_seed}_I7.yaml" \
      --no_plot \
      --no_render

    python robo_manip_baselines/bin/Rollout.py \
      DiffusionPolicyOnlinePb MujocoUR5eLiftingi_I8_long \
      --camera_mode "$camera_mode" \
      --demo_name "MujocoUR5eLiftingi_I8_long_eef_image_constant_trainseed${train_seed}_${eval_timestamp}_$$" \
      --checkpoint "$checkpoint" \
      --wp4_checkpoint "$wp4_checkpoint" \
      --image_vae_checkpoint "$image_vae_checkpoint" \
      --image_vae_camera_name right \
      --initial_object_id 2 \
      --online_pb_lr "$online_pb_lr" \
      --seed 42 \
      --world_idx_list {870..874} \
      --auto_exit \
      --max_duration 30 \
      --save_rollout \
      --result_filename "$eval_dir/trainseed${train_seed}_I8.yaml" \
      --no_plot \
      --no_render

    python robo_manip_baselines/bin/Rollout.py \
      DiffusionPolicyOnlinePb MujocoUR5eLiftingi_I9_long \
      --camera_mode "$camera_mode" \
      --demo_name "MujocoUR5eLiftingi_I9_long_eef_image_constant_trainseed${train_seed}_${eval_timestamp}_$$" \
      --checkpoint "$checkpoint" \
      --wp4_checkpoint "$wp4_checkpoint" \
      --image_vae_checkpoint "$image_vae_checkpoint" \
      --image_vae_camera_name right \
      --initial_object_id 2 \
      --online_pb_lr "$online_pb_lr" \
      --seed 42 \
      --world_idx_list {970..974} \
      --auto_exit \
      --max_duration 30 \
      --save_rollout \
      --result_filename "$eval_dir/trainseed${train_seed}_I9.yaml" \
      --no_plot \
      --no_render

    python robo_manip_baselines/bin/Rollout.py \
      DiffusionPolicyOnlinePb MujocoUR5eLiftingi_I10_long \
      --camera_mode "$camera_mode" \
      --demo_name "MujocoUR5eLiftingi_I10_long_eef_image_constant_trainseed${train_seed}_${eval_timestamp}_$$" \
      --checkpoint "$checkpoint" \
      --wp4_checkpoint "$wp4_checkpoint" \
      --image_vae_checkpoint "$image_vae_checkpoint" \
      --image_vae_camera_name right \
      --initial_object_id 2 \
      --online_pb_lr "$online_pb_lr" \
      --seed 42 \
      --world_idx_list {1070..1074} \
      --auto_exit \
      --max_duration 30 \
      --save_rollout \
      --result_filename "$eval_dir/trainseed${train_seed}_I10.yaml" \
      --no_plot \
      --no_render

    for object_id in {0..10}; do
      object_dir="$rmb_dir/WrenchPredObject${object_id}"
      mkdir -p "$object_dir"
      mv "robo_manip_baselines/dataset/RolloutDiffusionPolicyOnlinePb_MujocoUR5eLiftingi_I${object_id}_long_eef_image_constant_trainseed${train_seed}_${eval_timestamp}_$$_"* "$object_dir/"
    done
  ) &
  pids+=("$!")
done

status=0
for pid in "${pids[@]}"; do
  wait "$pid" || status=1
done
if [ "$status" -ne 0 ]; then exit 1; fi

python robo_manip_baselines/misc/futureimagination/AnalyzeLiftingLongSuccess.py \
  "$rmb_dir" \
  --output_dir "$eval_dir" \
  --expected_episode_count 165
