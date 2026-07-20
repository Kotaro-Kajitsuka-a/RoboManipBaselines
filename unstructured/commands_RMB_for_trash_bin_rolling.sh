python robo_manip_baselines/policy/rl_policy_dual/rl_tasks/view_single_aruco_marker.py





#########################################################################

python ./robo_manip_baselines/bin/CreatePpoCusMetaInfo.py \
  --config ./robo_manip_baselines/rl_tasks/trash_bin_rolling.json \
  --output "robo_manip_baselines/checkpoint/PpoCus/TrashBinRolling/model_meta_info.pkl" \
  --force

python ./robo_manip_baselines/bin/Rollout.py Sac RealXarm7DualFixedGripperDemo \
  --checkpoint robo_manip_baselines/checkpoint/PpoCus/TrashBinRolling/0714_ckpt_471.pt \
  --wait_before_start \
  --skip_draw 50000 \
  --save_rollout \
  --config ./robo_manip_baselines/envs/configs/RealXarm7DualDemoEnvTrashBinRolling.yaml \
  --world_idx_repeat_count 45


python ./bin/Train.py DiffusionPolicy \
  --dataset_dir ./dataset/0716_TrashBinRolling/ \
  --camera_names front \
  --scheduler ddim --num_epochs 1000 \
  --train_ratio 1.0 --val_ratio 0.01 \
  --seed 42

python ./robo_manip_baselines/bin/Rollout.py DiffusionPolicy RealXarm7DualFixedGripperDemo \
  --checkpoint robo_manip_baselines/checkpoint/DiffusionPolicy/aaa \
  --wait_before_start \
  --skip_draw 50000 \
  --save_rollout \
  --config ./robo_manip_baselines/envs/configs/RealXarm7DualDemoEnvTrashBinRollingRollout.yaml \
  --world_idx_repeat_count 45
###########################################################################


python ./robo_manip_baselines/bin/Train.py Act \
  --dataset_dir robo_manip_baselines/dataset/0719_TrashBinRolling_single_marker_removed/ \
  --camera_names front


python ./robo_manip_baselines/bin/Rollout.py Act RealXarm7DualFixedGripperDemo \
  --checkpoint robo_manip_baselines/checkpoint/Act/aaa \
  --wait_before_start \
  --skip_draw 50000 \
  --save_rollout \
  --config ./robo_manip_baselines/envs/configs/RealXarm7DualDemoEnvTrashBinRollingRollout.yaml \
  --world_idx_repeat_count 45


#teleop dual arm
python ./robo_manip_baselines/bin/Teleop.py RealXarm7DualFixedGripperDemo \
  --config ./robo_manip_baselines/envs/configs/RealXarm7DualDemoEnv_Rollout.yaml \
  --input_device_config ./robo_manip_baselines/teleop/configs/SpaceMouseDual.yaml
