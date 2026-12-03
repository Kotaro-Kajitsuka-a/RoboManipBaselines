#!/bin/bash
#PBS -q rt_HG
#PBS -l select=1
#PBS -l walltime=30:00:00
#PBS -P gag51454


source ~/miniconda3/bin/activate
conda activate pi0_Env2_recent

cd ~/projects/FlexiblePressureSensor/RoboManipBaselines/

set -e



lerobot-train \
  --dataset.root=robo_manip_baselines/dataset/Datasets/lerobot_1201_knife_potate \
  --output_dir=pi0_lerobot_1201_knife_potate \
  --dataset.repo_id=local_dataset \
  --policy.type=pi0 \
  --job_name=pi0_training \
  --policy.pretrained_path=lerobot/pi0_base \
  --policy.repo_id=local_repo \
  --policy.compile_model=true \
  --policy.gradient_checkpointing=false \
  --policy.dtype=bfloat16 \
  --policy.freeze_vision_encoder=false \
  --policy.train_expert_only=true \
  --policy.push_to_hub=false \
  --policy.input_features='{"observation.images.right_rgb": {"shape":[3,224,224], "type":"VISUAL"}, "observation.images.hand_rgb": {"shape":[3,224,224], "type":"VISUAL"}, "observation.state": {"shape":[8], "type":"STATE"}}' \
  --policy.output_features='{"action": {"shape":[8], "type":"ACTION"}}' \
  --policy.n_action_steps=8 \
  --policy.chunk_size=16 \
  --batch_size=32
