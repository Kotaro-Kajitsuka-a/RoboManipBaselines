run_id=Dec22Image

dataset=robo_manip_baselines/dataset
source_dir="$dataset/DatasetMujocoUR5eLiftingiLong"
data_dir="$dataset/DatasetMujocoUR5eLiftingiLong_${run_id}"
checkpoint=robo_manip_baselines/checkpoint
vae="$checkpoint/ImageVAE/$run_id/right_9"
state_wp4="$checkpoint/WrenchPredictor4/$run_id/state"
image_wp4="$checkpoint/WrenchPredictor4/$run_id/image"
dp="$checkpoint/DiffusionPolicy/$run_id"
results="$dataset/tests/FutureImaginationDec/LiftingLong/$run_id"
misc=robo_manip_baselines/misc/futureimagination
wp4=robo_manip_baselines/policy/wrench_predictor4
