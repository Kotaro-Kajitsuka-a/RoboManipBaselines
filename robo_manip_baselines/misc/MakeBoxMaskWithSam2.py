"""SAM2で箱を追跡し、各.rmb内に front_box_mask.npz を保存する。

最初のフレームで一番大きい茶色の領域を枠で囲み、その枠だけをSAM2に渡して最後まで追跡する。
学習(DiffusionPolicyの --box_appearance_aug)は保存済みのマスクを読むだけなので、SAM2は不要。

RoboManipBaselinesのvenvとはtransformersのバージョンが合わないため、独立した環境で実行する:

uv run --no-project --python 3.11 --with 'transformers>=4.57' --with 'torch==2.12.1' \
  --with torchvision --with opencv-python-headless --with pillow \
  python robo_manip_baselines/misc/MakeBoxMaskWithSam2.py <dataset_dir>
"""

import argparse
import glob
import os

import cv2
import numpy as np
import torch
from transformers import Sam2VideoModel, Sam2VideoProcessor

MODEL_NAME = "facebook/sam2.1-hiera-small"


def read_video(path, skip):
    capture = cv2.VideoCapture(path)
    frames = []
    while True:
        ret, frame = capture.read()
        if not ret:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    return frames[::skip]


def find_box_bbox(image):
    """一番大きい茶色の領域の [x_min, y_min, x_max, y_max]。"""
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    brown = cv2.inRange(hsv, (8, 76, 51), (22, 255, 255))
    brown = cv2.morphologyEx(brown, cv2.MORPH_OPEN, np.ones((15, 15)))
    _, _, stats, _ = cv2.connectedComponentsWithStats(brown)
    x, y, w, h, _ = stats[1 + stats[1:, cv2.CC_STAT_AREA].argmax()]
    return [int(x), int(y), int(x + w), int(y + h)]


def track_box(model, processor, frames):
    session = processor.init_video_session(
        video=frames,
        inference_device="cuda",
        video_storage_device="cpu",
        processing_device="cpu",
        dtype=torch.float32,
    )
    processor.add_inputs_to_inference_session(
        inference_session=session,
        frame_idx=0,
        obj_ids=1,
        input_boxes=[[find_box_bbox(frames[0])]],
    )
    model(inference_session=session, frame_idx=0)
    masks = []
    for output in model.propagate_in_video_iterator(session, start_frame_idx=0):
        logits = processor.post_process_masks(
            [output.pred_masks],
            original_sizes=[frames[0].shape[:2]],
            binarize=False,
        )[0]
        masks.append((logits[0, 0] > 0).cpu().numpy())
    return masks


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dataset_dir", type=str)
    parser.add_argument("--skip", type=int, default=3, help="学習時の --skip と同じ値")
    parser.add_argument("--image_size", type=int, nargs=2, default=[320, 240])
    args = parser.parse_args()

    model = Sam2VideoModel.from_pretrained(MODEL_NAME, dtype=torch.float32)
    model = model.cuda().eval()
    processor = Sam2VideoProcessor.from_pretrained(MODEL_NAME)

    video_paths = sorted(
        glob.glob(f"{args.dataset_dir}/**/front_rgb_image.rmb.mp4", recursive=True)
    )
    for video_path in video_paths:
        frames = read_video(video_path, args.skip)
        with torch.inference_mode(), torch.autocast("cuda", torch.float16):
            masks = track_box(model, processor, frames)
        masks = [
            cv2.resize(
                m.astype(np.float32), args.image_size, interpolation=cv2.INTER_AREA
            )
            >= 0.5
            for m in masks
        ]
        mask_path = os.path.join(os.path.dirname(video_path), "front_box_mask.npz")
        np.savez_compressed(mask_path, mask=np.stack(masks), skip=args.skip)
        print(f"{mask_path}: {len(masks)} frames")


if __name__ == "__main__":
    main()
