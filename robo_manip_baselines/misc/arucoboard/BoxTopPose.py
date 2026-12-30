"""Prepare, train and run the front-camera box keypoint detector from the repository root."""

import argparse
import csv
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml
from arucoboard_modules.aruco_prompt import (
    DEFAULT_INTRINSICS_PATH,
    GRIDBOARD_H_M,
    GRIDBOARD_W_M,
    _build_board,
    load_camera_intrinsics,
)
from PrepareYoloDataset import _split_videos, _to_yolo_line

ROOT = Path(__file__).resolve().parents[3] / "runs/box_top_pose"
sys.path.insert(0, str(ROOT / "deps"))
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "config"))
os.environ.setdefault("YOLO_OFFLINE", "true")
CALIB = Path(__file__).resolve().parents[2] / "calib/base_center_T_top.calib"
BASE = np.loadtxt(CALIB)
WEIGHTS = ROOT / "fit/weights/best.pt"
RAW = Path("robo_manip_baselines/dataset/BoxRotationTop")
CLEAN = RAW.with_name("BoxRotationTop_board_removed")
FRONT = "front_rgb_image.rmb.mp4"
K, DIST = load_camera_intrinsics(DEFAULT_INTRINSICS_PATH, "front")
W, H = GRIDBOARD_W_M, GRIDBOARD_H_M
RECT = np.float32([[0, 0, 0], [W, 0, 0], [W, H, 0], [0, H, 0]])
dictionary, params, board = _build_board()
params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
params.cornerRefinementWinSize = 3
detector = cv2.aruco.ArucoDetector(dictionary, params)


def teacher(frame):
    # Detect on the original frame, never on the marker-removed network input.
    corners, ids, _ = detector.detectMarkers(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    if ids is None or len(ids) < 5:
        return None
    obj, px = board.matchImagePoints(corners, ids)
    if obj is None or len(obj) < 20:
        return None
    obj, px = obj.reshape(-1, 3), px.reshape(-1, 2)
    _, keep = cv2.findHomography(obj[:, :2], px, cv2.RANSAC, 2.0)
    if keep is None or keep.sum() < 20:
        return None
    ok = keep.ravel().astype(bool)
    success, r, t = cv2.solvePnP(obj[ok], px[ok], K, DIST)
    if not success or t[2, 0] <= 0:
        return None
    q = cv2.projectPoints(RECT, r, t, K, DIST)[0].reshape(4, 2)
    if not (
        np.all(q >= 0) and np.all(q < [640, 480]) and 19000 < cv2.contourArea(q) < 25000
    ):
        return None
    return q


def prepare(raw_root=RAW, clean_root=CLEAN, output=ROOT, prefix=""):
    cv2.setNumThreads(2)
    videos = sorted(raw_root.rglob(FRONT))
    if len(videos) != 45:
        raise ValueError(f"Expected 45 videos in {raw_root}, found {len(videos)}")
    pool, test = _split_videos(videos, 0.8, 42)
    val = pool[32:]
    for kind in ("images", "labels"):
        for split in ("train", "val"):
            (output / kind / split).mkdir(parents=True, exist_ok=True)
    with (output / f"{prefix}episodes.csv").open("w") as fp:
        writer = csv.writer(fp)
        writer.writerow(["id", "split", "path", "frames", "accepted", "sampled"])
        for i, path in enumerate(videos):
            rel = path.relative_to(raw_root)
            split = "test" if path in test else "val" if path in val else "train"
            raw, clean = (cv2.VideoCapture(str(p)) for p in (path, clean_root / rel))
            n = int(raw.get(cv2.CAP_PROP_FRAME_COUNT))
            assert n > 0 and n == clean.get(cv2.CAP_PROP_FRAME_COUNT)
            labels = np.full((n, 4, 2), np.nan, np.float32)
            count = 0
            for j in range(n):
                ok, original = raw.read()
                assert ok and clean.grab() and original.shape == (480, 640, 3)
                q = teacher(original)
                if q is None:
                    continue
                labels[j] = q
                if split == "test" or (j % 8 and j != n - 1):
                    continue
                ok, frame = clean.retrieve()
                assert ok and frame.shape == original.shape
                name = f"{prefix}{i:02}_{j:04}"
                image = output / "images" / split / f"{name}.jpg"
                if not cv2.imwrite(str(image), frame):
                    raise OSError(image)
                (output / "labels" / split / f"{name}.txt").write_text(
                    _to_yolo_line(q, 640, 480, 0) + "\n"
                )
                count += 1
            raw.release()
            clean.release()
            np.save(output / f"{prefix}teacher_{i:02}.npy", labels)
            accepted = np.isfinite(labels[:, 0, 0]).sum()
            writer.writerow([i, split, rel, n, accepted, count])
            print(i, split, accepted, n, count, flush=True)
    config = {
        "path": str(output),
        "train": "images/train",
        "val": "images/val",
        "names": {0: "box"},
        "kpt_shape": [4, 3],
    }
    (output / "box.yaml").write_text(yaml.safe_dump(config))


def train(output=ROOT, weights=ROOT / "yolo26n-pose.pt", epochs=30, degrees=0):
    from ultralytics import YOLO

    if (output / "fit").exists():
        raise FileExistsError(
            "Move the previous fit directory before starting a new run."
        )
    model = YOLO(str(weights))
    model.train(
        data=str(output / "box.yaml"),
        project=str(output),
        name="fit",
        device=0,
        imgsz=320,
        batch=12,
        epochs=epochs,
        degrees=degrees,
        workers=2,
        seed=42,
        mosaic=0,
        fliplr=0,
        scale=0.12,
        translate=0.06,
        plots=False,
    )


def pose(q):
    from EstimateBoxPose import BOX_DEPTH_M, _solve_pnp_from_keypoints

    if not np.isfinite(q).all() or not cv2.isContourConvex(q.astype(np.float32)):
        return np.full(4, np.nan)
    solution = _solve_pnp_from_keypoints(q, K, DIST)
    if solution is None:
        return np.full(4, np.nan)
    r, t = solution
    rotation = cv2.Rodrigues(r)[0]
    center = t.ravel() + rotation @ [W / 2, H / 2, BOX_DEPTH_M / 2]
    xyz = BASE[:3, :3] @ center + BASE[:3, 3]
    x_axis = BASE[:3, :3] @ rotation[:, 0]
    # The unmarked rectangle is invariant to a half-turn. Keep the 0 -> 90 task branch.
    yaw = -np.degrees(np.arctan2(x_axis[1], x_axis[0]))
    return np.r_[xyz, (yaw + 45) % 180 - 45]


def predict(model, video):
    cap = cv2.VideoCapture(str(video))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if n <= 0 or (cap.get(3), cap.get(4)) != (640, 480):
        raise ValueError(f"Expected a 640x480 front video: {video}")
    points = np.full((n, 4, 2), np.nan, np.float32)
    scores = np.zeros(n)
    for start in range(0, n, 16):
        frames = []
        for j in range(start, min(start + 16, n)):
            ok, frame = cap.read()
            if not ok:
                raise OSError(f"Cannot read {video} frame {j}")
            frames.append(frame)
        results = model.predict(
            frames, device=0, imgsz=320, rect=False, conf=0.25, max_det=1, verbose=False
        )
        for j, result in enumerate(results, start):
            if len(result.boxes):
                points[j] = result.keypoints.xy[0].cpu().numpy()
                scores[j] = float(result.boxes.conf[0])
    cap.release()
    return points, scores, np.array([pose(q) for q in points])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    stages.add_parser("prepare")
    stages.add_parser("train")
    joint = stages.add_parser(
        "finetune-env12", help="Train on both marker-removed environments"
    )
    joint.add_argument(
        "dataset_dir",
        type=Path,
        help="Parent of BoxRotationTopEnv1 and BoxRotationTopEnv2",
    )
    single = stages.add_parser("predict")
    single.add_argument("video", type=Path)
    single.add_argument("csv", type=Path)
    single.add_argument("--weights", type=Path, default=WEIGHTS)
    args = parser.parse_args()
    if args.stage == "finetune-env12":
        output = ROOT / "env12"
        if (output / "fit").exists():
            raise FileExistsError(output / "fit")
        for env in (1, 2):
            raw = args.dataset_dir / f"BoxRotationTopEnv{env}"
            clean = raw.with_name(raw.name + "_board_removed")
            prepare(raw, clean, output, f"env{env}_")
        return train(output, WEIGHTS, epochs=15, degrees=15)
    if args.stage == "prepare":
        return prepare()
    if args.stage == "train":
        return train()

    from ultralytics import YOLO

    _, scores, poses = predict(YOLO(str(args.weights)), args.video)
    with args.csv.open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["frame", "confidence", "x_m", "y_m", "z_m", "box_z_degree"])
        for j, row in enumerate(poses):
            writer.writerow([j, scores[j], *row])
    angle = poses[-1, 3]
    status = (
        "missing"
        if not np.isfinite(angle)
        else ("success" if 85 <= angle <= 95 else "outside")
    )
    if args.video.with_name("failure_flag.csv").is_file():
        status = "failure_flag"
    print(f"Final angle: {angle:.2f} deg ({status}, last frame)")


if __name__ == "__main__":
    main()
