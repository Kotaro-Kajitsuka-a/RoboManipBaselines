"""Compute SR, ATR and TPR directly from front RGB and RMB timestamps."""

import argparse
import csv
import os
import subprocess
import sys
from pathlib import Path

import cv2
import h5py
import numpy as np
from arucoboard_modules.aruco_prompt import (
    DEFAULT_INTRINSICS_PATH,
    load_camera_intrinsics,
)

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
SUCCESS_MIN_DEGREE = 85.0
SUCCESS_MAX_DEGREE = 95.0
T_MAX_SECONDS = 30.0


def parse_datasets(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("datasets", type=Path, nargs="*")
    args = parser.parse_args()
    human = CLEAN.parent / "HumanDemoBoxRotation"
    if not human.exists():
        human = Path("../RoboManipBaselines") / human
    datasets = args.datasets or [CLEAN, human]
    cv2.setNumThreads(1)
    return datasets


def write_results(dataset, episodes, summaries, edge=False):
    names = (
        ("box_edges.csv", "box_edges_summary.csv")
        if edge
        else ("box_tpr_episodes.csv", "box_tpr_summary.csv")
    )
    for name, records in zip(names, (episodes, summaries)):
        with (dataset / name).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=records[0].keys())
            writer.writeheader()
            writer.writerows(records)
    for row in summaries:
        print(
            f"{row['dataset']}  TPR={row['tpr']:.6f}  SR={row['success_count']}/{row['count']} ({row['success_rate']:.2%})  ATR={row['atr']:.6f} s"
        )


def yaw_deg(q):
    from EstimateBoxPose import _solve_pnp_from_keypoints

    if not np.isfinite(q).all() or not cv2.isContourConvex(q.astype(np.float32)):
        return np.nan
    solution = _solve_pnp_from_keypoints(q, K, DIST)
    if solution is None:
        return np.nan
    r, _ = solution
    rotation = cv2.Rodrigues(r)[0]
    x_axis = BASE[:3, :3] @ rotation[:, 0]
    # The unmarked rectangle is invariant to a half-turn. Keep the 0 -> 90 task branch.
    yaw = -np.degrees(np.arctan2(x_axis[1], x_axis[0]))
    return (yaw + 45) % 180 - 45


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
    return points, scores, np.array([yaw_deg(q) for q in points])


def save_video(video, t, points, angles, scores, result):
    edge = scores is None
    method = "edge_" if edge else ""
    out = video.with_name(f"front_rgb_image_{method}estimation_result.rmb.mp4")
    tmp = out.with_suffix(".part.mp4")
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        "640x480",
        "-r",
        str(fps),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(tmp),
    ]
    try:
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as writer:
            for i, (q, angle) in enumerate(zip(points, angles)):
                ok, frame = cap.read()
                if not ok:
                    raise OSError(f"Cannot read {video} frame {i}")
                valid = np.isfinite(angle)
                inside = SUCCESS_MIN_DEGREE <= angle <= SUCCESS_MAX_DEGREE
                color = (137, 238, 75) if inside else (0, 191, 255)
                if edge:
                    for line in q:
                        cv2.line(
                            frame,
                            *np.rint(line).astype(int),
                            (255, 233, 30),
                            2,
                            cv2.LINE_AA,
                        )
                elif valid:
                    xy = np.rint(q).astype(np.int32)
                    cv2.polylines(frame, [xy], True, color, 2, cv2.LINE_AA)
                    for p in xy:
                        cv2.circle(frame, p, 4, color, -1, cv2.LINE_AA)
                    center = np.rint(q.mean(axis=0)).astype(np.int32)
                    end = np.rint(q[1:3].mean(axis=0)).astype(np.int32)
                    cv2.arrowedLine(frame, center, end, color, 2, cv2.LINE_AA)
                cv2.rectangle(frame, (0, 421), (639, 479), (33, 30, 21), -1)
                text = f"Yaw {angle:6.2f} deg" if valid else "No detection"
                status = ("IN RANGE" if inside else "OUTSIDE") if valid else "MISSING"
                if i == len(t) - 1 or t[i] >= T_MAX_SECONDS:
                    status = "SUCCESS" if result["success"] else "FAIL"
                    color = (137, 238, 75) if result["success"] else (80, 110, 255)
                cv2.putText(
                    frame,
                    f"{text}     {status}     target 85-95 deg",
                    (14, 445),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.62,
                    color,
                    2,
                    cv2.LINE_AA,
                )
                info = f"edges {len(q)}" if edge else f"confidence {scores[i]:.2f}"
                detail = f"FRONT    {t[i]:.2f} s    frame {i + 1}/{len(t)}    {info}"
                cv2.putText(
                    frame,
                    detail,
                    (14, 469),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.53,
                    (220, 226, 228),
                    1,
                    cv2.LINE_AA,
                )
                writer.stdin.write(frame.tobytes())
        if writer.returncode:
            raise RuntimeError(f"Failed to encode {out}")
        tmp.replace(out)
    finally:
        cap.release()
        tmp.unlink(missing_ok=True)


def score(t, angles):
    duration = float(t[-1])
    if duration <= 0 or not np.isfinite(t).all() or np.any(np.diff(t) < 0):
        raise ValueError("Invalid RMB timestamps")
    end = min(duration, T_MAX_SECONDS)
    angle = float(np.interp(end, t, angles))
    if not np.isfinite(angle):
        raise ValueError("Missing pose at the decision time")
    success = SUCCESS_MIN_DEGREE <= angle <= SUCCESS_MAX_DEGREE
    # Auxiliary duration: last entry into the target band before the decision.
    stable = None
    if success:
        before = angles[t < end]
        inside = (SUCCESS_MIN_DEGREE <= before) & (before <= SUCCESS_MAX_DEGREE)
        outside = np.flatnonzero(~inside)
        start = outside[-1] + 1 if len(outside) else 0
        stable = float(t[start]) if start < len(before) else end
    return {
        "duration": duration,
        "final_deg": angle,
        "success": int(success),
        "stable_s": stable,
        "tpr": 1 / end if success else -1 / T_MAX_SECONDS,
    }


def calculate_metrics(results) -> dict:
    count = len(results)
    successful_results = [result for result in results if result["success"]]
    success_count = len(successful_results)
    success_rate = success_count / count if count else float("nan")
    atr = (
        float(np.mean([result["duration"] for result in successful_results]))
        if successful_results
        else float("nan")
    )
    tpr = (
        float(np.mean([result["tpr"] for result in results]))
        if results
        else float("nan")
    )
    return {
        "count": count,
        "success_count": success_count,
        "success_rate": success_rate,
        "atr": atr,
        "tpr": tpr,
    }


def summarize(name, group):
    metrics = calculate_metrics(group)
    entries = [r["stable_s"] for r in group if r["success"]]
    return dict(
        dataset=name,
        **metrics,
        mean_stable_s=float(np.mean(entries)) if entries else None,
    )


def main():
    roots = parse_datasets(__doc__)
    from ultralytics import YOLO

    model = YOLO(str(WEIGHTS))
    for dataset in roots:
        rows, summary = [], []
        videos = sorted(dataset.rglob(FRONT))
        if not videos:
            raise FileNotFoundError(f"No {FRONT} in {dataset}")
        group = []
        marker, heldout, marker_test = [], [], []
        if dataset.resolve() == CLEAN.resolve() and (ROOT / "episodes.csv").exists():
            with (ROOT / "episodes.csv").open() as f:
                manifest = list(csv.DictReader(f))
            if [r["path"] for r in manifest] != [
                str(v.relative_to(dataset)) for v in videos
            ]:
                raise ValueError("Teacher manifest does not match the video paths")
        else:
            manifest = []
        for i, video in enumerate(videos, 1):
            with h5py.File(video.parent / "main.rmb.hdf5") as f:
                t = np.asarray(f["time"], dtype=float).ravel()
            points, scores, angles = predict(model, video)
            if not len(t) or len(t) != len(angles):
                raise ValueError(f"Frame/time mismatch: {video}")
            try:
                result = score(t - t[0], angles)
            except ValueError as exc:
                raise ValueError(f"{video}: {exc}") from exc
            save_video(video, t - t[0], points, angles, scores, result)
            group.append(result)
            row = dict(
                dataset=dataset.name,
                episode=str(video.parent.relative_to(dataset)),
                **result,
                split="",
                marker_deg="",
                marker_success="",
            )
            if manifest:
                entry = manifest[i - 1]
                corners = np.load(ROOT / f"teacher_{int(entry['id']):02}.npy")
                if len(corners) != len(t):
                    raise ValueError(f"Teacher length mismatch: {video}")
                ref = score(t - t[0], np.array([yaw_deg(q) for q in corners]))
                marker.append(ref)
                row.update(
                    split=entry["split"],
                    marker_deg=ref["final_deg"],
                    marker_success=ref["success"],
                )
                if entry["split"] == "test":
                    heldout.append(result)
                    marker_test.append(ref)
            rows.append(row)
            print(
                f"{dataset.name} {i}/{len(videos)}  {result['final_deg']:.2f} deg",
                flush=True,
            )
        summary.append(summarize(dataset.name, group))
        if marker:
            summary.append(summarize("BoxRotationTop_ArUco", marker))
            summary.append(summarize("BoxRotationTop_test_YOLO", heldout))
            summary.append(summarize("BoxRotationTop_test_ArUco", marker_test))
        write_results(dataset, rows, summary)


if __name__ == "__main__":
    main()
