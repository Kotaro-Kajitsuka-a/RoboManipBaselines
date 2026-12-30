"""Compute SR, ATR and TPR directly from front RGB and RMB timestamps."""

import argparse
import csv
import subprocess
import sys
from pathlib import Path

import cv2
import h5py
import numpy as np
from BoxTopPose import CLEAN, FRONT, ROOT, WEIGHTS, pose, predict

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "success_judge"))
from EvalBoxRotationTPR import (
    SUCCESS_MAX_DEGREE,
    SUCCESS_MIN_DEGREE,
    T_MAX_SECONDS,
    calculate_metrics,
    print_summary,
)


def flagged_failure(video):
    return video.with_name("failure_flag.csv").is_file()


def failure_result():
    return dict(
        duration=None, final_deg=None, success=0, stable_s=None, tpr=-1 / T_MAX_SECONDS
    )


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
                if result.get("judgment") == "manual":
                    text, status = f"Manual ({result['time_source']})", ""
                if i == len(t) - 1 or (not edge and t[i] >= T_MAX_SECONDS):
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


def score(t, angles, end_s=None, *, final_frame=False):
    duration = float(t[-1] if end_s is None else end_s)
    if duration <= 0 or not np.isfinite(t).all() or np.any(np.diff(t) < 0):
        raise ValueError("Invalid RMB timestamps")
    elapsed = min(duration, T_MAX_SECONDS)
    end = t[-1] if final_frame else elapsed
    angle = float(angles[-1] if final_frame else np.interp(end, t, angles))
    if not np.isfinite(angle):
        if final_frame:
            raise ValueError(
                "Missing pose in the final frame. Run BoxEndTimes.py for manual judgment"
            )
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
        "tpr": 1 / elapsed if success else -1 / T_MAX_SECONDS,
    }


def summarize(name, group):
    metrics = calculate_metrics(group)
    entries = [
        r["stable_s"] for r in group if r["success"] and r["stable_s"] is not None
    ]
    return dict(
        dataset=name,
        **metrics,
        mean_stable_s=float(np.mean(entries)) if entries else None,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", type=Path, nargs="*")
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    args = parser.parse_args()
    human = CLEAN.parent / "HumanDemoBoxRotation"
    if not human.exists():
        human = Path("../RoboManipBaselines") / human
    datasets = args.datasets or [CLEAN, human]
    cv2.setNumThreads(1)
    model = None
    for dataset in datasets:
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
            flagged = flagged_failure(video)
            if flagged:
                result = failure_result()
            else:
                if model is None:
                    from ultralytics import YOLO

                    model = YOLO(str(args.weights))
                with h5py.File(video.parent / "main.rmb.hdf5") as f:
                    t = np.asarray(f["time"], dtype=float).ravel()
                points, scores, poses = predict(model, video)
                if not len(t) or len(t) != len(poses):
                    raise ValueError(f"Frame/time mismatch: {video}")
                try:
                    result = score(t - t[0], poses[:, 3])
                except ValueError as exc:
                    raise ValueError(f"{video}: {exc}") from exc
                save_video(video, t - t[0], points, poses[:, 3], scores, result)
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
                if flagged:
                    ref = result
                else:
                    corners = np.load(ROOT / f"teacher_{int(entry['id']):02}.npy")
                    if len(corners) != len(t):
                        raise ValueError(f"Teacher length mismatch: {video}")
                    ref = score(t - t[0], np.array([pose(q)[3] for q in corners]))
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
            status = (
                "FAIL (failure_flag.csv)"
                if flagged
                else f"{result['final_deg']:.2f} deg"
            )
            print(f"{dataset.name} {i}/{len(videos)}  {status}", flush=True)
        summary.append(summarize(dataset.name, group))
        if marker:
            summary.append(summarize("BoxRotationTop_ArUco", marker))
            summary.append(summarize("BoxRotationTop_test_YOLO", heldout))
            summary.append(summarize("BoxRotationTop_test_ArUco", marker_test))
        for name, records in (("episodes", rows), ("summary", summary)):
            with (dataset / f"box_tpr_{name}.csv").open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=records[0].keys())
                writer.writeheader()
                writer.writerows(records)
        for row in summary:
            print_summary(row["dataset"], row)
            print("Mean stable entry (s):", row["mean_stable_s"])


if __name__ == "__main__":
    main()
