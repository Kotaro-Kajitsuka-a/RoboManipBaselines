"""Score box rotation with OpenCV edges on the front camera."""

import csv

import cv2
import h5py
import numpy as np
from BoxTPR import (
    BASE,
    FRONT,
    T_MAX_SECONDS,
    K,
    parse_datasets,
    save_video,
    score,
    summarize,
    write_results,
)

RAYS = BASE[:3, :3] @ np.linalg.inv(K)


def plane(points):
    """Horizontal plane coordinates up to translation and common scale."""
    rays = np.c_[points, np.ones(len(points))] @ RAYS.T
    return rays[:, [1, 0]] / rays[:, 2:]


def estimate(frame):
    if frame.shape[:2] != (480, 640):
        raise ValueError("Expected 640x480 front RGB")
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (7, 63, 126), (30, 205, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, []
    top = max(contours, key=cv2.contourArea)
    # Identify the long axis before combining perpendicular edges. This keeps
    # an unrotated box near 0 degrees, not 90 degrees.
    _, (w, h), angle = cv2.minAreaRect(plane(top.reshape(-1, 2)).astype(np.float32))
    coarse = (angle + (90 if h > w else 0) + 45) % 180 - 45
    region = cv2.drawContours(np.zeros_like(mask), [top], -1, 255, -1)
    lines = cv2.createLineSegmentDetector().detect(region)[0]
    if lines is None:
        return None, []
    edges, angles = [], []
    for line in lines.reshape(-1, 2, 2):
        if np.linalg.norm(line[1] - line[0]) < 65:
            continue
        dx, dy = np.diff(plane(line), axis=0)[0]
        delta = (np.degrees(np.arctan2(dy, dx)) - coarse + 45) % 90 - 45
        if abs(delta) < 10:
            edges.append(line)
            angles.append(coarse + delta)
    return (float(np.median(angles)) if len(edges) >= 2 else None), edges


def evaluate(video):
    with h5py.File(video.parent / "main.rmb.hdf5") as f:
        t = np.asarray(f["time"], dtype=float).ravel()
    if len(t) < 2 or not np.all(np.diff(t) > 0):
        raise ValueError(f"Invalid timestamps: {video}")
    t -= t[0]
    end = min(t[-1], T_MAX_SECONDS)
    j = int(np.searchsorted(t, end))
    angles = np.full(len(t), np.nan)
    lines = []
    cap = cv2.VideoCapture(str(video))
    try:
        for i in range(len(t)):
            ok, frame = cap.read()
            if not ok:
                raise ValueError(f"Missing frame {i}: {video}")
            angles[i], edges = estimate(frame)
            lines.append(edges)
        if cap.read()[0]:
            raise ValueError(f"Extra frames: {video}")
    finally:
        cap.release()
    if t[j] != end and abs(angles[j] - angles[j - 1]) > 90:
        raise ValueError(f"Ambiguous angle at decision time: {video}")
    try:
        result = score(t, angles)
    except ValueError as exc:
        raise ValueError(f"{video}: {exc}") from exc
    save_video(video, t, lines, angles, None, result)
    return dict(**result, edges=len(lines[j]))


def main():
    for root in parse_datasets(__doc__):
        previous = root / "box_tpr_episodes.csv"
        yolo = {}
        if previous.exists():
            with previous.open() as f:
                yolo = {r["episode"]: r for r in csv.DictReader(f)}
        videos = sorted(root.rglob(FRONT))
        if not videos:
            raise FileNotFoundError(f"No {FRONT} in {root}")
        rows = []
        for i, video in enumerate(videos, 1):
            result = evaluate(video)
            episode = str(video.parent.relative_to(root))
            ref = yolo.get(episode, {})
            rows.append(
                dict(
                    dataset=root.name,
                    episode=episode,
                    **result,
                    yolo_deg=ref.get("final_deg"),
                    marker_deg=ref.get("marker_deg"),
                )
            )
            print(
                f"{root.name} {i}/{len(videos)}  {result['final_deg']:.2f} deg",
                flush=True,
            )
        write_results(root, rows, [summarize(root.name, rows)], edge=True)


if __name__ == "__main__":
    main()
