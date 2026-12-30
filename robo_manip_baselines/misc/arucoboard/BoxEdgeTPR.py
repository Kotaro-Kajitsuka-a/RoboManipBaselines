"""Score front-camera box rotation from detected edges using only OpenCV."""

import argparse
import csv
from pathlib import Path

import cv2
import h5py
import numpy as np
from BoxTopPose import BASE, K
from BoxTPR import (
    CLEAN,
    FRONT,
    T_MAX_SECONDS,
    failure_result,
    flagged_failure,
    print_summary,
    save_video,
    score,
    summarize,
)

RAYS = BASE[:3, :3] @ np.linalg.inv(K)
END_TIME = "box_end_time.csv"
MANUAL_SUCCESS = "box_success.csv"


def load_success(video):
    path = video.with_name(MANUAL_SUCCESS)
    if not path.exists():
        return None
    with path.open(newline="") as f:
        rows = list(csv.reader(f))
    if rows not in ([["success"], ["0"]], [["success"], ["1"]]):
        raise ValueError(f"Expected success 0 or 1 in {path}")
    return int(rows[1][0])


def load_end_time(video):
    path = video.with_name(END_TIME)
    if not path.exists():
        return None
    try:
        with path.open(newline="") as f:
            header, row = csv.reader(f)
        (value,) = row
        end = float(value)
    except ValueError as exc:
        raise ValueError(f"Expected one end_s value in {path}") from exc
    if header != ["end_s"] or not np.isfinite(end) or end <= 0:
        raise ValueError(f"Invalid end_s in {path}")
    return end


def plane(points):
    """Horizontal plane coordinates up to translation and common scale."""
    rays = np.c_[points, np.ones(len(points))] @ RAYS.T
    return rays[:, [1, 0]] / rays[:, 2:]


def project_edges(corners):
    rays = np.c_[corners[:, ::-1], np.ones(4)] @ np.linalg.inv(RAYS).T
    pixels = rays[:, :2] / rays[:, 2:]
    return np.stack([pixels, np.roll(pixels, -1, axis=0)], axis=1)


def estimate(frame, env=None, previous=np.nan):
    if frame.shape[:2] != (480, 640):
        raise ValueError("Expected 640x480 front RGB")
    if env is not None:
        return env_estimator(env)(frame, previous)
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


def env_estimator(env):
    if env == 1:
        from BoxEdgeTPREnv1 import estimate
    elif env == 2:
        from BoxEdgeTPREnv2 import estimate
    else:
        raise ValueError(f"Unknown environment: {env}")
    return estimate


def read_timestamps(video):
    hdf5_path = video.parent / "main.rmb.hdf5"
    try:
        with h5py.File(hdf5_path, "r") as f:
            t = np.asarray(f["time"], dtype=float).ravel()
    except (OSError, KeyError, ValueError, TypeError, RuntimeError) as exc:
        raise RuntimeError(
            f"Failed to read timestamps from {hdf5_path}: {exc}"
        ) from exc
    if len(t) < 2 or not np.isfinite(t).all() or not np.all(np.diff(t) > 0):
        raise ValueError(f"Invalid timestamps: {hdf5_path}")
    return t - t[0]


def manual_timestamps(video):
    cap = cv2.VideoCapture(str(video))
    try:
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
    finally:
        cap.release()
    if count < 2:
        raise ValueError(f"Cannot read video: {video}")
    try:
        t = read_timestamps(video)
        if len(t) == count:
            return t, "RMB"
        print(f"Frame/time mismatch: {video}")
    except (ValueError, RuntimeError) as exc:
        print(exc)
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError(f"Invalid FPS: {video}")
    print(f"Using estimated times from video FPS ({fps}): {video}", flush=True)
    return np.arange(count) / fps, "FPS"


def manual_result(video, success, end_s, write_video):
    t, source = manual_timestamps(video)
    duration = float(t[-1] if end_s is None or not success else end_s)

    result = dict(
        duration=duration,
        final_deg=None,
        success=success,
        stable_s=None,
        tpr=1 / min(duration, T_MAX_SECONDS) if success else -1 / T_MAX_SECONDS,
        edges=None,
        judgment="manual",
        time_source=source,
    )
    if write_video:
        save_video(video, t, [()] * len(t), np.full(len(t), np.nan), None, result)
    return result


def evaluate(video, estimator=estimate, write_video=True, end_s=None):
    if flagged_failure(video):
        return dict(
            **failure_result(), edges=None, judgment="failure_flag", time_source=None
        ), None
    t = read_timestamps(video)

    angles = np.full(len(t), np.nan)
    lines = []

    cap = cv2.VideoCapture(str(video))

    def frames():
        nonlocal frame
        for i in range(len(t)):
            ok, frame = cap.read()
            if not ok:
                raise ValueError(f"Missing frame {i}: {video}")
            if frame.shape[:2] != (480, 640):
                raise ValueError(f"Expected 640x480 front RGB: {video}")
            yield frame

    frame = None
    try:
        if hasattr(estimator, "track"):
            angles, lines = estimator.track(frames(), t)
        else:
            angles = np.full(len(t), np.nan)
            lines = []
            for i, image in enumerate(frames()):
                angles[i], edges = estimator(
                    image, previous=angles[i - 1] if i else np.nan
                )
                lines.append(edges)
        if cap.read()[0]:
            raise ValueError(f"Extra frames: {video}")
    finally:
        cap.release()
    return angles, lines, frame


def evaluate(video, estimator=estimate, write_video=True, end_s=None):
    if flagged_failure(video):
        return dict(
            **failure_result(), edges=None, judgment="failure_flag", time_source=None
        ), None
    t = read_timestamps(video)
    if end_s is not None and not 0 < end_s <= t[-1]:
        raise ValueError(f"End {end_s}s outside recording (0, {t[-1]}]s: {video}")
    angles, lines, frame = track_video(video, estimator, t)
    try:
        result = score(t, angles, end_s, final_frame=True)
    except ValueError as exc:
        raise ValueError(f"{video}: {exc}") from exc
    if write_video:
        save_video(video, t, lines, angles, None, result)
    for line in lines[-1]:
        cv2.line(frame, *np.rint(line).astype(int), (255, 233, 30), 2, cv2.LINE_AA)
    return dict(
        **result, edges=len(lines[-1]), judgment="edge", time_source="RMB"
    ), frame


def evaluation_times(videos, args):
    if args.no_manual_end:
        return {}
    times = {}
    for video in videos:
        if flagged_failure(video):
            continue
        end = load_end_time(video)
        if end is not None:
            times[video] = end
    print(f"Manual end: {len(times)}, recording end: {len(videos) - len(times)}")
    return times


def evaluate_env(root, videos, estimator, write_video, times):
    rows = []
    groups = {}
    for video in videos:
        episode = video.parent.relative_to(root)
        if flagged_failure(video) or (success := load_success(video)) is None:
            result, _ = evaluate(video, estimator, write_video, times.get(video))
        else:
            result = manual_result(video, success, times.get(video), write_video)
        rows.append(dict(dataset=root.name, episode=str(episode), **result))
        if episode.parts and episode.parts[0].startswith("seed"):
            groups.setdefault(episode.parts[0], []).append(result)

    groups[root.name] = rows
    summaries = [summarize(name, group) for name, group in groups.items()]
    for stats in summaries:
        print_summary(stats["dataset"], stats)
    for filename, records in (
        ("box_edges.csv", rows),
        ("box_edges_summary.csv", summaries),
    ):
        with (root / filename).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=records[0].keys())
            writer.writeheader()
            writer.writerows(records)


def parse_args(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("datasets", nargs="*", type=Path)
    parser.add_argument(
        "--no-manual-end",
        action="store_true",
        help=f"Ignore {END_TIME} and use recording end for all episodes",
    )
    parser.add_argument(
        "--no-video", action="store_true", help="Skip annotated MP4 encoding"
    )
    return parser.parse_args()


def run_env(env, estimator, description):
    args = parse_args(description)
    cv2.setNumThreads(1)
    default = (
        Path(__file__).resolve().parents[2]
        / "dataset"
        / f"HumanDemoBoxRotationENV{env}"
    )
    for root in args.datasets or [default]:
        videos = sorted(root.rglob(FRONT))
        if not videos:
            raise FileNotFoundError(f"No {FRONT} in {root}. Extract the dataset first.")
        times = evaluation_times(videos, args)
        evaluate_env(root, videos, estimator, not args.no_video, times)


def main():
    args = parse_args(__doc__)
    human = CLEAN.parent / "HumanDemoBoxRotation"
    if not human.exists():
        human = Path("../RoboManipBaselines") / human
    datasets = args.datasets or [CLEAN, human]
    cv2.setNumThreads(1)
    for root in datasets:
        videos = sorted(root.rglob(FRONT))
        if not videos:
            raise FileNotFoundError(f"No {FRONT} in {root}. Extract the dataset first.")
        parts = {part.lower() for part in root.parts}
        env = next((n for n in (1, 2) if f"humandemoboxrotationenv{n}" in parts), None)
        times = evaluation_times(videos, args)
        estimator = env_estimator(env) if env is not None else estimate
        evaluate_env(root, videos, estimator, not args.no_video, times)


if __name__ == "__main__":
    main()
