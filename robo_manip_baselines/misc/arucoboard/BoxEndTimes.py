"""Mark end times in seconds for episodes that pass the Edge evaluation."""

import argparse
import csv
import re
import time
from pathlib import Path

import cv2
import numpy as np
from BoxEdgeTPR import (
    END_TIME,
    FRONT,
    MANUAL_SUCCESS,
    env_estimator,
    estimate,
    flagged_failure,
    load_end_time,
    load_success,
    manual_timestamps,
    read_timestamps,
    track_video,
)
from BoxTPR import SUCCESS_MAX_DEGREE, SUCCESS_MIN_DEGREE, score

WINDOW = "Box end time"


def save_value(path, column, value):
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([column])
        writer.writerow([value])
    tmp.replace(path)
    print(f"Saved {column}={value} to {path}", flush=True)


def annotate(video, number, saved, judge=False, angles=None):
    t, source = manual_timestamps(video)
    cap = cv2.VideoCapture(str(video))
    try:
        if not cap.isOpened() or int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) != len(t):
            raise ValueError(f"Cannot open video or frame/time mismatch: {video}")
        i = 0 if saved is None else min(int(np.searchsorted(t, saved)), len(t) - 1)
        playing = saved is None
        typed = "" if saved is None else str(saved)
        if judge:
            i = len(t) - 1
            playing = False
        previous = -1
        while True:
            start = time.monotonic()
            if typed and typed != "." and 0 < float(typed) <= t[-1]:
                i = int(np.searchsorted(t, float(typed)))
            if previous != i:
                if previous + 1 != i:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, i)
                ok, frame = cap.read()
                if not ok:
                    raise ValueError(f"Missing frame {i}: {video}")
                previous = i
            playing = playing and i < len(t) - 1
            end = float(typed) if typed and typed != "." else t[i]
            valid = 0 < end <= t[-1] and typed != "."
            view = cv2.copyMakeBorder(frame, 0, 142, 0, 0, cv2.BORDER_CONSTANT)
            angle = angles[i] if angles is not None else np.nan
            inside = SUCCESS_MIN_DEGREE <= angle <= SUCCESS_MAX_DEGREE
            yaw = f"{angle:.2f} deg" if np.isfinite(angle) else "--"
            target = f"{SUCCESS_MIN_DEGREE:g}-{SUCCESS_MAX_DEGREE:g} deg"
            cv2.putText(
                view,
                f"Yaw {yaw}    Target {target}" + ("    IN RANGE" if inside else ""),
                (8, frame.shape[0] + 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.68,
                (137, 238, 75) if inside else (0, 191, 255),
                2,
                cv2.LINE_AA,
            )
            for row, text in enumerate(
                [
                    f"{number}  {video.parent.name[-24:]}   {t[i]:.3f} / {t[-1]:.3f} s",
                    "Edge error: Y success / N failure"
                    if judge
                    else f"End (s): {typed or f'{end:.3f}'}"
                    + ("" if valid else "   outside recording"),
                    "Space play/pause   A/D frame   J/L -/+1s   "
                    + ("FPS estimate" if source == "FPS" else "RMB time"),
                    "R replay   S defer   Q quit"
                    if judge
                    else "Type seconds or use current frame   Enter save   S skip   Q quit",
                ]
            ):
                cv2.putText(
                    view,
                    text,
                    (8, frame.shape[0] + 57 + 24 * row),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.52,
                    (230, 230, 230),
                    1,
                    cv2.LINE_AA,
                )
            cv2.imshow(WINDOW, view)
            delay = t[i + 1] - t[i] if playing else 0.1
            key = (
                cv2.waitKey(max(1, round(1000 * (delay - time.monotonic() + start))))
                & 255
            )
            if (
                key in (27, ord("q"))
                or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1
            ):
                return "quit"
            if key == ord("s"):
                return None
            if judge and chr(key).lower() in ("y", "n"):
                return int(chr(key).lower() == "y")
            if judge and key == ord("r"):
                i, playing = 0, True
                continue
            if not judge and key in (10, 13) and valid:
                return float(end)
            if key == 32:
                playing = not playing
                if playing and i == len(t) - 1:
                    i = 0
                typed = ""
            elif not judge and key in (8, 127):
                playing, typed = False, typed[:-1]
            elif not judge and chr(key) in "0123456789.":
                playing = False
                if saved is not None:
                    typed, saved = "", None
                if key != ord(".") or "." not in typed:
                    typed += chr(key)
            elif chr(key) in "adjl":
                playing, typed = False, ""
                if chr(key) in "ad":
                    i += 1 if key == ord("d") else -1
                else:
                    i = int(np.searchsorted(t, t[i] + (1 if key == ord("l") else -1)))
                i = min(max(0, i), len(t) - 1)
            elif playing:
                i += 1
    finally:
        cap.release()


def successful_videos(root, env, review, auto=False):
    videos = sorted(root.rglob(FRONT))
    if not videos:
        raise FileNotFoundError(f"No {FRONT} in {root}")
    cv2.setNumThreads(1)
    passed = []
    errors = []
    saved = existing = failed = 0
    for n, video in enumerate(videos, 1):
        if flagged_failure(video):
            print(f"FAIL (failure_flag.csv): {video.parent.relative_to(root)}")
            failed += 1
            continue
        path = video.with_name(END_TIME)
        if auto and path.exists():
            existing += 1
            continue
        match = re.search(r"env([12])(?!\d)", str(video.absolute()), re.IGNORECASE)
        number = env or (int(match[1]) if match else None)
        estimator = env_estimator(number) if number else estimate
        print(
            f"[Edge {number or 'default'} {n}/{len(videos)}] {video.parent.relative_to(root)}",
            flush=True,
        )
        angles = None
        try:
            success = load_success(video)
            if success is None:
                t = read_timestamps(video)
                angles, _, _ = track_video(video, estimator, t)
                result = score(t, angles, final_frame=True)
                success = result["success"]
                duration = result["duration"]
            elif review:
                print(f"Previous manual success: {success}")
                success = None
            elif auto and success:
                t, _ = manual_timestamps(video)
                duration = float(t[-1])
        except (ValueError, RuntimeError, OSError, cv2.error) as exc:
            if auto:
                errors.append((video.parent.relative_to(root), str(exc)))
                continue
            print(f"Edge error: {video}: {exc}", flush=True)
            success = None
        if auto:
            if success:
                save_value(path, "end_s", duration)
                saved += 1
            else:
                failed += 1
            continue
        if angles is None and (success is None or (success and not path.exists())):
            try:
                t, _ = manual_timestamps(video)
                angles, _, _ = track_video(video, estimator, t)
            except (ValueError, RuntimeError, OSError, cv2.error) as exc:
                print(f"Yaw unavailable: {video}: {exc}", flush=True)
        if success is None:
            try:
                choice = annotate(
                    video, f"{n}/{len(videos)}", None, judge=True, angles=angles
                )
            except (ValueError, cv2.error) as exc:
                print(f"Cannot review {video}: {exc}", flush=True)
                continue
            if choice == "quit":
                return []
            if choice is None:
                continue
            success = choice
            save_value(video.with_name(MANUAL_SUCCESS), "success", success)
        if success:
            passed.append((video, angles))
    if auto:
        print(
            f"Saved: {saved}, existing: {existing}, failed: {failed}, unresolved: {len(errors)}"
        )
        for episode, error in errors:
            print(f"Needs review: {episode}: {error}")
    else:
        print(f"Selected for timing: {len(passed)}/{len(videos)}", flush=True)
    return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--auto",
        action="store_true",
        help="Save recording end for successful episodes without an end time, without opening a window",
    )
    mode.add_argument("--review", action="store_true", help="Include saved successes")
    mode.add_argument(
        "--clear",
        action="store_true",
        help=f"Delete all {END_TIME} under dataset and exit",
    )
    parser.add_argument(
        "--env", type=int, choices=(1, 2), help="Override ENV1/ENV2 path detection"
    )
    args = parser.parse_args()
    root = args.dataset
    if not root.is_dir():
        raise NotADirectoryError(root)
    if args.clear:
        paths = [path for path in root.rglob(END_TIME) if path.is_file()]
        for path in paths:
            path.unlink()
        print(f"Deleted {len(paths)} {END_TIME} files under {root}")
        return
    if args.auto:
        successful_videos(root, args.env, review=False, auto=True)
        return
    try:
        mark_times(root, args.env, args.review)
    finally:
        cv2.destroyAllWindows()


def mark_times(root, env, review):
    videos = successful_videos(root, env, review)
    for n, (video, angles) in enumerate(videos, 1):
        episode = str(video.parent.relative_to(root))
        saved = load_end_time(video)
        if saved is not None and not review:
            continue
        print(f"[{n}/{len(videos)}] {episode}", flush=True)
        end = annotate(video, f"{n}/{len(videos)}", saved, angles=angles)
        if end == "quit":
            break
        if end is not None:
            save_value(video.with_name(END_TIME), "end_s", end)


if __name__ == "__main__":
    main()
