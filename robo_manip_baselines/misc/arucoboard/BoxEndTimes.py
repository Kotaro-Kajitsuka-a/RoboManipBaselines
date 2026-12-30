"""Mark front-video end times in seconds, used automatically by BoxEdgeTPREnv1/2."""

import argparse
import csv
import time
from pathlib import Path

import cv2
import numpy as np
from BoxEdgeTPR import END_TIMES, FRONT, load_end_times, read_timestamps

WINDOW = "Box end time"


def annotate(video, number, saved):
    t = read_timestamps(video)
    cap = cv2.VideoCapture(str(video))
    try:
        if not cap.isOpened() or int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) != len(t):
            raise ValueError(f"Cannot open video or frame/time mismatch: {video}")
        i = 0 if saved is None else min(int(np.searchsorted(t, saved)), len(t) - 1)
        playing = saved is None
        typed = "" if saved is None else str(saved)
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
            view = cv2.copyMakeBorder(frame, 0, 105, 0, 0, cv2.BORDER_CONSTANT)
            for row, text in enumerate(
                [
                    f"{number}  {video.parent.name[-30:]}   {t[i]:.3f} / {t[-1]:.3f} s",
                    f"End (s): {typed or f'{end:.3f}'}"
                    + ("" if valid else "   outside recording"),
                    "Space play/pause   A/D frame   J/L -/+1s   Backspace erase",
                    "Type seconds or use current frame   Enter save   S skip   Q quit",
                ]
            ):
                cv2.putText(
                    view,
                    text,
                    (8, frame.shape[0] + 22 + 24 * row),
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
            if key in (10, 13) and valid:
                return float(end)
            if key == 32:
                playing = not playing
                if playing and i == len(t) - 1:
                    i = 0
                typed = ""
            elif key in (8, 127):
                playing, typed = False, typed[:-1]
            elif chr(key) in "0123456789.":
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--review", action="store_true", help="Include saved episodes")
    args = parser.parse_args()
    root = args.dataset
    videos = sorted(root.rglob(FRONT))
    if not videos:
        raise FileNotFoundError(f"No {FRONT} in {root}")
    path = root / END_TIMES
    times = load_end_times(root) if path.exists() else {}
    for n, video in enumerate(videos, 1):
        episode = str(video.parent.relative_to(root))
        if episode in times and not args.review:
            continue
        print(f"[{n}/{len(videos)}] {episode}", flush=True)
        end = annotate(video, f"{n}/{len(videos)}", times.get(episode))
        if end == "quit":
            break
        if end is not None:
            times[episode] = end
            tmp = path.with_suffix(".csv.tmp")
            with tmp.open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["episode", "end_s"])
                writer.writerows(times.items())
            tmp.replace(path)
            print(f"Saved {end:.3f} s to {path}")


if __name__ == "__main__":
    try:
        main()
    finally:
        cv2.destroyAllWindows()
