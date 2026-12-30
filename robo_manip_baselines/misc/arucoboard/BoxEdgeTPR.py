"""Score front-camera box rotation from detected edges using only OpenCV."""

import argparse
import base64
import csv
from html import escape
from pathlib import Path

import cv2
import h5py
import numpy as np
from BoxTopPose import BASE, K
from BoxTPR import (
    CLEAN,
    FRONT,
    T_MAX_SECONDS,
    print_summary,
    save_video,
    score,
    summarize,
)

RAYS = BASE[:3, :3] @ np.linalg.inv(K)
OUT = Path("outputs_to_user")
END_TIMES = "box_end_times.csv"


def load_end_times(root):
    path = root / END_TIMES
    times = {}
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != ["episode", "end_s"]:
            raise ValueError(f"Expected episode,end_s in {path}")
        for row in reader:
            episode = row["episode"]
            try:
                end = float(row["end_s"])
            except (ValueError, TypeError) as exc:
                raise ValueError(f"Invalid time at {path}:{reader.line_num}") from exc
            if not episode or episode in times or not np.isfinite(end) or end <= 0:
                raise ValueError(
                    f"Invalid or duplicate entry at {path}:{reader.line_num}"
                )
            times[episode] = end
    return times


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


def evaluate(video, estimator=estimate, write_video=True, end_s=None):
    t = read_timestamps(video)
    if end_s is not None and not 0 < end_s <= t[-1]:
        raise ValueError(f"End {end_s}s outside recording (0, {t[-1]}]s: {video}")
    end = min(t[-1] if end_s is None else end_s, T_MAX_SECONDS)
    j = int(np.searchsorted(t, end))
    angles = np.full(len(t), np.nan)
    lines = []
    cap = cv2.VideoCapture(str(video))
    try:
        for i in range(len(t)):
            ok, frame = cap.read()
            if not ok:
                raise ValueError(f"Missing frame {i}: {video}")
            if frame.shape[:2] != (480, 640):
                raise ValueError(f"Expected 640x480 front RGB: {video}")
            angles[i], edges = estimator(frame, previous=angles[i - 1] if i else np.nan)
            lines.append(edges)
            if i == j:
                decision = frame
        if cap.read()[0]:
            raise ValueError(f"Extra frames: {video}")
    finally:
        cap.release()
    if t[j] != end and abs(angles[j] - angles[j - 1]) > 90:
        raise ValueError(f"Ambiguous angle at decision time: {video}")
    try:
        result = score(t, angles, end_s)
    except ValueError as exc:
        raise ValueError(f"{video}: {exc}") from exc
    if write_video:
        save_video(video, t, lines, angles, None, result)
    for line in lines[j]:
        cv2.line(decision, *np.rint(line).astype(int), (255, 233, 30), 2, cv2.LINE_AA)
    return dict(**result, edges=len(lines[j])), decision


def evaluation_times(root, videos, args):
    if args.no_manual_end or not (root / END_TIMES).exists():
        return {}
    times = load_end_times(root)
    episodes = {str(v.parent.relative_to(root)) for v in videos}
    if times.keys() - episodes:
        raise ValueError(f"Unmatched episodes in {root / END_TIMES}")
    print(f"Manual end: {len(times)}, recording end: {len(videos) - len(times)}")
    return times


def evaluate_env(root, videos, estimator, write_video, times):
    rows = []
    groups = {}
    for video in videos:
        episode = video.parent.relative_to(root)
        result, _ = evaluate(video, estimator, write_video, times.get(str(episode)))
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
        help=f"Ignore {END_TIMES} and use recording end for all episodes",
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
        times = evaluation_times(root, videos, args)
        evaluate_env(root, videos, estimator, not args.no_video, times)


def main():
    args = parse_args(__doc__)
    human = CLEAN.parent / "HumanDemoBoxRotation"
    if not human.exists():
        human = Path("../RoboManipBaselines") / human
    datasets = args.datasets or [CLEAN, human]
    cv2.setNumThreads(1)
    OUT.mkdir(exist_ok=True)
    previous = OUT / "box_tpr_episodes.csv"
    yolo = {}
    if previous.exists():
        with previous.open() as f:
            yolo = {(r["dataset"], r["episode"]): r for r in csv.DictReader(f)}
    rows, cards, summaries, stats_rows = [], [], [], []
    for root in datasets:
        videos = sorted(root.rglob(FRONT))
        if not videos:
            raise FileNotFoundError(f"No {FRONT} in {root}. Extract the dataset first.")
        parts = {part.lower() for part in root.parts}
        env = next((n for n in (1, 2) if f"humandemoboxrotationenv{n}" in parts), None)
        times = evaluation_times(root, videos, args)
        if env is not None:
            evaluate_env(root, videos, env_estimator(env), not args.no_video, times)
            continue
        group = []
        for i, video in enumerate(videos):
            episode = str(video.parent.relative_to(root))
            result, frame = evaluate(
                video, write_video=not args.no_video, end_s=times.get(episode)
            )
            ref = yolo.get((root.name, episode), {})
            group.append(result)
            rows.append(
                dict(
                    dataset=root.name,
                    episode=episode,
                    **result,
                    yolo_deg=ref.get("final_deg"),
                    marker_deg=ref.get("marker_deg"),
                )
            )
            if result["success"] and ref.get("success", "1") == "1":
                continue
            name = (
                "H"
                if root.name == human.name
                else "RL"
                if root.name == CLEAN.name
                else escape(root.name) + " "
            )
            caption = f"{name}{i:02}　境界線 {result['final_deg']:.2f}°"
            if ref:
                caption += f"　YOLO {float(ref['final_deg']):.2f}°"
                if ref["marker_deg"]:
                    caption += f"　ArUco {float(ref['marker_deg']):.2f}°"
            img = base64.b64encode(cv2.imencode(".jpg", frame)[1]).decode()
            status = "範囲内" if result["success"] else "範囲外"
            cards.append(
                f'<article><b>{caption}</b>　{status}<img src="data:image/jpeg;base64,{img}"><small>{escape(episode)}</small></article>'
            )
        if not group:
            raise FileNotFoundError(root)
        stats = summarize(root.name, group)
        stats_rows.append(stats)
        print_summary(root.name, stats)
        summaries.append(
            f"{escape(root.name)}　{stats['success_count']}/{len(group)}　ATR {stats['atr']:.2f} 秒　TPR {stats['tpr']:.5f}"
        )
    if not rows:
        return
    for filename, records in (
        ("box_edges.csv", rows),
        ("box_edges_summary.csv", stats_rows),
    ):
        with (OUT / filename).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=records[0].keys())
            writer.writeheader()
            writer.writerows(records)
    page = """<!doctype html><html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>境界線による終了判定</title><style>body{max-width:1160px;margin:auto;padding:24px;background:#f4f6f4;color:#163732;font:15px/1.8 system-ui}
    main{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,480px),1fr));gap:14px}article{padding:16px;background:white;border-radius:12px}
    img{display:block;width:100%;margin:8px 0}small{overflow-wrap:anywhere;color:#516863}</style><h1>箱の境界線から終了角を測る</h1>
    <p>水色は自動検出した辺。境界線またはYOLOで85〜95°の範囲外だった試行のみ表示。人手デモには角度の真値がなく、上塗り画像の生成にはマーカーを使用している。</p>"""
    (OUT / "box_edges.html").write_text(
        page
        + "<p>"
        + "<br>".join(summaries)
        + "</p><main>"
        + "".join(cards)
        + "</main></html>"
    )


if __name__ == "__main__":
    main()
