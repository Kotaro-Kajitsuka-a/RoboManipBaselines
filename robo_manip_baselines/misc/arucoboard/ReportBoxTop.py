"""Build a portable HTML review of held-out and marker-free front videos."""

import argparse
import base64
import csv
import json
from pathlib import Path

import cv2
import h5py
import numpy as np
from BoxTopPose import BASE, CLEAN, FRONT, ROOT, WEIGHTS, K, pose, predict

OUT = Path("outputs_to_user")
EVAL = ROOT / "evaluation"


def mask_angle(path):
    # Compare only to the final available silhouette. No mask is fed to YOLO.
    with np.load(path) as data:
        mask = data["mask"][-1].astype(np.uint8)
        j = (len(data["mask"]) - 1) * int(data["skip"])
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return j, np.nan
    contour = max(contours, key=cv2.contourArea).reshape(-1, 2)
    # Perspective rectification up to a common scale for points on the tabletop.
    pixels = (contour + 0.5) * [640 / mask.shape[1], 480 / mask.shape[0]] - 0.5
    rays = np.c_[pixels, np.ones(len(pixels))] @ (BASE[:3, :3] @ np.linalg.inv(K)).T
    plane = rays[:, [1, 0]] / rays[:, 2:3]
    _, (w, h), angle = cv2.minAreaRect(plane.astype(np.float32))
    return j, (angle + (90 if h > w else 0) + 45) % 180 - 45


def videos(human):
    with (ROOT / "episodes.csv").open() as fp:
        for row in csv.DictReader(fp):
            if row["split"] == "test":
                yield f"T{int(row['id']):02}", CLEAN / row["path"]
    for i, path in enumerate(sorted(human.rglob(FRONT))):
        yield f"H{i:02}", path


def evaluate(human):
    from ultralytics import YOLO

    cv2.setNumThreads(1)
    EVAL.mkdir(exist_ok=True)
    model = YOLO(str(WEIGHTS))
    for name, path in videos(human):
        points, scores, poses = predict(model, path)
        with h5py.File(path.parent / "main.rmb.hdf5") as f:
            times = f["time"][:].ravel()
        assert len(times) == len(poses)
        ref = np.full_like(points, np.nan)
        reference = np.full_like(poses, np.nan)
        if name.startswith("T"):
            ref = np.load(ROOT / f"teacher_{name[1:]}.npy")
            reference = np.array([pose(q) for q in ref])
        else:
            j, angle = mask_angle(path.parent / "front_box_mask.npz")
            reference[j, 3] = angle
        np.savez_compressed(
            EVAL / f"{name}.npz",
            path=str(path),
            t=times - times[0],
            points=points,
            scores=scores,
            poses=poses,
            ref=ref,
            reference=reference,
        )
        print(
            name,
            len(points),
            np.isfinite(poses[:, 3]).sum(),
            round(poses[-1, 3], 2),
            round(reference[np.isfinite(reference[:, 3]), 3][-1], 2),
            flush=True,
        )


def difference(a, b):
    return abs((a - b + 90) % 180 - 90)


def label(a):
    if not np.isfinite(a):
        return "欠測"
    return "成功" if 85 <= a <= 95 else "範囲外"


def snapshot(frame, predicted, reference):
    for corners, color, width in (
        (reference, (255, 195, 66), 3),
        (predicted, (73, 241, 184), 2),
    ):
        if np.isfinite(corners).all():
            xy = np.rint(corners).astype(np.int32)
            cv2.polylines(frame, [xy], True, color, width, cv2.LINE_AA)
            for p in xy:
                cv2.circle(frame, p, 4, color, -1, cv2.LINE_AA)
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 84])
    assert ok
    return base64.b64encode(buf).decode()


def values(a):
    return [round(float(v), 2) if np.isfinite(v) else None for v in a]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "human",
        nargs="?",
        type=Path,
        help="Refresh predictions before reporting; omit to use cached results.",
    )
    args = parser.parse_args()
    if args.human is not None:
        evaluate(args.human)
    OUT.mkdir(exist_ok=True)
    rows, errors, centers, human_errors = [], [], [], []
    with (OUT / "box_top_pose.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "id",
                "video",
                "frame",
                "t_s",
                "confidence",
                "x_m",
                "y_m",
                "z_m",
                "yaw_deg",
                "reference_type",
                "reference_deg",
                "abs_error_deg",
                "center_error_px",
            ]
        )
        for file in sorted(EVAL.glob("*.npz"), reverse=True):
            d = dict(np.load(file))
            name = file.stem
            test = name.startswith("T")
            path = Path(str(d["path"]))
            flagged = path.with_name("failure_flag.csv").is_file()
            angle = d["poses"][:, 3]
            gt = d["reference"][:, 3]
            delta = difference(angle, gt)
            center = np.linalg.norm((d["points"] - d["ref"]).mean(axis=1), axis=1)
            j = len(gt) - 1 if test else np.flatnonzero(np.isfinite(gt))[-1]
            if test:
                errors.extend(delta[np.isfinite(delta)])
                centers.extend(center[np.isfinite(center)])
            else:
                human_errors.append(delta[j])
            for k, prediction in enumerate(d["poses"]):
                writer.writerow(
                    [
                        name,
                        str(path),
                        k,
                        round(d["t"][k], 4),
                        d["scores"][k],
                        *prediction,
                        "aruco" if test else "mask_proxy",
                        gt[k],
                        delta[k],
                        center[k],
                    ]
                )
            cap = cv2.VideoCapture(str(path))
            middle = int(np.nanargmax(delta)) if test else len(gt) // 2
            photos = []
            for idx in [0, middle, len(gt) - 1]:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ok, frame = cap.read()
                assert ok
                photos.append([idx, snapshot(frame, d["points"][idx], d["ref"][idx])])
            cap.release()
            rows.append(
                {
                    "id": name,
                    "path": str(path.parent.relative_to(path.parents[2])),
                    "test": test,
                    "est": values(angle),
                    "ref": values(gt),
                    "seconds": values(d["t"]),
                    "j": int(j),
                    "end": "失敗フラグ" if flagged else label(angle[-1]),
                    "target": "失敗フラグ" if flagged else label(gt[j]),
                    "error": values([delta[j]])[0],
                    "photos": photos,
                }
            )
    rows.sort(key=lambda x: (not x["test"], x["id"]))
    test = [r for r in rows if r["test"]]
    human = [r for r in rows if not r["test"]]
    assert len(test) == 9 and len(human) == 45
    matches = sum(r["end"] == r["target"] != "欠測" for r in test)
    finite = np.array(human_errors)
    print(
        "test",
        matches,
        len(errors),
        np.percentile(errors, [50, 95, 100]),
        "mae",
        np.mean(errors),
        "center",
        np.mean(centers),
        "human",
        np.nanpercentile(finite, [50, 95, 100]),
    )
    print(
        "mismatches",
        [
            (r["id"], r["est"][-1], r["ref"][r["j"]])
            for r in rows
            if r["end"] != r["target"]
        ],
    )

    def detection(group):
        return f"{sum(v is not None for r in group for v in r['est']):,} / {sum(len(r['est']) for r in group):,}"

    stats = {
        "hit": matches,
        "n": len(errors),
        "mae": round(np.mean(errors), 2),
        "p95": round(np.percentile(errors, 95), 2),
        "px": round(float(np.mean(centers)), 2),
        "med": round(np.nanmedian(finite), 2),
        "human": detection(human),
        "test": detection(test),
    }
    template = Path(__file__).with_name("BoxTopReport.html").read_text()
    report = template.replace("__DATA__", json.dumps(rows, allow_nan=False)).replace(
        "__STATS__", json.dumps(stats)
    )
    (OUT / "box_top_pose.html").write_text(report)


if __name__ == "__main__":
    main()
