"""Evaluate ENV1 box rotation using black box edges in the front view."""

from itertools import pairwise

import cv2
import numpy as np
from BoxEdgeTPR import RAYS, plane, project_edges, run_env

HALF = np.array([0.19, 0.14])
MAX_GAP = 0.45


def candidates(frame):
    # Suppress the red/green mat and keep the dark box, including reflections.
    roi = frame[:355, 70:570]
    _, green, red = cv2.split(roi)
    mask = cv2.inRange(roi, (0, 0, 0), (85, 85, 85))
    mask[cv2.subtract(green, red) > 5] = 0
    mask[cv2.subtract(red, green) > 14] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    lines = cv2.createLineSegmentDetector().detect(
        cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    )[0]
    if lines is None:
        return np.empty((0, 4))
    lines = lines.reshape(-1, 2, 2) + [70, 0]
    edges = plane(lines.reshape(-1, 2)).reshape(-1, 2, 2)
    diff = edges[:, 1] - edges[:, 0]
    length = np.linalg.norm(diff, axis=1)
    valid = (length > 0.105) & (length < 0.43)
    if not valid.any():
        return np.empty((0, 4))
    edges, diff, length = edges[valid], diff[valid], length[valid]
    # The box measures about 230 x 170 px in the rectified front view.
    # Test each segment as either a long or short edge, on either side.
    u = diff / length[:, None]
    v = np.column_stack((-u[:, 1], u[:, 0]))
    half = HALF
    candidates = []
    for a, b, size in [(u, v, half), (v, u, half[::-1])]:
        for sign in (-1, 1):
            for shift in (-1, 0, 1):
                center = edges.mean(1) + sign * size[1] * v
                center += shift * (size[0] - length[:, None] / 2) * u
                candidates.append(np.stack([center, a * half[0], b * half[1]], axis=1))
    boxes = np.concatenate(candidates)
    # Reward dark interiors and contrast along the four sides.
    t = np.linspace(-0.9, 0.9, 12)
    border = np.vstack(
        [np.column_stack((t, np.ones_like(t))), np.column_stack((np.ones_like(t), t))]
    )
    border = np.vstack([border, -border])

    def sample(scale):
        xy = boxes[:, :1] + (border * scale) @ boxes[:, 1:]
        rays = (
            np.dstack([xy[:, :, ::-1], np.ones(xy.shape[:2])]) @ np.linalg.inv(RAYS).T
        )
        uv = rays[:, :, :2] / rays[:, :, 2:] - [70, 0]
        return (
            cv2.remap(mask, uv.astype(np.float32), None, cv2.INTER_LINEAR).mean(1) / 255
        )

    inside = sample(0.88)
    scores = inside + 0.5 * sample(0.5) - 0.45 * sample(1.13)
    # Prefer a rectangle supported by several independently detected edges.
    axes = boxes[:, 1:] / half[:, None]
    local = (edges[None] - boxes[:, None, None, 0]) @ axes[:, None].transpose(
        0, 1, 3, 2
    )
    residual = np.abs(np.abs(local.mean(axis=2)) - half)
    parallel = np.abs(local[:, :, 1] - local[:, :, 0]) < length[None, :, None] * 0.09
    nearby = (np.abs(local) < half + 0.03).all(axis=(2, 3))
    supported = nearby & ((residual < 0.018) & parallel).any(axis=2)
    scores += 0.95 * (supported @ length)
    angles = (np.degrees(np.arctan2(boxes[:, 1, 1], boxes[:, 1, 0])) + 45) % 180 - 45
    keep = np.argsort(scores)[-64:]
    keep = keep[scores[keep] >= 0.45]
    return np.column_stack((boxes[keep, 0], angles[keep], scores[keep]))


def select_path(t, observations):
    """Find the best sequence of rectangles, allowing short occlusions."""
    poses = np.full((len(t), 3), np.nan)
    history = []
    for i, cur in enumerate(observations):
        if not len(cur):
            continue
        best = np.full(len(cur), -np.inf)
        parent = np.zeros((len(cur), 2), int)
        if not history:
            best[:] = 0
        for j in range(len(history) - 1, -1, -1):
            k, prev, total, _ = history[j]
            dt = t[i] - t[k]
            if j < len(history) - 1 and dt > MAX_GAP:
                break
            # Penalize squared speed integrated over time. Convert yaw to
            # displacement at a radius of about half the box width.
            dx = cur[:, None, :2] - prev[None, :, :2]
            da = (cur[:, None, 2] - prev[None, :, 2] + 90) % 180 - 90
            cost = (np.sum(dx**2, axis=2) + (np.deg2rad(da) * HALF.mean()) ** 2) / max(
                dt, 1 / 30
            )
            score = total - 25 * cost - 0.45 * (i - k - 1)
            s = score.max(axis=1)
            mask = s > best
            best[mask] = s[mask]
            parent[mask, 0] = j
            parent[mask, 1] = score.argmax(axis=1)[mask]
        # Normalize per frame so skipping an outlier has a fixed cost.
        history.append((i, cur, best + cur[:, 3] - cur[:, 3].max(), parent))
    if not history:
        return poses
    j = len(history) - 1
    idx = history[j][2].argmax()
    while True:
        i, cur, _, parent = history[j]
        poses[i] = cur[idx, :3]
        if j == 0:
            break
        j, idx = parent[idx]
    # Never extrapolate: a missing final pose still requires human review.
    valid = np.flatnonzero(np.isfinite(poses[:, 2]))
    poses[valid, 2] = np.unwrap(poses[valid, 2], period=180)
    for a, b in pairwise(valid):
        if b - a > 1 and t[b] - t[a] <= MAX_GAP:
            ratio = (t[a + 1 : b] - t[a]) / (t[b] - t[a])
            poses[a + 1 : b] = poses[a] + ratio[:, None] * (poses[b] - poses[a])
    # Reduce sub-frame jitter without delaying the trajectory or changing
    # the measured endpoints. Leave gaps and irregularly spaced samples alone.
    mid = poses[1:-1]
    dt = np.diff(t)
    valid = (
        (np.maximum(dt[:-1], dt[1:]) < 0.12)
        & np.isfinite(poses[:-2, 0])
        & np.isfinite(poses[2:, 0])
    )
    frac = dt[:-1] / (dt[:-1] + dt[1:])
    predicted = poses[:-2] + frac[:, None] * (poses[2:] - poses[:-2])
    mid[valid] = (mid[valid] + predicted[valid]) / 2
    poses[:, 2] = (poses[:, 2] + 45) % 180 - 45
    return poses


def rectangle(pose):
    x, y, angle = pose
    if not np.isfinite(angle):
        return []
    c, s = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
    corners = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]]) * HALF
    return project_edges(corners @ np.array([[c, s], [-s, c]]) + [x, y])


class Env1Estimator:
    def __call__(self, frame, previous=np.nan):
        boxes = candidates(frame)
        if not len(boxes):
            return None, []
        scores = boxes[:, 3]
        if np.isfinite(previous):
            delta = np.abs((boxes[:, 2] - previous + 90) % 180 - 90)
            scores = scores - 0.1 * np.minimum(delta / 45, 1)
            if (delta < 30).any():
                scores[delta >= 30] = -np.inf
        pose = boxes[scores.argmax(), :3]
        return float(pose[2]), rectangle(pose)

    def track(self, frames, t):
        poses = select_path(t, map(candidates, frames))
        return poses[:, 2], [rectangle(pose) for pose in poses]


estimate = Env1Estimator()


if __name__ == "__main__":
    run_env(1, estimate, __doc__)
