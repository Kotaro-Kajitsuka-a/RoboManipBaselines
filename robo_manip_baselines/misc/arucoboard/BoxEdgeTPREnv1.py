"""Evaluate ENV1 box rotation using black box edges in the front view."""

import cv2
import numpy as np
from BoxEdgeTPR import RAYS, plane, project_edges, run_env

JUMP_DEG = 30.0


def estimate(frame, previous=np.nan):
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
        return None, []
    lines = lines.reshape(-1, 2, 2) + [70, 0]
    edges = plane(lines.reshape(-1, 2)).reshape(-1, 2, 2)
    diff = edges[:, 1] - edges[:, 0]
    length = np.linalg.norm(diff, axis=1)
    valid = (length > 0.105) & (length < 0.43)
    if not valid.any():
        return None, []
    edges, diff, length = edges[valid], diff[valid], length[valid]
    # The box measures about 230 x 170 px in the rectified front view.
    # Test each segment as either a long or short edge, on either side.
    u = diff / length[:, None]
    v = np.column_stack((-u[:, 1], u[:, 0]))
    half = np.array([0.19, 0.14])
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
    # During partial occlusion, prefer the same axis as the preceding frame.
    angles = (np.degrees(np.arctan2(boxes[:, 1, 1], boxes[:, 1, 0])) + 45) % 180 - 45
    if np.isfinite(previous):
        delta = (angles - previous + 90) % 180 - 90
        scores -= 0.1 * np.minimum(np.abs(delta) / 45, 1)
    best = scores.argmax()
    if scores[best] < 0.45:
        return None, []
    if np.isfinite(previous) and abs(delta[best]) >= JUMP_DEG:
        # Each observed segment was fitted as both a long and a short side.
        # Re-select the whole rectangle so its overlay follows the corrected yaw.
        consistent = np.abs(delta) < JUMP_DEG
        if abs(delta[best]) > 90 - JUMP_DEG:
            # A quarter turn between frames indicates a long/short side swap.
            swap_error = np.abs((angles - angles[best]) % 180 - 90)
            consistent &= swap_error < 5
        if consistent.any():
            best = np.where(consistent, scores, -np.inf).argmax()
    center, a, b = boxes[best]
    angle = float(angles[best])
    corners = np.array([center + a + b, center - a + b, center - a - b, center + a - b])
    return angle, project_edges(corners)


if __name__ == "__main__":
    run_env(1, estimate, __doc__)
