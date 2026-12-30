"""Evaluate ENV2 box rotation using yellow tape edges in the front view."""

import cv2
import numpy as np
from BoxEdgeTPR import plane, project_edges, run_env


def estimate(frame, previous=np.nan):
    # The yellow tape runs along the long axis of the ENV2 box.
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (16, 70, 140), (35, 255, 255))
    min_area = 800
    mask[320:] = 0
    mask[:, :75] = mask[:, 565:] = 0
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, []
    top = max(contours, key=cv2.contourArea)
    if cv2.contourArea(top) < min_area:
        return None, []
    points = plane(top.reshape(-1, 2)).astype(np.float32)
    rect = cv2.minAreaRect(points)
    _, (w, h), angle = rect
    if min(w, h) <= 0:
        return None, []
    coarse = (angle + (90 if h > w else 0) + 45) % 180 - 45
    return coarse, project_edges(cv2.boxPoints(rect))


if __name__ == "__main__":
    run_env(2, estimate, __doc__)
