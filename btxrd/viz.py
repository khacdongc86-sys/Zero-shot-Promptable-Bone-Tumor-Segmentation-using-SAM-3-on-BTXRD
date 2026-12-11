"""Drawing helpers shared by the demo app and the demo figure."""
from __future__ import annotations

import cv2
import numpy as np

GREEN = (40, 200, 60)      # ground truth contour
RED = (230, 40, 40)        # prediction
YELLOW = (255, 200, 0)     # prompts
CYAN = (0, 190, 255)       # negative points


def crop_window(masks: list[np.ndarray], shape: tuple[int, int], pad: float = 0.6):
    """Square-ish window around the union of masks (y0, y1, x0, x1)."""
    h, w = shape
    m = np.zeros(shape, bool)
    for x in masks:
        if x is not None:
            m |= x
    if not m.any():
        return 0, h, 0, w
    ys, xs = np.where(m)
    s = max(ys.max() - ys.min(), xs.max() - xs.min()) + 1
    cy, cx = (ys.max() + ys.min()) // 2, (xs.max() + xs.min()) // 2
    half = int(s * (0.5 + pad)) + 16
    return max(0, cy - half), min(h, cy + half), max(0, cx - half), min(w, cx + half)


def overlay(gray: np.ndarray, gt: np.ndarray | None = None, pred: np.ndarray | None = None,
            points=None, labels=None, boxes=None, window=None, max_side: int = 1024) -> np.ndarray:
    """RGB uint8 picture: prediction filled red (40 %), GT contour green, prompts yellow.

    ``points`` is a list of (x, y) in full-image pixels, ``labels`` 1/0, ``boxes``
    a list of x0,y0,x1,y1. ``window`` = (y0, y1, x0, x1) crops before drawing.
    """
    y0, y1, x0, x1 = window or (0, gray.shape[0], 0, gray.shape[1])
    g = gray[y0:y1, x0:x1]
    s = min(1.0, max_side / max(g.shape))
    size = (max(1, int(round(g.shape[1] * s))), max(1, int(round(g.shape[0] * s))))
    rgb = cv2.cvtColor(cv2.resize(g, size, interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2RGB)
    th = max(2, int(round(max(size) / 300)))

    def fit(m):
        return cv2.resize(m[y0:y1, x0:x1].astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0

    if pred is not None and pred.any():
        pm = fit(pred)
        rgb[pm] = (0.6 * rgb[pm] + 0.4 * np.array(RED)).astype(np.uint8)
        cs, _ = cv2.findContours(pm.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(rgb, cs, -1, RED, th)
    if gt is not None and gt.any():
        cs, _ = cv2.findContours(fit(gt).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(rgb, cs, -1, GREEN, th)
    for b in boxes or []:
        p0 = (int((b[0] - x0) * s), int((b[1] - y0) * s))
        p1 = (int((b[2] - x0) * s), int((b[3] - y0) * s))
        cv2.rectangle(rgb, p0, p1, YELLOW, th)
    labels = labels if labels is not None else [1] * len(points or [])
    for (x, y), l in zip(points or [], labels):
        c = (int((x - x0) * s), int((y - y0) * s))
        cv2.drawMarker(rgb, c, (0, 0, 0), cv2.MARKER_STAR if l == 1 else cv2.MARKER_TILTED_CROSS,
                       6 * th + 4, th + 2)
        cv2.drawMarker(rgb, c, YELLOW if l == 1 else CYAN,
                       cv2.MARKER_STAR if l == 1 else cv2.MARKER_TILTED_CROSS, 6 * th, th)
    return rgb
