"""Segmentation metrics: Dice, IoU, Precision, Recall, HD95.

Conventions (documented in the report):
  * GT empty & pred empty   -> Dice = IoU = P = R = 1, HD95 = 0
  * GT non-empty & pred empty -> Dice = IoU = P = R = 0,
                                 HD95 = image diagonal (worst-case penalty),
                                 flag ``empty_pred`` = 1
  * Pred non-empty & GT empty (normal images, text prompt only)
                               -> counted as false-positive image
HD95 follows the MONAI definition: max of the two directed 95th-percentile
surface distances, computed in pixels (BTXRD has no pixel spacing), and is
also reported normalised by the image diagonal (``hd95_norm``, in %).
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi


def _surface(mask: np.ndarray) -> np.ndarray:
    er = ndi.binary_erosion(mask, structure=np.ones((3, 3), bool), border_value=0)
    return mask & ~er


def hd95(pred: np.ndarray, gt: np.ndarray, percentile: float = 95.0) -> float:
    pred = pred.astype(bool)
    gt = gt.astype(bool)
    h, w = gt.shape
    diag = float(np.hypot(h, w))
    if not pred.any() and not gt.any():
        return 0.0
    if not pred.any() or not gt.any():
        return diag
    # crop to the union bbox (+1 px) -> exact distances, much faster
    ys, xs = np.where(pred | gt)
    y0, y1 = max(ys.min() - 1, 0), min(ys.max() + 2, h)
    x0, x1 = max(xs.min() - 1, 0), min(xs.max() + 2, w)
    p, g = pred[y0:y1, x0:x1], gt[y0:y1, x0:x1]
    sp, sg = _surface(p), _surface(g)
    dt_g = ndi.distance_transform_edt(~sg)
    dt_p = ndi.distance_transform_edt(~sp)
    d_pg = dt_g[sp]   # pred surface -> gt surface
    d_gp = dt_p[sg]   # gt surface -> pred surface
    return float(max(np.percentile(d_pg, percentile), np.percentile(d_gp, percentile)))


def seg_metrics(pred: np.ndarray, gt: np.ndarray) -> dict:
    pred = pred.astype(bool)
    gt = gt.astype(bool)
    tp = int(np.logical_and(pred, gt).sum())
    fp = int(np.logical_and(pred, ~gt).sum())
    fn = int(np.logical_and(~pred, gt).sum())
    h, w = gt.shape
    diag = float(np.hypot(h, w))
    if tp + fp + fn == 0:
        dice = iou = prec = rec = 1.0
    else:
        dice = 2 * tp / (2 * tp + fp + fn)
        iou = tp / (tp + fp + fn)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    hd = hd95(pred, gt)
    return {
        "dice": dice, "iou": iou, "precision": prec, "recall": rec,
        "hd95": hd, "hd95_norm": 100.0 * hd / diag,
        "empty_pred": int(not pred.any()), "pred_area": int(pred.sum()),
        "gt_area": int(gt.sum()), "tp": tp, "fp": fp, "fn": fn,
    }


METRIC_COLS = ["dice", "iou", "precision", "recall", "hd95", "hd95_norm"]
