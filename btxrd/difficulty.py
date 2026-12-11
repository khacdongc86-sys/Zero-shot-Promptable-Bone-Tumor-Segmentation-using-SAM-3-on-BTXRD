"""Per-lesion difficulty descriptors used for failure analysis.

1. Size          : relative area (% of image) and equivalent diameter (px).
2. Boundary blur : (a) Fisher contrast between an inner and an outer ring
                   around the GT contour, (b) mean Sobel gradient magnitude on
                   the GT contour normalised by the image std.
                   Low values = ill-defined ("blurry") margin.
3. Cortex proximity (heuristic, no bone annotation in BTXRD):
                   a bone mask is estimated in a ROI around the lesion
                   (Gaussian blur -> Otsu -> morphology -> hole filling,
                   connected component touching the lesion). The cortex is
                   approximated by the outer boundary of that bone mask.
                   We report
                     * cortex_frac : fraction of the lesion contour lying
                                     within ``band`` px of the cortex line
                     * outside_frac: fraction of lesion area outside the
                                     estimated bone (exophytic lesions such
                                     as osteochondroma)
                   A lesion is ``juxtacortical`` if cortex_frac >= 0.25 or
                   outside_frac >= 0.20. Thresholds are configurable and the
                   label should be spot-checked manually (see
                   scripts/manual_review_template.py).
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage as ndi


def size_features(mask: np.ndarray) -> dict:
    a = int(mask.sum())
    h, w = mask.shape
    return {"area_px": a, "rel_area_pct": 100.0 * a / (h * w),
            "eq_diam_px": float(2 * np.sqrt(a / np.pi))}


def boundary_features(gray: np.ndarray, mask: np.ndarray, img_std: float | None = None) -> dict:
    m = mask.astype(bool)
    eq_d = 2 * np.sqrt(m.sum() / np.pi)
    r = int(max(3, round(0.08 * eq_d)))
    inner = m & ~ndi.binary_erosion(m, iterations=r)
    outer = ndi.binary_dilation(m, iterations=r) & ~m
    g = gray.astype(np.float32)
    mi, mo = g[inner].mean() if inner.any() else 0, g[outer].mean() if outer.any() else 0
    si, so = g[inner].std() if inner.any() else 1, g[outer].std() if outer.any() else 1
    fisher = abs(mi - mo) / np.sqrt((si ** 2 + so ** 2) / 2 + 1e-6)
    gs = cv2.GaussianBlur(g, (0, 0), 1.5)
    gx = cv2.Sobel(gs, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gs, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    contour = m & ~ndi.binary_erosion(m)
    std = img_std if img_std is not None else g.std()
    grad = float(mag[contour].mean() / (std + 1e-6)) if contour.any() else 0.0
    return {"edge_contrast": float(fisher), "edge_gradient": grad,
            "inner_mean": float(mi), "outer_mean": float(mo)}


def estimate_bone_mask(gray: np.ndarray, mask: np.ndarray, margin: float = 1.0) -> tuple[np.ndarray, tuple]:
    """Rough bone mask in a ROI around the lesion. Returns (roi_bone, roi_slice)."""
    h, w = gray.shape
    ys, xs = np.where(mask)
    bh, bw = ys.max() - ys.min() + 1, xs.max() - xs.min() + 1
    y0 = int(max(0, ys.min() - margin * bh)); y1 = int(min(h, ys.max() + 1 + margin * bh))
    x0 = int(max(0, xs.min() - margin * bw)); x1 = int(min(w, xs.max() + 1 + margin * bw))
    roi = gray[y0:y1, x0:x1]
    blur = cv2.GaussianBlur(roi, (0, 0), 2.0)
    _, th = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bone = th > 0
    k = max(3, int(0.02 * max(roi.shape)) | 1)
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    bone = cv2.morphologyEx(bone.astype(np.uint8), cv2.MORPH_CLOSE, se) > 0
    bone = cv2.morphologyEx(bone.astype(np.uint8), cv2.MORPH_OPEN, se) > 0
    # lytic lesions appear dark inside bone -> include the lesion and fill holes
    lm = mask[y0:y1, x0:x1]
    bone = ndi.binary_fill_holes(bone | lm)
    lab, n = ndi.label(bone)
    if n > 1:
        ids = np.unique(lab[lm & (lab > 0)])
        bone = np.isin(lab, ids) if len(ids) else lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1)
    return bone, (slice(y0, y1), slice(x0, x1))


def cortex_features(gray: np.ndarray, mask: np.ndarray, band_frac: float = 0.05,
                    cortex_thr: float = 0.25, outside_thr: float = 0.20) -> dict:
    m = mask.astype(bool)
    bone, sl = estimate_bone_mask(gray, m)
    lm = m[sl]
    # bone estimated *without* the lesion to measure exophytic part
    bone_wo = bone & ~lm
    bone_wo_filled = ndi.binary_fill_holes(bone_wo)
    outside_frac = float((lm & ~bone_wo_filled).sum() / max(1, lm.sum()))
    cortex_line = bone & ~ndi.binary_erosion(bone)
    eq_d = 2 * np.sqrt(lm.sum() / np.pi)
    band = max(2.0, band_frac * max(eq_d, 20) + 2.0)
    dt = ndi.distance_transform_edt(~cortex_line)
    contour = lm & ~ndi.binary_erosion(lm)
    cortex_frac = float((dt[contour] <= band).mean()) if contour.any() else 0.0
    min_dist = float(dt[lm].min()) if lm.any() else np.nan
    return {"cortex_frac": cortex_frac, "outside_frac": outside_frac,
            "cortex_min_dist_px": min_dist,
            "juxtacortical": int(cortex_frac >= cortex_thr or outside_frac >= outside_thr)}


def all_features(gray: np.ndarray, mask: np.ndarray, max_side: int = 768) -> dict:
    """All descriptors. Size is measured at full resolution; boundary/cortex
    descriptors are computed on a ROI around the lesion (margin = 1x its bbox,
    the same ROI the cortex heuristic needs) down-scaled so its longer side is
    <= ``max_side`` px. This makes them ~10-50x faster on 2-3k px radiographs;
    both are relative measures (rings/bands scale with lesion size) so the
    down-scaling barely changes them. Small lesions are never down-scaled."""
    out = size_features(mask)
    h, w = gray.shape
    ys, xs = np.where(mask)
    bh, bw = ys.max() - ys.min() + 1, xs.max() - xs.min() + 1
    y0, y1 = max(0, ys.min() - bh), min(h, ys.max() + 1 + bh)
    x0, x1 = max(0, xs.min() - bw), min(w, xs.max() + 1 + bw)
    g, m = gray[y0:y1, x0:x1], mask[y0:y1, x0:x1].astype(bool)
    s = min(1.0, max_side / max(g.shape))
    if s < 1.0:
        size = (max(1, int(round(g.shape[1] * s))), max(1, int(round(g.shape[0] * s))))
        g = cv2.resize(g, size, interpolation=cv2.INTER_AREA)
        m = cv2.resize(m.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
        if not m.any():
            m = cv2.resize(mask[y0:y1, x0:x1].astype(np.uint8), size, interpolation=cv2.INTER_LINEAR) > 0
    out.update(boundary_features(g, m, img_std=float(gray.std())))
    out.update(cortex_features(g, m))
    out["feat_scale"] = s
    return out
