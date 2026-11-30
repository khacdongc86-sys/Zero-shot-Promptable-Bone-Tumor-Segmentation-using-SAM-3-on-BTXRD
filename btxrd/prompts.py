"""Prompt generation from ground-truth masks (simulated user interaction).

Point prompts
  * ``center``  : the interior-most pixel (argmax of the distance transform),
                  guaranteed to lie inside the lesion even for concave shapes.
  * ``random``  : a uniformly random pixel inside the lesion (seeded) -
                  simulates a less careful click.
  * k > 1       : extra positives by farthest-point sampling over the
                  lesion "core" (distance >= 30 % of max).
  * negatives   : sampled in a ring just outside the lesion (seeded).

Box prompts
  * tight bbox of each instance, optionally expanded by ``expand`` (fraction
    of w/h on every side) and/or randomly shifted by ``jitter`` (fraction of
    w/h), clipped to the image - simulates an imprecise detector/annotator.

Text prompts are fixed strings (see configs).
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi


def instance_masks(inst_map: np.ndarray) -> list[np.ndarray]:
    ids = [i for i in np.unique(inst_map) if i != 0]
    return [inst_map == i for i in ids]


def tight_box(mask: np.ndarray) -> np.ndarray:
    ys, xs = np.where(mask)
    return np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], dtype=np.float32)


def perturb_box(box: np.ndarray, shape: tuple[int, int], expand: float = 0.0,
                jitter: float = 0.0, rng: np.random.Generator | None = None) -> np.ndarray:
    h, w = shape
    x0, y0, x1, y1 = box.astype(np.float64)
    bw, bh = x1 - x0, y1 - y0
    x0, x1 = x0 - expand * bw, x1 + expand * bw
    y0, y1 = y0 - expand * bh, y1 + expand * bh
    if jitter > 0:
        rng = rng or np.random.default_rng(0)
        dx0, dx1 = rng.uniform(-jitter, jitter, 2) * bw
        dy0, dy1 = rng.uniform(-jitter, jitter, 2) * bh
        x0, x1, y0, y1 = x0 + dx0, x1 + dx1, y0 + dy0, y1 + dy1
    x0, x1 = np.clip([min(x0, x1), max(x0, x1)], 0, w)
    y0, y1 = np.clip([min(y0, y1), max(y0, y1)], 0, h)
    if x1 - x0 < 2:
        x1 = min(w, x0 + 2)
    if y1 - y0 < 2:
        y1 = min(h, y0 + 2)
    return np.array([x0, y0, x1, y1], dtype=np.float32)


def _farthest(cands: np.ndarray, chosen: list[np.ndarray], k: int) -> list[np.ndarray]:
    chosen = list(chosen)
    if len(cands) == 0:
        return chosen
    d = np.full(len(cands), np.inf)
    for c in chosen:
        d = np.minimum(d, np.hypot(*(cands - c).T))
    while len(chosen) < k:
        i = int(np.argmax(d))
        if not np.isfinite(d[i]) and chosen:
            break
        chosen.append(cands[i])
        d = np.minimum(d, np.hypot(*(cands - cands[i]).T))
    return chosen


def point_prompts(mask: np.ndarray, n_pos: int = 1, n_neg: int = 0, strategy: str = "center",
                  rng: np.random.Generator | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Return (points (k,2) as x,y float, labels (k,) int 1/0)."""
    rng = rng or np.random.default_rng(0)
    m = mask.astype(bool)
    dt = ndi.distance_transform_edt(m)
    if strategy == "center":
        y, x = np.unravel_index(int(np.argmax(dt)), dt.shape)
        first = np.array([x, y], dtype=np.float64)
    elif strategy == "random":
        ys, xs = np.where(m)
        i = int(rng.integers(len(xs)))
        first = np.array([xs[i], ys[i]], dtype=np.float64)
    else:
        raise ValueError(strategy)
    pos = [first]
    if n_pos > 1:
        core = dt >= 0.3 * dt.max()
        ys, xs = np.where(core)
        cands = np.stack([xs, ys], 1).astype(np.float64)
        if len(cands) > 5000:
            cands = cands[rng.choice(len(cands), 5000, replace=False)]
        pos = _farthest(cands, pos, n_pos)
    neg = []
    if n_neg > 0:
        r = max(3, int(round(0.15 * np.sqrt(m.sum() / np.pi))))
        ring = ndi.binary_dilation(m, iterations=r) & ~ndi.binary_dilation(m, iterations=max(1, r // 3))
        ys, xs = np.where(ring)
        if len(xs):
            idx = rng.choice(len(xs), size=min(n_neg, len(xs)), replace=False)
            neg = [np.array([xs[i], ys[i]], dtype=np.float64) for i in idx]
    pts = np.array(pos + neg, dtype=np.float32)
    labels = np.array([1] * len(pos) + [0] * len(neg), dtype=np.int64)
    return pts, labels
