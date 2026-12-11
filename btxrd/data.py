"""BTXRD loading utilities.

BTXRD (Yao et al., Scientific Data 2025) ships:
  * images/          radiographs (IMG000001.jpeg, ...)
  * Annotations/     one LabelMe-style JSON per *tumor* image; every tumor
                     instance has a polygon (mask) and/or a rectangle (bbox),
                     the label is the tumor subtype
  * dataset.xlsx     clinical info + one-hot global labels

The loader is written defensively (recursive search, flexible column names)
because the folder name inside the zip may differ between releases.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

# Subtype columns of dataset.xlsx (lower-cased). Used to build a single
# "subtype" string per image.
SUBTYPE_COLUMNS = [
    "osteochondroma",
    "multiple osteochondromas",
    "simple bone cyst",
    "giant cell tumor",
    "osteofibroma",
    "synovial osteochondroma",
    "other bt",
    "osteosarcoma",
    "other mt",
]
SITE_COLUMNS = ["upper limb", "lower limb", "pelvis"]
VIEW_COLUMNS = ["frontal", "lateral", "oblique"]


# --------------------------------------------------------------------------
# Locating files
# --------------------------------------------------------------------------
def find_dataset_dirs(root: str | Path) -> dict:
    """Find images dir, annotation dir and the xlsx file under ``root``."""
    root = Path(root)
    img_dir = ann_dir = xlsx = None
    for p in sorted(root.rglob("*")):
        if p.name.startswith(("._", "~$", "__MACOSX")) or "__MACOSX" in p.parts:
            continue
        name = p.name.lower()
        if p.is_dir() and img_dir is None and name in {"images", "image", "imgs"}:
            img_dir = p
        elif p.is_dir() and ann_dir is None and name in {"annotations", "annotation", "labels"}:
            ann_dir = p
        elif p.is_file() and xlsx is None and p.suffix.lower() in {".xlsx", ".xls", ".csv"} \
                and "dataset" in name:
            xlsx = p
    if img_dir is None:
        raise FileNotFoundError(f"Could not find an 'images' folder under {root}")
    if ann_dir is None:
        raise FileNotFoundError(f"Could not find an 'Annotations' folder under {root}")
    return {"images": img_dir, "annotations": ann_dir, "metadata": xlsx}


# --------------------------------------------------------------------------
# Annotation parsing
# --------------------------------------------------------------------------
@dataclass
class Instance:
    label: str
    polygon: np.ndarray | None = None   # (N, 2) float, x/y
    bbox: np.ndarray | None = None      # (4,) x0, y0, x1, y1


@dataclass
class Annotation:
    image_id: str
    height: int
    width: int
    instances: list[Instance] = field(default_factory=list)


def _rect_from_points(pts: np.ndarray) -> np.ndarray:
    x0, y0 = pts.min(0)
    x1, y1 = pts.max(0)
    return np.array([x0, y0, x1, y1], dtype=np.float32)


def _bbox_iou(a: np.ndarray, b: np.ndarray) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / ua) if ua > 0 else 0.0


def parse_labelme(json_path: str | Path, image_shape: tuple[int, int] | None = None) -> Annotation:
    """Parse one LabelMe JSON into polygon instances (+ matched rectangles).

    Each polygon becomes one instance. Rectangles are matched to the polygon
    whose bbox overlaps most; unmatched rectangles become box-only instances
    (they have no mask and are excluded from segmentation metrics).
    """
    json_path = Path(json_path)
    with open(json_path, "r", encoding="utf-8") as f:
        d = json.load(f)
    h = int(d.get("imageHeight") or (image_shape[0] if image_shape else 0))
    w = int(d.get("imageWidth") or (image_shape[1] if image_shape else 0))
    polys, rects = [], []
    for s in d.get("shapes", []):
        pts = np.asarray(s.get("points", []), dtype=np.float32)
        if pts.ndim != 2 or len(pts) == 0:
            continue
        stype = (s.get("shape_type") or "polygon").lower()
        label = str(s.get("label", "tumor")).strip()
        if stype == "rectangle":
            rects.append(Instance(label=label, bbox=_rect_from_points(pts)))
        elif stype in {"polygon", "linestrip"} and len(pts) >= 3:
            polys.append(Instance(label=label, polygon=pts, bbox=None))
    # match rectangles to polygons
    used = set()
    for inst in polys:
        pb = _rect_from_points(inst.polygon)
        best, best_iou = None, 0.1
        for j, r in enumerate(rects):
            if j in used:
                continue
            iou = _bbox_iou(pb, r.bbox)
            if iou > best_iou:
                best, best_iou = j, iou
        if best is not None:
            inst.bbox = rects[best].bbox
            used.add(best)
    box_only = [r for j, r in enumerate(rects) if j not in used]
    stem = json_path.stem
    return Annotation(image_id=stem, height=h, width=w, instances=polys + box_only)


def rasterize(ann: Annotation, height: int | None = None, width: int | None = None) -> np.ndarray:
    """Instance-id mask (uint16): 0 background, k = k-th polygon instance."""
    h = height or ann.height
    w = width or ann.width
    m = np.zeros((h, w), dtype=np.uint16)
    k = 0
    for inst in ann.instances:
        if inst.polygon is None:
            continue
        k += 1
        pts = np.round(inst.polygon).astype(np.int32).reshape(-1, 1, 2)
        cv2.fillPoly(m, [pts], color=int(k))
    return m


# --------------------------------------------------------------------------
# Image I/O
# --------------------------------------------------------------------------
def load_gray(path: str | Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise IOError(f"Cannot read {path}")
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if img.dtype != np.uint8:  # 16-bit radiographs -> 8-bit
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return img


def to_rgb(gray: np.ndarray, preproc: str = "none") -> np.ndarray:
    """Gray uint8 -> 3-channel uint8, with optional contrast preprocessing."""
    g = gray
    if preproc == "clahe":
        g = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    elif preproc == "equalize":
        g = cv2.equalizeHist(gray)
    elif preproc != "none":
        raise ValueError(f"unknown preproc {preproc}")
    return np.repeat(g[..., None], 3, axis=2)


# --------------------------------------------------------------------------
# Metadata
# --------------------------------------------------------------------------
def _norm_col(c: str) -> str:
    return re.sub(r"\s+", " ", str(c).strip().lower().replace("_", " "))


def load_metadata(path: str | Path | None) -> pd.DataFrame:
    if path is None:
        return pd.DataFrame(columns=["image_id"])
    path = Path(path)
    df = pd.read_csv(path) if path.suffix.lower() == ".csv" else pd.read_excel(path)
    df.columns = [_norm_col(c) for c in df.columns]
    id_col = next((c for c in df.columns if c in {"image id", "image", "image name", "id"}), df.columns[0])
    df = df.rename(columns={id_col: "image_id"})
    df["image_id"] = df["image_id"].astype(str).map(lambda s: Path(s).stem)

    def pick(row, cols):
        hits = [c for c in cols if c in row.index and _truthy(row[c])]
        return "|".join(hits) if hits else ""

    out = pd.DataFrame({"image_id": df["image_id"]})
    for c in ["center", "age", "gender", "tumor", "benign", "malignant"]:
        if c in df.columns:
            out[c] = df[c].values
    out["subtype"] = df.apply(lambda r: pick(r, SUBTYPE_COLUMNS), axis=1)
    out["site"] = df.apply(lambda r: pick(r, SITE_COLUMNS), axis=1)
    out["view"] = df.apply(lambda r: pick(r, VIEW_COLUMNS), axis=1)
    return out


def _truthy(v) -> bool:
    try:
        return float(v) > 0.5
    except (TypeError, ValueError):
        return str(v).strip().lower() in {"yes", "y", "true"}


def list_images(img_dir: Path) -> dict[str, Path]:
    return {p.stem: p for p in sorted(img_dir.iterdir())
            if p.suffix.lower() in IMG_EXTS and not p.name.startswith(".")}
