"""Create a tiny fake dataset with the BTXRD layout (for tests only).

Synthetic "radiographs": a bright bone shaft on dark soft tissue, with a
darker (lytic) ellipse inside the bone or a bump on the cortex.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


def make(root: Path, n_tumor: int = 24, n_normal: int = 8, seed: int = 0):
    rng = np.random.default_rng(seed)
    (root / "images").mkdir(parents=True, exist_ok=True)
    (root / "Annotations").mkdir(parents=True, exist_ok=True)
    meta = []
    for i in range(n_tumor + n_normal):
        iid = f"IMG{i + 1:06d}"
        h, w = int(rng.integers(500, 700)), int(rng.integers(400, 600))
        img = np.full((h, w), 40, np.float32)
        cx, bw = w // 2, int(w * 0.25)
        img[:, cx - bw // 2: cx + bw // 2] = 170
        img[:, cx - bw // 2: cx - bw // 2 + 12] = 220   # cortex
        img[:, cx + bw // 2 - 12: cx + bw // 2] = 220
        tumor = i < n_tumor
        row = {"image_id": f"{iid}.jpeg", "center": 1, "age": 20, "gender": "M", "tibia": 1,
               "upper limb": 0, "lower limb": 1, "pelvis": 0, "frontal": 1, "lateral": 0, "oblique": 0,
               "tumor": int(tumor), "benign": 0, "malignant": 0}
        for c in ["osteochondroma", "multiple osteochondromas", "simple bone cyst", "giant cell tumor",
                  "osteofibroma", "synovial osteochondroma", "other bt", "osteosarcoma", "other mt"]:
            row[c] = 0
        if tumor:
            surface = i % 3 == 0
            r = int(rng.integers(8, 60))
            cy = int(rng.integers(r + 20, h - r - 20))
            if surface:  # exophytic bump on the cortex
                tx = cx + bw // 2 + r // 2
                cv2.ellipse(img, (tx, cy), (r, int(r * 1.3)), 0, 0, 360, 200, -1)
                label = "osteochondroma"; row["osteochondroma"] = 1; row["benign"] = 1
            else:
                tx = cx + int(rng.integers(-bw // 4, bw // 4 + 1))
                r = min(r, bw // 3)
                cv2.ellipse(img, (tx, cy), (r, int(r * 1.3)), 0, 0, 360, 110, -1)
                label = "osteosarcoma" if i % 2 else "simple bone cyst"
                row[label] = 1; row["malignant" if i % 2 else "benign"] = 1
            ang = np.linspace(0, 2 * np.pi, 24, endpoint=False)
            poly = np.stack([tx + r * np.cos(ang), cy + 1.3 * r * np.sin(ang)], 1)
            shapes = [{"label": label, "points": poly.tolist(), "shape_type": "polygon"},
                      {"label": label, "points": [[float(poly[:, 0].min()), float(poly[:, 1].min())],
                                                  [float(poly[:, 0].max()), float(poly[:, 1].max())]],
                       "shape_type": "rectangle"}]
            if i == 1:  # one multi-lesion image
                shapes.append({"label": label, "points": (poly + [0, -150 if cy > 200 else 150]).tolist(),
                               "shape_type": "polygon"})
            json.dump({"version": "5.0.1", "shapes": shapes, "imagePath": f"{iid}.jpeg",
                       "imageHeight": h, "imageWidth": w},
                      open(root / "Annotations" / f"{iid}.json", "w"))
        img = cv2.GaussianBlur(img, (0, 0), 3) + rng.normal(0, 8, img.shape)
        cv2.imwrite(str(root / "images" / f"{iid}.jpeg"), np.clip(img, 0, 255).astype(np.uint8))
        meta.append(row)
    pd.DataFrame(meta).to_excel(root / "dataset.xlsx", index=False)


if __name__ == "__main__":
    make(Path(sys.argv[1] if len(sys.argv) > 1 else "data/synthetic/BTXRD"))
