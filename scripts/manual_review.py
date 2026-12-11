"""Validate the heuristic difficulty labels against a small manual review.

  export : save N random lesion crops + review.csv with empty columns
           ``manual_juxtacortical`` and ``manual_blurry`` (fill 0/1 by eye)
  agree  : Cohen's kappa between heuristic and manual labels

  python scripts/manual_review.py export --index data/processed/index.csv --n 60
  python scripts/manual_review.py agree  --review data/review/review.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from btxrd import data as D  # noqa: E402


def kappa(a, b):
    a, b = np.asarray(a, int), np.asarray(b, int)
    po = (a == b).mean()
    pe = sum((a == k).mean() * (b == k).mean() for k in (0, 1))
    return (po - pe) / (1 - pe + 1e-12), po


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["export", "agree"])
    ap.add_argument("--index")
    ap.add_argument("--review", default="data/review/review.csv")
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.cmd == "export":
        idx = pd.read_csv(a.index)
        cand = idx[idx.has_mask == 1]
        d = cand.sample(n=min(a.n, len(cand)), random_state=a.seed)
        out = Path(a.review).parent
        (out / "crops").mkdir(parents=True, exist_ok=True)
        q = idx[idx.has_mask == 1].edge_contrast.quantile(1 / 3)
        for _, r in d.iterrows():
            g = D.load_gray(r.img_path)
            m = cv2.imread(r.mask_path, cv2.IMREAD_UNCHANGED) > 0
            ys, xs = np.where(m)
            s = max(np.ptp(ys), np.ptp(xs)) + 1
            y0, x0 = max(0, ys.min() - s), max(0, xs.min() - s)
            y1, x1 = min(g.shape[0], ys.max() + s), min(g.shape[1], xs.max() + s)
            rgb = cv2.cvtColor(g[y0:y1, x0:x1], cv2.COLOR_GRAY2BGR)
            side = rgb.copy()
            cs, _ = cv2.findContours(m[y0:y1, x0:x1].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(side, cs, -1, (0, 200, 0), 2)
            cv2.imwrite(str(out / "crops" / f"{r.image_id}.png"), np.hstack([rgb, side]))
        rev = d[["image_id", "juxtacortical", "edge_contrast"]].copy()
        rev["heur_blurry"] = (rev.edge_contrast <= q).astype(int)
        rev["manual_juxtacortical"] = ""
        rev["manual_blurry"] = ""
        rev.to_csv(a.review, index=False)
        print(f"fill the manual_* columns in {a.review} (crops in {out / 'crops'})")
    else:
        r = pd.read_csv(a.review).dropna(subset=["manual_juxtacortical", "manual_blurry"])
        for h, m in [("juxtacortical", "manual_juxtacortical"), ("heur_blurry", "manual_blurry")]:
            k, po = kappa(r[h], r[m])
            print(f"{h:>14}: n={len(r)}  agreement={po:.2f}  Cohen kappa={k:.2f}")


if __name__ == "__main__":
    main()
