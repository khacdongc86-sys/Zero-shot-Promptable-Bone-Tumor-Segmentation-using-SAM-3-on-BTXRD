"""Visualise failure cases: GT (green contour) vs prediction (red), prompts in yellow.

Picks the K worst cases (lowest Dice) inside each difficulty group
(small / blurry / juxtacortical) plus K best cases for contrast.
Needs ``save_masks: true`` in the config used for run_eval.

By default the gallery uses the variant whose masks were saved (first variant of the
experiment: point/box -> select=score, text -> first text, lowest threshold, mode=all),
so every drawn mask matches the Dice printed above it.

Usage:
  python scripts/failure_gallery.py --run results/main --exp sam3_box \
      --index data/processed/index.csv --k 4
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np               # noqa: E402
import pandas as pd              # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from btxrd import data as D      # noqa: E402
from btxrd.results import saved_variant, variant_label  # noqa: E402


def crop_box(gt, pred, pad=0.6):
    m = gt | pred
    ys, xs = np.where(m)
    h, w = gt.shape
    bh, bw = ys.max() - ys.min() + 1, xs.max() - xs.min() + 1
    s = max(bh, bw)
    cy, cx = (ys.max() + ys.min()) // 2, (xs.max() + xs.min()) // 2
    half = int(s * (0.5 + pad))
    return max(0, cy - half), min(h, cy + half), max(0, cx - half), min(w, cx + half)


def panel(ax, r, run, exp):
    gray = D.load_gray(r.img_path)
    inst = cv2.imread(r.mask_path, cv2.IMREAD_UNCHANGED)
    gt = inst > 0
    mp = Path(run) / "pred_masks" / exp / f"{r.image_id}.png"
    pred = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE) > 0 if mp.exists() else np.zeros_like(gt)
    y0, y1, x0, x1 = crop_box(gt, pred)
    rgb = np.repeat(gray[y0:y1, x0:x1, None], 3, 2).copy()
    for m, col in [(gt, (0, 200, 0)), (pred, (230, 40, 40))]:
        cs, _ = cv2.findContours(m[y0:y1, x0:x1].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(rgb, cs, -1, col, max(1, (y1 - y0) // 200))
    ax.imshow(rgb)
    try:
        pr = json.loads(r.get("prompt")) if isinstance(r.get("prompt"), str) else {}   # text: no prompt column
    except json.JSONDecodeError:
        pr = {}
    for b in pr.get("boxes", []):
        ax.add_patch(plt.Rectangle((b[0] - x0, b[1] - y0), b[2] - b[0], b[3] - b[1],
                                   fill=False, ec="#f2a600", lw=1.2, ls="--"))
    for pts, labs in zip(pr.get("points", []), pr.get("labels", [[1] * 99] * 99)):
        for (x, y), l in zip(pts, labs):
            ax.plot(x - x0, y - y0, marker="*" if l == 1 else "x", ms=9,
                    color="#f2a600" if l == 1 else "#00b4ff", mec="black", mew=0.5)
    ax.set_title(f"{r.image_id} | Dice {r.dice:.2f} | HD95 {r.hd95:.0f}px\n"
                 f"{r.get('subtype', '')} | area {r.rel_area_pct:.2f}%", fontsize=7)
    ax.axis("off")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--exp", required=True)
    ap.add_argument("--index", required=True)
    ap.add_argument("--variant-filter", default=None, help="pandas query, e.g. \"select=='score'\"")
    ap.add_argument("--k", type=int, default=4)
    args = ap.parse_args()

    df = pd.read_csv(Path(args.run) / f"{args.exp}.csv")
    saved = saved_variant(df)
    df = df[df.is_tumor == 1]
    if args.variant_filter:
        df = df.query(args.variant_filter).drop_duplicates("image_id")
        print("WARNING: masks on disk belong to", variant_label(saved),
              "- drawn masks may not match the Dice of the filtered variant")
    else:
        df = saved[saved.is_tumor == 1]
        print("variant:", variant_label(saved))
    idx = pd.read_csv(args.index)
    d = df.merge(idx.drop(columns=[c for c in ["is_tumor"] if c in idx]), on="image_id", how="left")
    q_area = d.rel_area_pct.quantile(1 / 3)
    q_edge = d.edge_contrast.quantile(1 / 3)
    groups = {
        "Khối u nhỏ (tertile dưới)": d[d.rel_area_pct <= q_area].nsmallest(args.k, "dice"),
        "Ranh giới mờ (tertile dưới)": d[d.edge_contrast <= q_edge].nsmallest(args.k, "dice"),
        "Sát vỏ xương (heuristic)": d[d.juxtacortical == 1].nsmallest(args.k, "dice"),
        "Ca tốt nhất (đối chứng)": d.nlargest(args.k, "dice"),
    }
    out = Path(args.run) / "summary"
    out.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(len(groups), args.k, figsize=(2.6 * args.k, 2.9 * len(groups)))
    axes = np.atleast_2d(axes)
    for i, (name, g) in enumerate(groups.items()):
        for j in range(args.k):
            ax = axes[i, j]
            if j < len(g):
                panel(ax, g.iloc[j], args.run, args.exp)
            else:
                ax.axis("off")
        axes[i, 0].text(-0.08, 0.5, name, transform=axes[i, 0].transAxes, rotation=90,
                        va="center", ha="right", fontsize=9, weight="bold")
    fig.suptitle(f"{args.exp} [{variant_label(df)}]: GT (xanh lá) vs dự đoán (đỏ), prompt (vàng)", fontsize=10)
    fig.tight_layout()
    p = out / f"gallery_{args.exp}.png"
    fig.savefig(p, dpi=170)
    print("saved", p)
    # list for manual review
    pd.concat([g.assign(group=n) for n, g in groups.items()])[
        ["group", "image_id", "dice", "iou", "hd95", "rel_area_pct", "edge_contrast",
         "cortex_frac", "outside_frac", "subtype"]
    ].to_csv(out / f"gallery_{args.exp}.csv", index=False)


if __name__ == "__main__":
    main()
