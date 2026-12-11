"""Comparison figure for slides/report: one row per image,
columns = GT | Point | Box | Text, zoomed on the lesion, Dice under each panel.

  # automatic picks: best case + worst small / blurry / juxtacortical case (from results)
  python scripts/demo_figure.py --auto --run results/main
  # or chosen images
  python scripts/demo_figure.py --ids IMG000123 IMG000456
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np               # noqa: E402
import pandas as pd              # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from demo_app import Demo                    # noqa: E402
from btxrd import data as D                  # noqa: E402
from btxrd.metrics import seg_metrics        # noqa: E402
from btxrd.viz import crop_window, overlay   # noqa: E402
from btxrd.results import saved_variant      # noqa: E402


def auto_pick(demo: Demo, run: str, exp: str = "sam3_box") -> list[tuple[str, str]]:
    """(image_id, why) — best case + worst case in each difficulty group, ranked by <exp> results."""
    df = saved_variant(pd.read_csv(Path(run) / f"{exp}.csv"))
    df = df[df.is_tumor == 1]
    d = df.merge(demo.idx[["image_id", "rel_area_pct", "edge_contrast", "juxtacortical"]], on="image_id")
    picks = [(d.nlargest(1, "dice").image_id.iloc[0], "Ca tốt")]
    for name, sub in [("U nhỏ", d[d.rel_area_pct <= d.rel_area_pct.quantile(1 / 3)]),
                      ("Ranh giới mờ", d[d.edge_contrast <= d.edge_contrast.quantile(1 / 3)]),
                      ("Sát vỏ xương", d[d.juxtacortical == 1])]:
        sub = sub[~sub.image_id.isin([p[0] for p in picks])]
        if len(sub):
            picks.append((sub.nsmallest(1, "dice").image_id.iloc[0], name))
    return picks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="data/processed/index.csv")
    ap.add_argument("--ids", nargs="*", default=[])
    ap.add_argument("--auto", action="store_true")
    ap.add_argument("--run", default="results/main")
    ap.add_argument("--rank-exp", default="sam3_box", help="experiment whose Dice ranks the --auto picks")
    ap.add_argument("--text", default="bone tumor")
    ap.add_argument("--thr", type=float, default=0.1)
    ap.add_argument("--text-mode", choices=["top1", "all"], default="top1",
                    help="top1 = keep only the best-scoring region (best text setting in the report); "
                         "all = every region with score >= --thr")
    ap.add_argument("--out", default="results/main/summary/demo_figure.png")
    ap.add_argument("--dummy", action="store_true")
    args = ap.parse_args()

    demo = Demo(args.index, *(("dummy_pvs", "dummy_text") if args.dummy else ("sam3_pvs", "sam3_text")))
    rows = auto_pick(demo, args.run, args.rank_exp) if args.auto else [(i, "") for i in args.ids]
    if not rows:
        raise SystemExit("give --ids or --auto")
    tlab = "top-1" if args.text_mode == "top1" else f"≥ {args.thr:g}"
    cols = ["Ground truth", "Point (1 điểm)", "Box", f'Text "{args.text}" ({tlab})']
    fig, axes = plt.subplots(len(rows), 4, figsize=(12, 3.2 * len(rows)))
    axes = np.atleast_2d(axes)
    for r, (iid, why) in enumerate(rows):
        st = demo.load(iid)
        preds = {}
        for kind in ["point", "box"]:
            st, _ = demo.prompts_from_gt(st, kind)
            pts, labs, box = list(st["points"]), list(st["labels"]), list(st["box"])
            img = D.to_rgb(st["gray"])
            kw = ({"points": [np.array(pts, np.float32)], "labels": [np.array(labs, np.int64)]}
                  if kind == "point" else {"boxes": [np.array(box, np.float32)]})
            out = demo.pvs.predict(img, multimask=True, **kw)
            preds[kind] = (out.masks[0, int(np.argmax(out.scores[0]))], pts, labs, [box] if box else [])
        o = demo.txt.predict(D.to_rgb(st["gray"]), text=args.text)
        keep = o.scores >= args.thr
        if args.text_mode == "top1" and len(o.scores):
            keep = np.zeros_like(keep)
            keep[int(np.argmax(o.scores))] = True
        tm = o.masks[keep].any(0) if keep.any() else np.zeros(st["gray"].shape, bool)
        preds["text"] = (tm, [], [], [])
        # zoom on GT + point/box results (a text mask covering the whole bone would kill the zoom)
        win = crop_window([st["gt"], preds["point"][0], preds["box"][0]], st["gray"].shape)
        panels = [(overlay(st["gray"], st["gt"], None, window=win, max_side=500), "")]
        for kind in ["point", "box", "text"]:
            m, pts, labs, boxes = preds[kind]
            met = seg_metrics(m, st["gt"])
            panels.append((overlay(st["gray"], st["gt"], m, pts, labs, boxes, window=win, max_side=500),
                           f"Dice {met['dice']:.2f} · HD95 {met['hd95']:.0f}px"))
        for c, (pic, sub) in enumerate(panels):
            ax = axes[r, c]
            ax.imshow(pic)
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(cols[c], fontsize=11, weight="bold")
            ax.set_xlabel(sub, fontsize=9)
        axes[r, 0].set_ylabel(f"{why}\n{iid}" if why else iid, fontsize=10)
    fig.suptitle("SAM 3 zero-shot trên BTXRD — xanh lá: ground truth, đỏ: dự đoán, vàng: prompt", fontsize=11)
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=160)
    print("saved", args.out)


if __name__ == "__main__":
    main()
