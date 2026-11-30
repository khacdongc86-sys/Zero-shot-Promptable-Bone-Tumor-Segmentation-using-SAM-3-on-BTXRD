"""Build data/index.csv (+ instance masks + difficulty descriptors) from raw BTXRD.

Usage:
  python scripts/prepare_data.py --root data/BTXRD --out data/processed
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from btxrd import data as D            # noqa: E402
from btxrd import difficulty as F      # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="folder containing the unzipped BTXRD")
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--limit", type=int, default=0, help="debug: only first N tumor images")
    args = ap.parse_args()

    dirs = D.find_dataset_dirs(args.root)
    print("found:", {k: str(v) for k, v in dirs.items()})
    out = Path(args.out)
    (out / "masks").mkdir(parents=True, exist_ok=True)
    images = D.list_images(dirs["images"])
    anns = {p.stem: p for p in dirs["annotations"].glob("*.json")}
    meta = D.load_metadata(dirs["metadata"])
    print(f"{len(images)} images, {len(anns)} annotation files, metadata rows: {len(meta)}")

    rows, inst_rows = [], []
    tumor_ids = [k for k in images if k in anns]
    if args.limit:
        tumor_ids = tumor_ids[: args.limit]
    for i, iid in enumerate(tumor_ids):
        gray = D.load_gray(images[iid])
        h, w = gray.shape
        ann = D.parse_labelme(anns[iid], (h, w))
        inst = D.rasterize(ann, h, w)
        n_poly = int(inst.max())
        labels = sorted({x.label for x in ann.instances})
        row = {"image_id": iid, "img_path": str(images[iid]), "ann_path": str(anns[iid]),
               "height": h, "width": w, "n_inst": n_poly, "has_mask": int(n_poly > 0),
               "json_labels": "|".join(labels), "is_tumor": 1}
        if n_poly > 0:
            mpath = out / "masks" / f"{iid}.png"
            cv2.imwrite(str(mpath), inst.astype(np.uint16))
            row["mask_path"] = str(mpath)
            union = inst > 0
            row.update(F.all_features(gray, union))
            for k in range(1, n_poly + 1):
                mk = inst == k
                if mk.sum() == 0:
                    continue
                r = {"image_id": iid, "inst": k}
                r.update(F.all_features(gray, mk))
                inst_rows.append(r)
        rows.append(row)
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(tumor_ids)}")

    normals = [k for k in images if k not in anns]
    for iid in normals:
        rows.append({"image_id": iid, "img_path": str(images[iid]), "n_inst": 0, "has_mask": 0,
                     "is_tumor": 0})
    df = pd.DataFrame(rows)
    if len(meta):
        df = df.merge(meta, on="image_id", how="left")
    df.to_csv(out / "index.csv", index=False)
    pd.DataFrame(inst_rows).to_csv(out / "instances.csv", index=False)
    t = df[df.is_tumor == 1]
    print(f"saved {out / 'index.csv'}: {len(t)} tumor images "
          f"({int(t.has_mask.sum())} with polygon masks), {len(df) - len(t)} normal images")
    if "juxtacortical" in t:
        print("juxtacortical (heuristic):", int(t.juxtacortical.sum()))


if __name__ == "__main__":
    main()
