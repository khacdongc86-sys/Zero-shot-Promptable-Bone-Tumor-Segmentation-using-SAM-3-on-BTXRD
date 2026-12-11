"""Build data/index.csv (+ instance masks + difficulty descriptors) from raw BTXRD.

Usage:
  python scripts/prepare_data.py --root data/BTXRD --out data/processed
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from btxrd import data as D            # noqa: E402
from btxrd import difficulty as F      # noqa: E402


def process_one(job):
    """Worker: one tumor image -> (index row, instance rows)."""
    iid, img_path, ann_path, mask_dir = job
    gray = D.load_gray(img_path)
    h, w = gray.shape
    ann = D.parse_labelme(ann_path, (h, w))
    inst = D.rasterize(ann, h, w)
    n_poly = int(inst.max())
    labels = sorted({x.label for x in ann.instances})
    row = {"image_id": iid, "img_path": img_path, "ann_path": ann_path,
           "height": h, "width": w, "n_inst": n_poly, "has_mask": int(n_poly > 0),
           "json_labels": "|".join(labels), "is_tumor": 1}
    irows = []
    if n_poly > 0:
        mpath = Path(mask_dir) / f"{iid}.png"
        cv2.imwrite(str(mpath), inst.astype(np.uint16))
        row["mask_path"] = str(mpath)
        union = inst > 0
        feats = F.all_features(gray, union)
        row.update(feats)
        for k in range(1, n_poly + 1):
            mk = inst == k
            if mk.sum() == 0:
                continue
            # single lesion: instance features == image features, don't compute twice
            f = feats if n_poly == 1 else F.all_features(gray, mk)
            irows.append({"image_id": iid, "inst": k, **f})
    return row, irows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="folder containing the unzipped BTXRD")
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--limit", type=int, default=0, help="debug: only first N tumor images")
    ap.add_argument("--workers", type=int, default=0, help="parallel processes (default: all CPU cores)")
    args = ap.parse_args()

    dirs = D.find_dataset_dirs(args.root)
    print("found:", {k: str(v) for k, v in dirs.items()})
    out = Path(args.out)
    (out / "masks").mkdir(parents=True, exist_ok=True)
    images = D.list_images(dirs["images"])
    anns = {p.stem: p for p in dirs["annotations"].glob("*.json")}
    meta = D.load_metadata(dirs["metadata"])
    print(f"{len(images)} images, {len(anns)} annotation files, metadata rows: {len(meta)}")

    tumor_ids = [k for k in images if k in anns]
    if args.limit:
        tumor_ids = tumor_ids[: args.limit]
    jobs = [(iid, str(images[iid]), str(anns[iid]), str(out / "masks")) for iid in tumor_ids]
    rows, inst_rows = [], []
    t0 = time.time()
    n_workers = args.workers or max(1, (os.cpu_count() or 2))
    print(f"processing {len(jobs)} tumor images with {n_workers} worker(s)...")
    with Pool(n_workers) as pool:
        for i, (row, irows) in enumerate(pool.imap(process_one, jobs, chunksize=4), 1):
            rows.append(row)
            inst_rows.extend(irows)
            if i % 50 == 0 or i == len(jobs):
                el = time.time() - t0
                print(f"  {i}/{len(jobs)}  {el / i:.2f}s/img  ETA {el / i * (len(jobs) - i) / 60:.1f} min",
                      flush=True)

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
