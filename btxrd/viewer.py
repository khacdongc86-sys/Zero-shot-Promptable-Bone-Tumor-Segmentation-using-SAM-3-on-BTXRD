"""Browse saved predictions on the radiographs inside a notebook (no GPU needed).

    from btxrd.viewer import Viewer
    v = Viewer("results/main", "data/processed/index.csv")
    v.show("IMG000123")      # one image, all models side by side
    v.launch()               # ipywidgets UI: pick a group (small / blurry / juxtacortical / worst cases)

Masks come from results/<run>/pred_masks/<exp>/<image_id>.png written by run_eval.py
(save_masks: true). Only the first variant of each experiment is saved, so the Dice shown
is the Dice of that variant (see btxrd.results.saved_variant).
"""
from __future__ import annotations

import json
import os

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .results import saved_variant, variant_label

DEFAULT_EXPS = [("sam3_point", "SAM 3 · Point"), ("sam3_box", "SAM 3 · Box"), ("sam3_text", "SAM 3 · Text"),
                ("sam2_point", "SAM 2.1 · Point"), ("sam2_box", "SAM 2.1 · Box"),
                ("sam1_point", "SAM · Point"), ("sam1_box", "SAM · Box"), ("medsam_box", "MedSAM · Box"),
                ("gdino_sam2_text", "G-DINO + SAM 2.1 · Text")]


def _load(p, flag=cv2.IMREAD_UNCHANGED):
    return cv2.imread(p, flag) if isinstance(p, str) and os.path.exists(p) else None


def _draw(gray, gt, pred, prompt, win):
    y0, y1, x0, x1 = win
    rgb = cv2.cvtColor(gray[y0:y1, x0:x1], cv2.COLOR_GRAY2RGB)
    th = max(2, (y1 - y0) // 250)
    if pred is not None and pred.any():
        pm = pred[y0:y1, x0:x1]
        rgb[pm] = (0.55 * rgb[pm] + 0.45 * np.array([230, 40, 40])).astype(np.uint8)
        cs, _ = cv2.findContours(pm.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(rgb, cs, -1, (230, 40, 40), th)
    if gt is not None:
        cs, _ = cv2.findContours(gt[y0:y1, x0:x1].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(rgb, cs, -1, (40, 210, 60), th)
    for b in prompt.get("boxes", []):
        cv2.rectangle(rgb, (int(b[0] - x0), int(b[1] - y0)), (int(b[2] - x0), int(b[3] - y0)), (255, 200, 0), th)
    for pts, labs in zip(prompt.get("points", []), prompt.get("labels", [])):
        for (x, y), l in zip(pts, labs):
            cv2.drawMarker(rgb, (int(x - x0), int(y - y0)), (255, 200, 0) if l else (0, 190, 255),
                           cv2.MARKER_STAR if l else cv2.MARKER_TILTED_CROSS, 8 * th, th)
    return rgb


class Viewer:
    def __init__(self, run: str = "results/main", index: str = "data/processed/index.csv", exps=None):
        self.run = run
        self.idx = pd.read_csv(index)
        self.idx["image_id"] = self.idx.image_id.astype(str)
        self.res, self.labels = {}, {}
        for e, name in (exps or DEFAULT_EXPS):
            f = f"{run}/{e}.csv"
            if not os.path.exists(f):
                continue
            d = saved_variant(pd.read_csv(f))
            d = d[d.is_tumor == 1].copy()
            d["image_id"] = d.image_id.astype(str)
            self.res[e] = d.set_index("image_id")
            self.labels[e] = name
            print(f"{name:26s} {len(d):5d} ảnh · biến thể: {variant_label(d)}")
        tum = self.idx[(self.idx.is_tumor == 1) & (self.idx.has_mask == 1)].copy()
        q_a, q_e = tum.rel_area_pct.quantile(1 / 3), tum.edge_contrast.quantile(1 / 3)
        self.groups = {"Tất cả ảnh có u": tum, "U nhỏ (tertile dưới)": tum[tum.rel_area_pct <= q_a],
                       "Ranh giới mờ (tertile dưới)": tum[tum.edge_contrast <= q_e],
                       "Sát vỏ xương (heuristic)": tum[tum.juxtacortical == 1]}
        for e, d in self.res.items():
            worst = d.dice.nsmallest(20).index
            self.groups[f"20 ca tệ nhất · {self.labels[e]}"] = tum.set_index("image_id").loc[worst].reset_index()

    def show(self, iid: str, zoom: bool = True):
        iid = str(iid)
        r = self.idx[self.idx.image_id == iid].iloc[0]
        gray = _load(r.img_path, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise FileNotFoundError(f"{r.img_path} (giải nén BTXRD vào data/raw trước)")
        m = _load(r.mask_path)
        gt = m > 0 if m is not None else None
        h, w = gray.shape
        win = (0, h, 0, w)
        if zoom and gt is not None and gt.any():
            ys, xs = np.where(gt)
            s = max(np.ptp(ys), np.ptp(xs)) + 1
            cy, cx, half = (ys.max() + ys.min()) // 2, (xs.max() + xs.min()) // 2, int(s * 1.1) + 40
            win = (max(0, cy - half), min(h, cy + half), max(0, cx - half), min(w, cx + half))
        panels = [(_draw(gray, gt, None, {}, (0, h, 0, w)), "Ảnh gốc (toàn cảnh)"),
                  (_draw(gray, gt, None, {}, win), "Ground truth" + (" (phóng to)" if zoom else ""))]
        for e, d in self.res.items():
            row = d.loc[iid] if iid in d.index else None
            pm = _load(f"{self.run}/pred_masks/{e}/{iid}.png")
            pred = pm > 0 if pm is not None else np.zeros((h, w), bool)
            try:
                pr = json.loads(row["prompt"]) if row is not None and isinstance(row.get("prompt"), str) else {}
            except json.JSONDecodeError:
                pr = {}
            t = self.labels[e] if row is None else \
                f"{self.labels[e]}\nDice {row.dice:.2f} · IoU {row.iou:.2f} · HD95 {row.hd95:.0f}px"
            panels.append((_draw(gray, gt, pred, pr, win), t))
        c = 4
        rws = (len(panels) + c - 1) // c
        fig, axes = plt.subplots(rws, c, figsize=(4.2 * c, 4.4 * rws))
        for ax in np.ravel(axes):
            ax.axis("off")
        for ax, (img, t) in zip(np.ravel(axes), panels):
            ax.imshow(img)
            ax.set_title(t, fontsize=10)
        info = (f"{iid} · {r.get('subtype', '')} · diện tích {r.rel_area_pct:.2f}% · "
                f"tương phản biên {r.edge_contrast:.2f} · sát vỏ {int(r.juxtacortical)}")
        fig.suptitle(info + "\nxanh lá = ground truth · đỏ = dự đoán · vàng = prompt", fontsize=11)
        fig.tight_layout()
        return fig

    def launch(self):
        import ipywidgets as W
        from IPython.display import display
        plt.close("all")
        grp = W.Dropdown(options=list(self.groups), description="Nhóm:", layout=W.Layout(width="400px"))
        iid = W.Dropdown(options=self.groups[grp.value].image_id.astype(str).tolist(), description="Ảnh:",
                         layout=W.Layout(width="300px"))
        zoom = W.Checkbox(value=True, description="Phóng to vùng u")
        prev_b, next_b, rnd_b = W.Button(description="◀ Trước"), W.Button(description="Sau ▶"), \
            W.Button(description="Ngẫu nhiên")
        out = W.Output()

        def render(*_):
            with out:
                out.clear_output(wait=True)
                if iid.value:
                    self.show(iid.value, zoom.value)
                    plt.show()

        def on_group(_):
            iid.options = self.groups[grp.value].image_id.astype(str).tolist()
            iid.value = iid.options[0] if iid.options else None

        def step(k):
            o = list(iid.options)
            if o:
                iid.value = o[(o.index(iid.value) + k) % len(o)]

        grp.observe(on_group, "value")
        iid.observe(render, "value")
        zoom.observe(render, "value")
        prev_b.on_click(lambda _: step(-1))
        next_b.on_click(lambda _: step(1))
        rnd_b.on_click(lambda _: setattr(iid, "value", str(np.random.choice(list(iid.options)))))
        display(W.VBox([W.HBox([grp, iid, zoom]), W.HBox([prev_b, next_b, rnd_b]), out]))
        render()
