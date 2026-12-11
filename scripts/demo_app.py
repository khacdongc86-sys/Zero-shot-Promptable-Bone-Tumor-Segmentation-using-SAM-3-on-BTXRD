"""Interactive demo (Gradio) of zero-shot SAM 3 on BTXRD radiographs.

  * pick a BTXRD image (filter: small / blurry / juxtacortical / normal / all) or upload one
  * prompt by clicking (positive / negative points), by two clicks (box), or by text
  * or press "Prompt từ GT" to reproduce exactly the prompt used in the experiments
  * see the prediction (red), ground truth (green), Dice / IoU / Precision / Recall / HD95,
    and - for point/box - the 3 candidate masks with SAM 3's own IoU score

Colab:  !python scripts/demo_app.py          (prints a public *.gradio.live link)
Test without GPU:  python scripts/demo_app.py --dummy --no-launch
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from btxrd import data as D             # noqa: E402
from btxrd import models as M           # noqa: E402
from btxrd import prompts as P          # noqa: E402
from btxrd.metrics import seg_metrics   # noqa: E402
from btxrd.viz import crop_window, overlay  # noqa: E402

DISPLAY = 1024   # max side of the clickable picture


class Demo:
    def __init__(self, index_csv: str, pvs_kind="sam3_pvs", text_kind="sam3_text", device=None):
        self.idx = pd.read_csv(index_csv)
        self.pvs_kind, self.text_kind, self.device = pvs_kind, text_kind, device
        self._pvs = self._txt = None
        t = self.idx[(self.idx.is_tumor == 1) & (self.idx.has_mask == 1)]
        q_area = t.rel_area_pct.quantile(1 / 3) if "rel_area_pct" in t else None
        q_edge = t.edge_contrast.quantile(1 / 3) if "edge_contrast" in t else None
        self.groups = {
            "Tất cả ảnh có u": t,
            "Khối u nhỏ (1/3 nhỏ nhất)": t[t.rel_area_pct <= q_area] if q_area is not None else t,
            "Ranh giới mờ (1/3 mờ nhất)": t[t.edge_contrast <= q_edge] if q_edge is not None else t,
            "Sát vỏ xương (heuristic)": t[t.juxtacortical == 1] if "juxtacortical" in t else t,
            "Ảnh bình thường (không u)": self.idx[self.idx.is_tumor == 0],
        }

    # lazy model loading: text model only when first needed
    @property
    def pvs(self):
        if self._pvs is None:
            self._pvs = M.build(self.pvs_kind, device=self.device)
        return self._pvs

    @property
    def txt(self):
        if self._txt is None:
            self._txt = M.build(self.text_kind, device=self.device)
        return self._txt

    def ids(self, group: str) -> list[str]:
        return self.groups[group].image_id.astype(str).tolist()

    # ------------------------------------------------------------------ state
    def load(self, image_id: str | None = None, upload: np.ndarray | None = None) -> dict:
        if upload is not None:
            g = upload if upload.ndim == 2 else cv2.cvtColor(upload, cv2.COLOR_RGB2GRAY)
            return {"id": "upload", "gray": g.astype(np.uint8), "gt": None, "gt_inst": [],
                    "info": "Ảnh tải lên (không có ground truth)", "points": [], "labels": [], "box": []}
        r = self.idx[self.idx.image_id.astype(str) == str(image_id)].iloc[0]
        g = D.load_gray(r.img_path)
        gt, inst = None, []
        if r.get("has_mask", 0) == 1:
            m = cv2.imread(r.mask_path, cv2.IMREAD_UNCHANGED)
            inst, gt = P.instance_masks(m), m > 0
        info = f"**{image_id}**"
        for c, lab in [("subtype", "loại u"), ("rel_area_pct", "diện tích %"),
                       ("edge_contrast", "tương phản biên"), ("juxtacortical", "sát vỏ")]:
            if c in r and pd.notna(r[c]) and r[c] != "":
                v = r[c]
                info += f" · {lab}: {v:.2f}" if isinstance(v, float) else f" · {lab}: {v}"
        return {"id": str(image_id), "gray": g, "gt": gt, "gt_inst": inst, "info": info,
                "points": [], "labels": [], "box": []}

    def scale(self, st) -> float:
        return min(1.0, DISPLAY / max(st["gray"].shape))

    def view(self, st, show_gt=True) -> np.ndarray:
        boxes = [st["box"]] if len(st["box"]) == 4 else []
        pts = st["points"] + ([st["box"][:2]] if len(st["box"]) == 2 else [])
        lab = st["labels"] + ([1] if len(st["box"]) == 2 else [])
        return overlay(st["gray"], st["gt"] if show_gt else None, None, pts, lab, boxes, max_side=DISPLAY)

    def click(self, st, x: float, y: float, mode: str):
        """x, y in DISPLAY coordinates."""
        s = self.scale(st)
        fx, fy = float(x) / s, float(y) / s
        if mode.startswith("Khung"):
            st["box"] = [fx, fy] if len(st["box"]) != 2 else \
                [min(st["box"][0], fx), min(st["box"][1], fy), max(st["box"][0], fx), max(st["box"][1], fy)]
        else:
            st["points"].append([fx, fy])
            st["labels"].append(0 if "âm" in mode else 1)
        return st

    def prompts_from_gt(self, st, kind: str):
        st["points"], st["labels"], st["box"] = [], [], []
        if not st["gt_inst"]:
            return st, "Ảnh này không có ground truth."
        if kind == "point":
            for m in st["gt_inst"]:
                p, l = P.point_prompts(m, 1, 0, "center")
                st["points"] += p.tolist()
                st["labels"] += l.tolist()
        else:
            st["box"] = P.tight_box(st["gt_inst"][0]).tolist()   # demo: first lesion
        return st, f"Đã sinh {kind} prompt từ ground truth (giống thực nghiệm)."

    # ------------------------------------------------------------- predict
    def run(self, st, mode: str, text: str, thr: float, select: str = "score", text_mode: str = "all"):
        g = st["gray"]
        img = D.to_rgb(g)
        cands = []
        if mode == "Text":
            out = self.txt.predict(img, text=text)
            keep = out.scores >= thr
            if text_mode.startswith("top") and len(out.scores):   # always keep the best region
                keep = np.zeros_like(keep)
                keep[int(np.argmax(out.scores))] = True
            pred = out.masks[keep].any(0) if keep.any() else np.zeros(g.shape, bool)
            how = "top-1 (vùng điểm cao nhất)" if text_mode.startswith("top") else f"≥ ngưỡng {thr:.2f}"
            extra = (f"Text \"{text}\": {int(keep.sum())} vùng, {how}; "
                     f"điểm cao nhất {out.scores.max() if len(out.scores) else 0:.3f}")
            boxes = [b.tolist() for b in out.boxes[keep]] if keep.any() else []
            pts, labs = [], []
        else:
            has_box, has_pt = len(st["box"]) == 4, len(st["points"]) > 0
            if not (has_box or has_pt):
                return None, "Chưa có prompt: click lên ảnh hoặc bấm 'Prompt từ GT'.", []
            kw = {}
            if has_pt:
                kw["points"] = [np.array(st["points"], np.float32)]
                kw["labels"] = [np.array(st["labels"], np.int64)]
            if has_box:
                kw["boxes"] = [np.array(st["box"], np.float32)]
            out = self.pvs.predict(img, multimask=True, **kw)
            sc = out.scores[0]
            if select == "oracle" and st["gt"] is not None:
                j = int(np.argmax([seg_metrics(out.masks[0, c], st["gt"])["dice"] for c in range(len(sc))]))
            else:
                j = int(np.argmax(sc))
            pred = out.masks[0, j]
            extra = "SAM 3 trả về 3 mask ứng viên, điểm IoU tự dự đoán: " + \
                ", ".join(f"#{c + 1}={s:.3f}{' ← chọn' if c == j else ''}" for c, s in enumerate(sc))
            win = crop_window([st["gt"], *out.masks[0]], g.shape)
            for c in range(out.masks.shape[1]):
                d = f" · Dice {seg_metrics(out.masks[0, c], st['gt'])['dice']:.3f}" if st["gt"] is not None else ""
                cands.append((overlay(g, st["gt"], out.masks[0, c], window=win, max_side=400),
                              f"Ứng viên #{c + 1} · IoU dự đoán {sc[c]:.3f}{d}"))
            boxes = [st["box"]] if has_box else []
            pts, labs = st["points"], st["labels"]
        pic = overlay(g, st["gt"], pred, pts, labs, boxes, max_side=DISPLAY)
        if st["gt"] is not None:
            m = seg_metrics(pred, st["gt"])
            res = (f"| Dice | IoU | Precision | Recall | HD95 (px) |\n|---|---|---|---|---|\n"
                   f"| {m['dice']:.3f} | {m['iou']:.3f} | {m['precision']:.3f} | {m['recall']:.3f} | "
                   f"{m['hd95']:.1f} |\n\n{extra}")
        else:
            res = extra + ("\n\nẢnh không có ground truth — chỉ xem bằng mắt." if st["id"] == "upload"
                           else "\n\nẢnh bình thường: mọi vùng đỏ là dương tính giả.")
        return pic, res, cands


# ---------------------------------------------------------------------- UI
def build_ui(demo: Demo):
    import gradio as gr

    with gr.Blocks(title="SAM 3 zero-shot trên BTXRD") as ui:
        gr.Markdown("## Zero-shot SAM 3 phân đoạn u xương trên X-quang (BTXRD)\n"
                    "Xanh lá = ground truth · Đỏ = SAM 3 dự đoán · Vàng = prompt")
        st = gr.State()
        with gr.Row():
            with gr.Column(scale=1):
                grp = gr.Dropdown(list(demo.groups), value="Tất cả ảnh có u", label="Nhóm ảnh")
                iid = gr.Dropdown(demo.ids("Tất cả ảnh có u"), label="Mã ảnh")
                rnd = gr.Button("🎲 Ảnh ngẫu nhiên trong nhóm")
                up = gr.Image(label="…hoặc tải ảnh X-quang lên", type="numpy")
                info = gr.Markdown()
                mode = gr.Radio(["Điểm dương (click)", "Điểm âm (click)", "Khung (2 click)", "Text"],
                                value="Điểm dương (click)", label="Loại prompt")
                text = gr.Textbox("bone tumor", label="Câu text (cho chế độ Text)")
                thr = gr.Slider(0.05, 0.9, 0.1, step=0.05, label="Ngưỡng confidence (Text)")
                tmode = gr.Radio(["top-1", "mọi vùng ≥ ngưỡng"], value="top-1", label="Chế độ Text")
                sel = gr.Radio(["score", "oracle"], value="score",
                               label="Chọn mask: theo điểm của SAM 3 / oracle (khớp GT nhất)")
                with gr.Row():
                    gt_pt = gr.Button("Point từ GT")
                    gt_box = gr.Button("Box từ GT")
                with gr.Row():
                    clear = gr.Button("Xoá prompt")
                    go = gr.Button("▶ Chạy SAM 3", variant="primary")
            with gr.Column(scale=2):
                canvas = gr.Image(label="Ảnh (click để đặt prompt)", interactive=False)
                result = gr.Image(label="Kết quả")
                metrics = gr.Markdown()
                cands = gr.Gallery(label="3 mask ứng viên của SAM 3 (point/box)", columns=3, height=300)

        def on_pick(i):
            s = demo.load(i)
            return s, demo.view(s), s["info"], None, "", []

        def on_group(g):
            ids = demo.ids(g)
            return gr.update(choices=ids, value=ids[0] if ids else None)

        def on_random(g):
            ids = demo.ids(g)
            return gr.update(value=str(np.random.choice(ids)))

        def on_upload(img):
            if img is None:
                return gr.update(), gr.update(), gr.update()
            s = demo.load(upload=img)
            return s, demo.view(s), s["info"]

        def on_click(s, m, evt: gr.SelectData):
            if s is None or m == "Text":
                return s, gr.update()
            x, y = evt.index
            s = demo.click(s, x, y, m)
            return s, demo.view(s)

        def on_clear(s):
            s["points"], s["labels"], s["box"] = [], [], []
            return s, demo.view(s)

        def on_gt(s, kind):
            s, msg = demo.prompts_from_gt(s, kind)
            return s, demo.view(s), msg

        def on_run(s, m, t, th, sl, tm):
            if s is None:
                return None, "Chọn ảnh trước.", []
            return demo.run(s, m, t, th, sl, tm)

        grp.change(on_group, grp, iid)
        rnd.click(on_random, grp, iid)
        iid.change(on_pick, iid, [st, canvas, info, result, metrics, cands])
        up.upload(on_upload, up, [st, canvas, info])
        canvas.select(on_click, [st, mode], [st, canvas])
        clear.click(on_clear, st, [st, canvas])
        gt_pt.click(lambda s: on_gt(s, "point"), st, [st, canvas, metrics])
        gt_box.click(lambda s: on_gt(s, "box"), st, [st, canvas, metrics])
        go.click(on_run, [st, mode, text, thr, sel, tmode], [result, metrics, cands])
    return ui


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="data/processed/index.csv")
    ap.add_argument("--dummy", action="store_true", help="dummy models (UI test without GPU)")
    ap.add_argument("--no-launch", action="store_true", help="only run a self-test, no UI")
    args = ap.parse_args()
    demo = Demo(args.index, *(("dummy_pvs", "dummy_text") if args.dummy else ("sam3_pvs", "sam3_text")))
    if args.no_launch:   # self-test of the logic
        iid = demo.ids("Tất cả ảnh có u")[0]
        s = demo.load(iid)
        for kind, mode in [("point", "Điểm dương (click)"), ("box", "Khung (2 click)")]:
            s, msg = demo.prompts_from_gt(s, kind)
            pic, res, c = demo.run(s, mode, "bone tumor", 0.3)
            print(kind, pic.shape, len(c), res.splitlines()[2])
        s = demo.click(demo.load(iid), 100, 100, "Điểm âm (click)")
        pic, res, _ = demo.run(s, "Text", "bone tumor", 0.3)
        print("text", pic.shape, res.splitlines()[2])
        return
    build_ui(demo).launch(share=True, debug=False)


if __name__ == "__main__":
    main()
