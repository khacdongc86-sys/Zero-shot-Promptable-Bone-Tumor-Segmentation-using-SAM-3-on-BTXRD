"""Model wrappers with one common interface.

All wrappers take an RGB uint8 image (H, W, 3) and return binary masks at the
original resolution.

  PVS (promptable visual segmentation, SAM-1/2 style, one object per prompt)
    * sam3_pvs   : SAM 3 tracker head          (transformers Sam3TrackerModel)
    * sam2_pvs   : SAM 2.1 hiera-large baseline (transformers Sam2Model)
    * sam1_pvs   : SAM ViT-H baseline           (transformers SamModel)
    * medsam     : MedSAM ViT-B (box only)      (transformers SamModel)
  PCS (promptable concept segmentation, text -> all instances)
    * sam3_text  : SAM 3 detector               (transformers Sam3Model)
    * gdino_sam2 : Grounding-DINO -> boxes -> SAM 2.1 (text baseline)
  Testing
    * dummy      : no network; returns the box / a disk around the points.
                   ONLY for smoke tests of the pipeline, never for results.

Weights of facebook/sam3 are gated on Hugging Face: request access and run
``huggingface-cli login`` (or set HF_TOKEN) first.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

CKPT = {
    "sam3_pvs": "facebook/sam3",
    "sam3_text": "facebook/sam3",
    "sam2_pvs": "facebook/sam2.1-hiera-large",
    "sam1_pvs": "facebook/sam-vit-huge",
    "medsam": "flaviagiammarino/medsam-vit-base",
    "gdino": "IDEA-Research/grounding-dino-base",
}


@dataclass
class PVSOutput:
    masks: np.ndarray        # (n_obj, n_cand, H, W) bool
    scores: np.ndarray       # (n_obj, n_cand) predicted IoU


@dataclass
class TextOutput:
    masks: np.ndarray        # (n_inst, H, W) bool
    scores: np.ndarray       # (n_inst,)
    boxes: np.ndarray        # (n_inst, 4) xyxy


def _device(dev: str | None = None):
    import torch
    if dev:
        return torch.device(dev)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --------------------------------------------------------------------------
# PVS family (point / box)
# --------------------------------------------------------------------------
class HFPVS:
    """Generic wrapper for SamModel / Sam2Model / Sam3TrackerModel."""

    def __init__(self, kind: str, ckpt: str | None = None, device: str | None = None,
                 dtype: str = "float32"):
        import torch
        import transformers as tf
        self.kind = kind
        self.device = _device(device)
        ckpt = ckpt or CKPT[kind]
        if kind == "sam3_pvs":
            mcls, pcls = tf.Sam3TrackerModel, tf.Sam3TrackerProcessor
        elif kind == "sam2_pvs":
            mcls, pcls = tf.Sam2Model, tf.Sam2Processor
        elif kind in {"sam1_pvs", "medsam"}:
            mcls, pcls = tf.SamModel, tf.SamProcessor
        else:
            raise ValueError(kind)
        self.is_v1 = kind in {"sam1_pvs", "medsam"}
        self.dtype = getattr(torch, dtype)
        self.model = mcls.from_pretrained(ckpt, torch_dtype=self.dtype).to(self.device).eval()
        self.processor = pcls.from_pretrained(ckpt)
        self.ckpt = ckpt
        self._cache_key = None
        self._cache_emb = None
        self._cache_ok = True

    def _embeddings(self, image: np.ndarray, key):
        """Cache image embeddings so many prompts on one image cost one encoder pass."""
        import torch
        if key is not None and key == self._cache_key:
            return self._cache_emb
        inputs = self.processor(images=image, return_tensors="pt").to(self.device)
        with torch.no_grad():
            try:
                emb = self.model.get_image_embeddings(inputs["pixel_values"].to(self.dtype))
            except Exception:
                emb = None
        self._cache_key, self._cache_emb = key, emb
        return emb

    def predict(self, image: np.ndarray, points: list[np.ndarray] | None = None,
                labels: list[np.ndarray] | None = None, boxes: list[np.ndarray] | None = None,
                multimask: bool = True, cache_key=None) -> PVSOutput:
        """One object per entry of ``points``/``boxes`` (all objects in one batch)."""
        import torch
        kw = {}
        if points is not None:
            kw["input_points"] = [[p.tolist() for p in points]]
            kw["input_labels"] = [[l.tolist() for l in labels]]
        if boxes is not None:
            kw["input_boxes"] = [[b.tolist() for b in boxes]]
        inputs = self.processor(images=image, return_tensors="pt", **kw).to(self.device)
        if "pixel_values" in inputs:
            inputs["pixel_values"] = inputs["pixel_values"].to(self.dtype)
        emb = self._embeddings(image, cache_key) if (cache_key is not None and self._cache_ok) else None
        fw = dict(inputs)
        if emb is not None:
            fw.pop("pixel_values", None)
            fw["image_embeddings"] = emb
        with torch.no_grad():
            try:
                out = self.model(**fw, multimask_output=multimask)
            except Exception:  # embeddings path not supported -> plain full forward pass
                if emb is None:
                    raise
                self._cache_ok = False   # never try again -> no double encoder pass
                self._cache_key = None
                out = self.model(**inputs, multimask_output=multimask)
        pm = out.pred_masks.float().cpu()
        if self.is_v1:
            masks = self.processor.image_processor.post_process_masks(
                pm, inputs["original_sizes"].cpu(), inputs["reshaped_input_sizes"].cpu())[0]
        else:
            masks = self.processor.post_process_masks(pm, inputs["original_sizes"].cpu())[0]
        masks = masks.numpy().astype(bool)                     # (n_obj, n_cand, H, W)
        scores = out.iou_scores.float().cpu().numpy()[0]       # (n_obj, n_cand)
        if masks.ndim == 3:
            masks = masks[:, None]
        if scores.ndim == 1:
            scores = scores[:, None]
        return PVSOutput(masks=masks, scores=scores)


# --------------------------------------------------------------------------
# Text family
# --------------------------------------------------------------------------
class Sam3Text:
    POST_MAX_SIDE = 768    # masks are predicted at low res anyway; keeps post-processing < ~1.5 GB
    MAX_DET = 20           # BTXRD images have 1-few lesions; 20 queries is plenty

    def __init__(self, ckpt: str | None = None, device: str | None = None, dtype: str = "float32"):
        import torch
        import transformers as tf
        self.device = _device(device)
        self.dtype = getattr(torch, dtype)
        ckpt = ckpt or CKPT["sam3_text"]
        self.model = tf.Sam3Model.from_pretrained(ckpt, torch_dtype=self.dtype).to(self.device).eval()
        self.processor = tf.Sam3Processor.from_pretrained(ckpt)
        self.ckpt = ckpt

    def predict(self, image: np.ndarray, text: str, mask_threshold: float = 0.5,
                cache_key=None) -> TextOutput:
        """Vision features are computed once per (image, preproc) and reused for every
        text prompt (HF "efficient multi-prompt inference")."""
        import torch
        if cache_key is None or cache_key != getattr(self, "_key", None):
            img_inputs = self.processor(images=image, return_tensors="pt").to(self.device)
            with torch.no_grad():
                self._vis = self.model.get_vision_features(
                    pixel_values=img_inputs.pixel_values.to(self.dtype))
            self._sizes = img_inputs.get("original_sizes").tolist()
            self._key = cache_key
        text_inputs = self.processor(text=text, return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = self.model(vision_embeds=self._vis, **text_inputs)
        # Memory-safe post-processing (fix for CUDA OOM on 2-3k px radiographs):
        # threshold=0 keeps all ~200 queries so that a whole threshold sweep costs one
        # forward pass, but up-sampling 200 masks to full resolution (and casting to
        # int64) needs 5-12 GB. So: (1) post-process at <= POST_MAX_SIDE px,
        # (2) keep only the MAX_DET highest-scoring queries, (3) up-sample those few
        # masks to the original size on the CPU.
        h, w = self._sizes[0]
        sc = min(1.0, self.POST_MAX_SIDE / max(h, w))
        small = [[max(1, int(round(h * sc))), max(1, int(round(w * sc)))]]
        res = self.processor.post_process_instance_segmentation(
            out, threshold=0.0, mask_threshold=mask_threshold, target_sizes=small)[0]
        del out
        if len(res["masks"]) == 0:
            return TextOutput(np.zeros((0, h, w), bool), np.zeros(0), np.zeros((0, 4)))
        scores = res["scores"].float().cpu().numpy()
        keep = np.argsort(-scores)[: self.MAX_DET]
        small_masks = res["masks"][torch.as_tensor(keep, device=res["masks"].device)].to(torch.uint8).cpu().numpy()
        boxes = res["boxes"].float().cpu().numpy()[keep] / sc
        del res
        masks = np.stack([cv2.resize(m * 255, (w, h), interpolation=cv2.INTER_LINEAR) > 127
                          for m in small_masks])
        return TextOutput(masks=masks, scores=scores[keep], boxes=boxes)


class GDinoSam2:
    """Text baseline: Grounding-DINO boxes -> SAM 2.1 masks (Grounded-SAM 2)."""

    def __init__(self, device: str | None = None, box_threshold: float = 0.05):
        import transformers as tf
        self.device = _device(device)
        self.det_proc = tf.AutoProcessor.from_pretrained(CKPT["gdino"])
        self.det = tf.AutoModelForZeroShotObjectDetection.from_pretrained(CKPT["gdino"]).to(self.device).eval()
        self.sam = HFPVS("sam2_pvs", device=device)
        self.box_threshold = box_threshold
        self.ckpt = f'{CKPT["gdino"]}+{CKPT["sam2_pvs"]}'

    def predict(self, image: np.ndarray, text: str, mask_threshold: float = 0.5,
                cache_key=None) -> TextOutput:
        import torch
        h, w = image.shape[:2]
        q = text.lower().strip()
        q = q if q.endswith(".") else q + "."
        inputs = self.det_proc(images=image, text=q, return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = self.det(**inputs)
        kw = dict(target_sizes=[(h, w)], text_threshold=self.box_threshold)
        try:
            r = self.det_proc.post_process_grounded_object_detection(
                out, inputs.input_ids, threshold=self.box_threshold, **kw)[0]
        except TypeError:  # older transformers
            r = self.det_proc.post_process_grounded_object_detection(
                out, inputs.input_ids, box_threshold=self.box_threshold, **kw)[0]
        boxes = r["boxes"].cpu().numpy()
        scores = r["scores"].cpu().numpy()
        if len(boxes) == 0:
            return TextOutput(np.zeros((0, h, w), bool), np.zeros(0), np.zeros((0, 4)))
        o = self.sam.predict(image, boxes=list(boxes), multimask=False)
        return TextOutput(masks=o.masks[:, 0], scores=scores, boxes=boxes)


# --------------------------------------------------------------------------
# Dummy model for pipeline tests (no download, no GPU)
# --------------------------------------------------------------------------
class DummyPVS:
    ckpt = "dummy"

    def predict(self, image, points=None, labels=None, boxes=None, multimask=True, cache_key=None):
        h, w = image.shape[:2]
        yy, xx = np.mgrid[:h, :w]
        objs = []
        if boxes is not None:
            for b in boxes:
                m = (xx >= b[0]) & (xx < b[2]) & (yy >= b[1]) & (yy < b[3])
                objs.append(m)
        else:
            for p, l in zip(points, labels):
                m = np.zeros((h, w), bool)
                for (x, y), lab in zip(p, l):
                    if lab == 1:
                        m |= (xx - x) ** 2 + (yy - y) ** 2 <= (0.05 * min(h, w)) ** 2
                objs.append(m)
        masks = np.stack([np.stack([m, m, m]) for m in objs])
        scores = np.tile(np.array([0.9, 0.8, 0.7]), (len(objs), 1))
        if not multimask:
            masks, scores = masks[:, :1], scores[:, :1]
        return PVSOutput(masks=masks, scores=scores)


class DummyText:
    ckpt = "dummy"

    def predict(self, image, text, mask_threshold=0.5, cache_key=None):
        h, w = image.shape[:2]
        g = image[..., 0]
        m = g > np.percentile(g, 97)
        return TextOutput(masks=m[None], scores=np.array([0.42]),
                          boxes=np.array([[0, 0, w, h]], dtype=float))


def build(kind: str, device: str | None = None, dtype: str = "float32"):
    if kind in {"sam3_pvs", "sam2_pvs", "sam1_pvs", "medsam"}:
        return HFPVS(kind, device=device, dtype=dtype)
    if kind == "sam3_text":
        return Sam3Text(device=device, dtype=dtype)
    if kind == "gdino_sam2":
        return GDinoSam2(device=device)
    if kind == "dummy_pvs":
        return DummyPVS()
    if kind == "dummy_text":
        return DummyText()
    raise ValueError(kind)
