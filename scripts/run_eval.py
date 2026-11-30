"""Run zero-shot evaluation experiments defined in a YAML config.

Every experiment writes results/<run>/<exp>.csv with one row per
(image, variant). Runs are resumable: images already in the CSV are skipped.

Usage:
  python scripts/run_eval.py --config configs/main.yaml
  python scripts/run_eval.py --config configs/ablations.yaml --only abl_points
"""
from __future__ import annotations

import argparse
import json
import logging
import platform
import random
import sys
import time
import zlib
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from btxrd import data as D             # noqa: E402
from btxrd import models as M           # noqa: E402
from btxrd import prompts as P          # noqa: E402
from btxrd.metrics import seg_metrics   # noqa: E402

log = logging.getLogger("eval")


def setup_logging(run_dir: Path, name: str):
    run_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    fh = logging.FileHandler(run_dir / f"{name}_{stamp}.log", encoding="utf-8")
    sh = logging.StreamHandler(sys.stdout)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for h in (fh, sh):
        h.setFormatter(fmt)
    logging.basicConfig(level=logging.INFO, handlers=[fh, sh], force=True)


def env_info() -> dict:
    info = {"python": platform.python_version(), "platform": platform.platform()}
    try:
        import torch
        info["torch"] = torch.__version__
        info["cuda"] = torch.version.cuda
        info["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    except ImportError:
        info["torch"] = "not installed"
    try:
        import transformers
        info["transformers"] = transformers.__version__
    except ImportError:
        info["transformers"] = "not installed"
    return info


def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


# --------------------------------------------------------------------------
def select_candidates(out: M.PVSOutput, gt_inst: list[np.ndarray], mode: str) -> np.ndarray:
    """Pick one mask per object and return their union."""
    h, w = out.masks.shape[-2:]
    union = np.zeros((h, w), bool)
    for o in range(out.masks.shape[0]):
        if mode == "score":
            j = int(np.argmax(out.scores[o]))
        elif mode == "first":
            j = 0
        elif mode == "oracle":   # upper bound: best candidate w.r.t. GT
            d = [seg_metrics(out.masks[o, c], gt_inst[o])["dice"] for c in range(out.masks.shape[1])]
            j = int(np.argmax(d))
        elif mode == "largest":
            j = int(np.argmax(out.masks[o].reshape(out.masks.shape[1], -1).sum(1)))
        else:
            raise ValueError(mode)
        union |= out.masks[o, j]
    return union


def run_pvs(model, exp: dict, img: np.ndarray, gt_inst: list[np.ndarray], rng, cache_key):
    """Returns list of (variant_dict, pred_mask, extra)."""
    h, w = img.shape[:2]
    kind = exp["prompt"]
    multimask = bool(exp.get("multimask", True))
    if kind == "point":
        pts, labs = [], []
        for m in gt_inst:
            p, l = P.point_prompts(m, n_pos=exp.get("n_pos", 1), n_neg=exp.get("n_neg", 0),
                                   strategy=exp.get("strategy", "center"), rng=rng)
            pts.append(p)
            labs.append(l)
        out = model.predict(img, points=pts, labels=labs, multimask=multimask, cache_key=cache_key)
        prompt_desc = {"points": [p.tolist() for p in pts], "labels": [l.tolist() for l in labs]}
    elif kind == "box":
        boxes = [P.perturb_box(P.tight_box(m), (h, w), exp.get("expand", 0.0),
                               exp.get("jitter", 0.0), rng) for m in gt_inst]
        out = model.predict(img, boxes=boxes, multimask=multimask, cache_key=cache_key)
        prompt_desc = {"boxes": [b.tolist() for b in boxes]}
    elif kind == "box+point":
        boxes = [P.tight_box(m) for m in gt_inst]
        pts, labs = zip(*[P.point_prompts(m, 1, 0, "center", rng) for m in gt_inst])
        out = model.predict(img, points=list(pts), labels=list(labs), boxes=boxes,
                            multimask=multimask, cache_key=cache_key)
        prompt_desc = {"boxes": [b.tolist() for b in boxes], "points": [p.tolist() for p in pts]}
    else:
        raise ValueError(kind)
    res = []
    selects = exp.get("selects", ["score"]) if multimask else ["first"]
    for s in selects:
        pred = select_candidates(out, gt_inst, s)
        res.append(({"select": s}, pred, {"pred_iou_score": float(out.scores.max()),
                                          "prompt": json.dumps(prompt_desc)}))
    return res


def run_text(model, exp: dict, img: np.ndarray):
    h, w = img.shape[:2]
    res = []
    for text in exp["texts"]:
        out = model.predict(img, text=text, mask_threshold=exp.get("mask_threshold", 0.5))
        for thr in exp.get("thresholds", [0.5]):
            for mode in exp.get("modes", ["all"]):
                keep = out.scores >= thr
                if mode == "top1" and len(out.scores):
                    keep = np.zeros_like(keep)
                    keep[int(np.argmax(out.scores))] = True  # always output the best query
                pred = out.masks[keep].any(0) if keep.any() else np.zeros((h, w), bool)
                res.append(({"text": text, "threshold": thr, "mode": mode}, pred,
                            {"n_det": int(keep.sum()),
                             "max_score": float(out.scores.max()) if len(out.scores) else 0.0}))
    return res


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--only", nargs="*", help="run only these experiment names")
    ap.add_argument("--limit", type=int, default=None, help="override: first N images")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    run_dir = Path(cfg.get("out_dir", "results")) / cfg.get("run_name", Path(args.config).stem)
    setup_logging(run_dir, "run")
    seed = int(cfg.get("seed", 42))
    info = env_info()
    log.info("env: %s", info)
    log.info("config: %s", args.config)
    (run_dir / "config_used.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    (run_dir / "env.json").write_text(json.dumps(info, indent=2), encoding="utf-8")

    idx = pd.read_csv(cfg["data"]["index"])
    tumors = idx[(idx.is_tumor == 1) & (idx.has_mask == 1)].sort_values("image_id")
    limit = args.limit if args.limit is not None else cfg["data"].get("limit")
    if limit:
        tumors = tumors.sample(n=min(limit, len(tumors)), random_state=seed).sort_values("image_id")
    n_norm = int(cfg["data"].get("normals_for_text", 0))
    normals = idx[idx.is_tumor == 0].sample(n=min(n_norm, int((idx.is_tumor == 0).sum())),
                                            random_state=seed) if n_norm else idx.iloc[:0]
    preproc = cfg.get("preproc", "none")

    exps = [e for e in cfg["experiments"] if not args.only or e["name"] in args.only]
    by_model: dict[str, list] = {}
    for e in exps:
        by_model.setdefault(e["model"], []).append(e)

    for kind, group in by_model.items():
        log.info("loading model %s for %s", kind, [e["name"] for e in group])
        t0 = time.time()
        model = M.build(kind, device=args.device or cfg.get("device"), dtype=cfg.get("dtype", "float32"))
        log.info("loaded %s (%s) in %.1fs", kind, getattr(model, "ckpt", kind), time.time() - t0)
        n_params = 0
        for attr in ("model", "det", "sam"):
            sub = getattr(model, attr, None)
            sub = getattr(sub, "model", sub)
            if hasattr(sub, "parameters"):
                n_params += sum(p.numel() for p in sub.parameters())
        if n_params:
            log.info("%s parameters: %.1fM", kind, n_params / 1e6)
        for exp in group:
            seed_all(seed)
            csv_path = run_dir / f"{exp['name']}.csv"
            done = set(pd.read_csv(csv_path).image_id.astype(str)) if csv_path.exists() else set()
            is_text = exp["prompt"] == "text"
            todo = pd.concat([tumors, normals]) if is_text else tumors
            todo = todo[~todo.image_id.astype(str).isin(done)]
            log.info("[%s] %d images to do (%d already done)", exp["name"], len(todo), len(done))
            exp_pre = exp.get("preproc", preproc)
            mask_dir = run_dir / "pred_masks" / exp["name"]
            if cfg.get("save_masks"):
                mask_dir.mkdir(parents=True, exist_ok=True)
            buf, t_exp, n_img = [], time.time(), 0
            for _, r in todo.iterrows():
                iid = str(r.image_id)
                rng = np.random.default_rng(seed + zlib.crc32(iid.encode()))  # deterministic per image
                gray = D.load_gray(r.img_path)
                img = D.to_rgb(gray, exp_pre)
                if r.has_mask == 1:
                    inst = cv2.imread(r.mask_path, cv2.IMREAD_UNCHANGED)
                    gt_inst = P.instance_masks(inst)
                    gt = inst > 0
                else:
                    gt_inst, gt = [], np.zeros(gray.shape, bool)
                t1 = time.time()
                try:
                    if is_text:
                        outs = run_text(model, exp, img)
                    else:
                        outs = run_pvs(model, exp, img, gt_inst, rng, cache_key=(iid, exp_pre))
                except Exception as ex:  # keep going, but log it
                    log.exception("[%s] %s failed: %s", exp["name"], iid, ex)
                    continue
                dt = time.time() - t1
                for vi, (variant, pred, extra) in enumerate(outs):
                    m = seg_metrics(pred, gt)
                    row = {"exp": exp["name"], "model": kind, "prompt_type": exp["prompt"],
                           "image_id": iid, "is_tumor": int(r.is_tumor), "preproc": exp_pre,
                           "time_s": dt / len(outs), **variant, **m, **extra}
                    buf.append(row)
                    if cfg.get("save_masks") and vi == 0 and pred.any():
                        cv2.imwrite(str(mask_dir / f"{iid}.png"), pred.astype(np.uint8) * 255)
                n_img += 1
                if len(buf) >= 200:
                    pd.DataFrame(buf).to_csv(csv_path, mode="a", header=not csv_path.exists(), index=False)
                    buf = []
                if n_img % 100 == 0:
                    log.info("[%s] %d/%d images, %.2fs/img", exp["name"], n_img, len(todo),
                             (time.time() - t_exp) / n_img)
            if buf:
                pd.DataFrame(buf).to_csv(csv_path, mode="a", header=not csv_path.exists(), index=False)
            if csv_path.exists():
                df = pd.read_csv(csv_path)
                t = df[df.is_tumor == 1]
                vcols = [c for c in ["select", "text", "threshold", "mode"] if c in t]
                summ = t.groupby(vcols, dropna=False)[["dice", "iou", "hd95"]].mean() if vcols \
                    else t[["dice", "iou", "hd95"]].mean()
                log.info("[%s] done. mean on tumor images:\n%s", exp["name"], summ)
        del model
        try:
            import torch
            torch.cuda.empty_cache()
        except ImportError:
            pass
    log.info("all done -> %s", run_dir)


if __name__ == "__main__":
    main()
