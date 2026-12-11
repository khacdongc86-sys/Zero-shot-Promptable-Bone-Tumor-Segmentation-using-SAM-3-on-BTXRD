"""Run zero-shot evaluation experiments defined in a YAML config.

Every experiment writes results/<run>/<exp>.csv with one row per
(image, variant). Runs are resumable: images already in the CSV are skipped.

Usage:
  python scripts/run_eval.py --config configs/main.yaml
  python scripts/run_eval.py --config configs/ablations.yaml --only abl_pt_1pos abl_box_tight
  python scripts/run_eval.py --config configs/main.yaml --status   # only report progress, no model

A model is loaded only if at least one of its experiments still has images to
run, so re-running a finished config is instant and changes no result.
"""
from __future__ import annotations

import argparse
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # less fragmentation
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


def run_text(model, exp: dict, img: np.ndarray, cache_key=None):
    h, w = img.shape[:2]
    res = []
    for text in exp["texts"]:
        out = model.predict(img, text=text, mask_threshold=exp.get("mask_threshold", 0.5),
                            cache_key=cache_key)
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
    ap.add_argument("--status", action="store_true",
                    help="print done / remaining images per experiment and exit (no model is loaded)")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    run_dir = Path(cfg.get("out_dir", "results")) / cfg.get("run_name", Path(args.config).stem)
    seed = int(cfg.get("seed", 42))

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
    if args.only and len(exps) != len(args.only):
        unknown = set(args.only) - {e["name"] for e in exps}
        raise SystemExit(f"unknown experiment(s) in --only: {sorted(unknown)}")

    # ---- what is already done (resume) -------------------------------------
    state = {}
    for exp in exps:
        csv_path = run_dir / f"{exp['name']}.csv"
        done = set(pd.read_csv(csv_path, usecols=["image_id"]).image_id.astype(str)) \
            if csv_path.exists() else set()
        is_text = exp["prompt"] == "text"
        pool = pd.concat([tumors, normals]) if is_text else tumors
        todo_ids = [str(i) for i in pool.image_id if str(i) not in done]
        state[exp["name"]] = {"csv": csv_path, "done": done, "buf": [], "is_text": is_text,
                              "pre": exp.get("preproc", preproc), "n_expected": len(pool),
                              "n_todo": len(todo_ids), "mask_dir": run_dir / "pred_masks" / exp["name"]}

    if args.status:
        print(f"{'experiment':24s} {'model':10s} {'done':>6s} {'expected':>9s} {'remaining':>10s}")
        for exp in exps:
            st = state[exp["name"]]
            print(f"{exp['name']:24s} {exp['model']:10s} {st['n_expected'] - st['n_todo']:6d} "
                  f"{st['n_expected']:9d} {st['n_todo']:10d}")
        print("(expected = tumor images" + (f" (limit {limit})" if limit else "") +
              f" [+ {len(normals)} normal images for text prompts])")
        return

    if not any(st["n_todo"] for st in state.values()):
        print(f"nothing to run: all {len(exps)} experiment(s) of {args.config} are complete in {run_dir} "
              "(no model loaded, results unchanged)")
        return
    setup_logging(run_dir, "run")
    info = env_info()
    log.info("env: %s", info)
    log.info("config: %s", args.config)
    stem = Path(args.config).stem
    sfx = "" if stem == run_dir.name else f"_{stem}"   # extra_baselines.yaml shares results/main
    (run_dir / f"config_used{sfx}.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    (run_dir / f"env{sfx}.json").write_text(json.dumps(info, indent=2), encoding="utf-8")

    by_model: dict[str, list] = {}
    for e in exps:
        by_model.setdefault(e["model"], []).append(e)

    for kind, all_exps in by_model.items():
        group = [e for e in all_exps if state[e["name"]]["n_todo"]]
        for e in all_exps:
            log.info("[%s] %d/%d images already done", e["name"],
                     state[e["name"]]["n_expected"] - state[e["name"]]["n_todo"], state[e["name"]]["n_expected"])
        if not group:
            log.info("model %s: all experiments complete, not loaded", kind)
            continue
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
        if cfg.get("save_masks"):
            for e in group:
                state[e["name"]]["mask_dir"].mkdir(parents=True, exist_ok=True)
        # ---- image-outer loop: each image is encoded ONCE per model and the cached
        # embedding is reused by every experiment of this model (big speed-up) ----
        any_text = any(state[e["name"]]["is_text"] for e in group)
        pool = pd.concat([tumors, normals]) if any_text else tumors
        need = lambda r: [e for e in group if str(r.image_id) not in state[e["name"]]["done"]
                          and (r.is_tumor == 1 or state[e["name"]]["is_text"])]
        todo = [r for _, r in pool.iterrows() if need(r)]
        log.info("[%s] %d images x %d experiments to run", kind, len(todo), len(group))
        seed_all(seed)
        t_grp = time.time()
        for n_img, r in enumerate(todo, 1):
            iid = str(r.image_id)
            gray = D.load_gray(r.img_path)
            imgs = {}
            if r.has_mask == 1:
                inst = cv2.imread(r.mask_path, cv2.IMREAD_UNCHANGED)
                gt_inst = P.instance_masks(inst)
                gt = inst > 0
            else:
                gt_inst, gt = [], np.zeros(gray.shape, bool)
            for exp in need(r):
                st = state[exp["name"]]
                pre = st["pre"]
                if pre not in imgs:
                    imgs[pre] = D.to_rgb(gray, pre)
                img = imgs[pre]
                rng = np.random.default_rng(seed + zlib.crc32(iid.encode()))  # deterministic per image
                t1 = time.time()
                try:
                    if st["is_text"]:
                        outs = run_text(model, exp, img, cache_key=(iid, pre))
                    else:
                        outs = run_pvs(model, exp, img, gt_inst, rng, cache_key=(iid, pre))
                except Exception as ex:  # keep going, but log it
                    log.exception("[%s] %s failed: %s", exp["name"], iid, ex)
                    continue
                dt = time.time() - t1
                for vi, (variant, pred, extra) in enumerate(outs):
                    m = seg_metrics(pred, gt)
                    st["buf"].append({"exp": exp["name"], "model": kind, "prompt_type": exp["prompt"],
                                      "image_id": iid, "is_tumor": int(r.is_tumor), "preproc": pre,
                                      "time_s": dt / len(outs), **variant, **m, **extra})
                    # only the FIRST variant's mask is saved (point/box: selects[0];
                    # text: texts[0], thresholds[0], modes[0])
                    if cfg.get("save_masks") and vi == 0 and pred.any():
                        cv2.imwrite(str(st["mask_dir"] / f"{iid}.png"), pred.astype(np.uint8) * 255)
            if n_img % 20 == 0 or n_img == len(todo):
                for e in group:
                    st = state[e["name"]]
                    if st["buf"]:
                        pd.DataFrame(st["buf"]).to_csv(st["csv"], mode="a", header=not st["csv"].exists(),
                                                       index=False)
                        st["buf"] = []
                el = time.time() - t_grp
                log.info("[%s] %d/%d images | %.2fs/img (all exps) | ETA %.0f min", kind, n_img, len(todo),
                         el / n_img, el / n_img * (len(todo) - n_img) / 60)
        for exp in group:
            csv_path = state[exp["name"]]["csv"]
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
