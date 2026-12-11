"""Aggregate result CSVs into report-ready tables and figures.

Outputs (in <run_dir>/summary/):
  main_table.md / .csv        mean±std, median, 95% bootstrap CI, failure rate
  strata_<factor>.md          Dice/HD95 per size / boundary / cortex / subtype ...
  failure_factors.md          Spearman correlations + multivariable logistic
                              regression of failure (Dice < 0.5)
  text_sweep.md               text prompt × threshold × mode (+ FP on normals)
  wilcoxon.md                 paired tests SAM 3 vs baselines
  fig_*.png                   figures for the report/slides

Usage:
  python scripts/summarize.py --runs results/main results/ablations \
      --index data/processed/index.csv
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
from scipy import stats          # noqa: E402
from scipy.optimize import minimize  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

FAIL_DICE = 0.5
VARIANT_COLS = ["select", "text", "threshold", "mode"]
# fixed categorical order (validated palette, slots 1-3 + neutral)
COLORS = {"point": "#257de0", "box": "#f47230", "text": "#00b894", "box+point": "#6a4ce2"}
GRAY = "#666666"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#bbbbbb", "axes.grid": True, "grid.color": "#eeeeee",
                     "grid.linewidth": 0.8, "font.size": 10, "axes.titlesize": 11,
                     "axes.labelcolor": "#191919", "xtick.color": GRAY, "ytick.color": GRAY})


def load_runs(runs: list[str]) -> pd.DataFrame:
    dfs = []
    for r in runs:
        for f in sorted(Path(r).glob("*.csv")):
            d = pd.read_csv(f)
            d["run"] = Path(r).name
            dfs.append(d)
    if not dfs:
        raise SystemExit(f"no CSV found in {runs}")
    df = pd.concat(dfs, ignore_index=True)
    for c in VARIANT_COLS:
        if c not in df:
            df[c] = np.nan
    # "score" is the default and is not shown; "first" is shown unless it is the
    # only selection the experiment has (multimask=False) -> no two variants share a name
    n_sel = df.groupby("exp")["select"].nunique(dropna=True).to_dict()

    def vname(r):
        parts = [r.exp]
        if isinstance(r.text, str):
            parts.append(f'"{r.text}"')
        if pd.notna(r.threshold):
            parts.append(f"t={r.threshold:g}")
        if isinstance(r["mode"], str) and r["mode"] != "all":
            parts.append(r["mode"])
        if isinstance(r.select, str) and r.select != "score" and \
                not (r.select == "first" and n_sel.get(r.exp, 1) == 1):
            parts.append(f"sel={r.select}")
        return " ".join(parts)
    df["variant"] = df.apply(vname, axis=1)
    return df


def boot_ci(x: np.ndarray, n: int = 2000, seed: int = 0) -> tuple[float, float]:
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    means = rng.choice(x, (n, len(x)), replace=True).mean(1)
    return tuple(np.percentile(means, [2.5, 97.5]))


def fmt(m, s=None, nd=3):
    return f"{m:.{nd}f}" if s is None else f"{m:.{nd}f} ± {s:.{nd}f}"


def main_table(t: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (v, pt, model), g in t.groupby(["variant", "prompt_type", "model"], sort=False):
        lo, hi = boot_ci(g.dice.values)
        rows.append({
            "Variant": v, "Model": model, "Prompt": pt, "n": len(g),
            "Dice": fmt(g.dice.mean(), g.dice.std()), "Dice 95% CI": f"[{lo:.3f}, {hi:.3f}]",
            "Dice median": fmt(g.dice.median()),
            "IoU": fmt(g.iou.mean(), g.iou.std()),
            "Precision": fmt(g.precision.mean(), g.precision.std()),
            "Recall": fmt(g.recall.mean(), g.recall.std()),
            "HD95 (px)": fmt(g.hd95.mean(), g.hd95.std(), 1),
            "HD95 median (px)": fmt(g.hd95.median(), nd=1),
            "HD95 (% diag)": fmt(g.hd95_norm.mean(), nd=2),
            "Fail% (Dice<0.5)": f"{100 * (g.dice < FAIL_DICE).mean():.1f}",
            "Empty%": f"{100 * g.empty_pred.mean():.1f}",
            "s/img": f"{g.time_s.mean():.3f}" if "time_s" in g else "",
            "_dice": g.dice.mean(),
        })
    return pd.DataFrame(rows)


def add_strata(t: pd.DataFrame) -> pd.DataFrame:
    t = t.copy()
    if "rel_area_pct" in t:
        q = t.drop_duplicates("image_id").rel_area_pct.quantile([1 / 3, 2 / 3]).values
        t["size_bin"] = pd.cut(t.rel_area_pct, [-np.inf, q[0], q[1], np.inf],
                               labels=[f"small (<{q[0]:.2f}%)", "medium", f"large (>{q[1]:.2f}%)"])
        t["size_fixed"] = pd.cut(t.rel_area_pct, [-np.inf, 0.5, 2, 5, np.inf],
                                 labels=["<0.5%", "0.5-2%", "2-5%", ">5%"])
    if "edge_contrast" in t:
        q = t.drop_duplicates("image_id").edge_contrast.quantile([1 / 3, 2 / 3]).values
        t["boundary_bin"] = pd.cut(t.edge_contrast, [-np.inf, q[0], q[1], np.inf],
                                   labels=["blurry (low contrast)", "medium", "sharp"])
    if "juxtacortical" in t:
        t["cortex_bin"] = t.juxtacortical.map({1: "juxtacortical", 0: "intramedullary/central"})
    if "malignant" in t:
        t["malignancy"] = np.where(t.malignant.fillna(0) > 0.5, "malignant", "benign")
    if "n_inst" in t:
        t["multiplicity"] = np.where(t.n_inst > 1, "multi-lesion", "single")
    if "subtype" in t:
        t["subtype"] = t.subtype.fillna("").replace("", "unknown")
    if "view" in t:
        t["view"] = t.view.fillna("").replace("", "unknown")
    return t


def strata_table(t: pd.DataFrame, factor: str, variants: list[str]) -> pd.DataFrame:
    sub = t[t.variant.isin(variants)]
    g = sub.groupby([factor, "variant"], observed=True)
    out = g.agg(n=("dice", "size"), Dice=("dice", "mean"), IoU=("iou", "mean"),
                Recall=("recall", "mean"), HD95=("hd95", "median"),
                Fail=("dice", lambda x: 100 * (x < FAIL_DICE).mean())).reset_index()
    out["Dice"] = out.Dice.round(3)
    out["IoU"] = out.IoU.round(3)
    out["Recall"] = out.Recall.round(3)
    out["HD95"] = out.HD95.round(1)
    out["Fail"] = out.Fail.round(1)
    out = out.rename(columns={"HD95": "HD95 median", "Fail": "Fail%"})
    # Kruskal-Wallis across strata, per variant
    notes = []
    for v in variants:
        groups = [x.dice.values for _, x in sub[sub.variant == v].groupby(factor, observed=True) if len(x) > 1]
        if len(groups) > 1:
            h, p = stats.kruskal(*groups)
            notes.append(f"{v}: Kruskal-Wallis H={h:.2f}, p={p:.2e}")
    return out, notes


def logistic(X: np.ndarray, y: np.ndarray):
    X = np.column_stack([np.ones(len(X)), X])
    def nll(b):
        z = X @ b
        return np.sum(np.logaddexp(0, z) - y * z) + 1e-3 * np.sum(b[1:] ** 2)
    res = minimize(nll, np.zeros(X.shape[1]), method="BFGS")
    cov = res.hess_inv if hasattr(res, "hess_inv") else np.eye(X.shape[1])
    se = np.sqrt(np.clip(np.diag(cov), 1e-12, None))
    return res.x, se


def failure_factors(t: pd.DataFrame, variants: list[str]) -> str:
    lines = ["# Yếu tố liên quan tới thất bại (Dice < 0.5)\n"]
    feats = [("log10(rel_area_pct)", lambda d: np.log10(d.rel_area_pct.clip(lower=1e-4))),
             ("edge_contrast", lambda d: d.edge_contrast),
             ("edge_gradient", lambda d: d.edge_gradient),
             ("cortex_frac", lambda d: d.cortex_frac),
             ("outside_frac", lambda d: d.outside_frac)]
    for v in variants:
        d = t[t.variant == v].dropna(subset=["rel_area_pct", "edge_contrast", "cortex_frac"])
        if len(d) < 20:
            continue
        lines.append(f"\n## {v} (n={len(d)}, fail rate {100 * (d.dice < FAIL_DICE).mean():.1f}%)\n")
        lines.append("| Feature | Spearman ρ vs Dice | p |\n|---|---|---|")
        X = []
        for name, f in feats:
            x = f(d).values
            rho, p = stats.spearmanr(x, d.dice.values, nan_policy="omit")
            lines.append(f"| {name} | {rho:.3f} | {p:.2e} |")
            X.append(x)
        X = np.column_stack(X[:3] + [d.juxtacortical.values])
        mu, sd = np.nanmean(X, 0), np.nanstd(X, 0) + 1e-9
        Xs = (X - mu) / sd
        y = (d.dice.values < FAIL_DICE).astype(float)
        if 0 < y.sum() < len(y):
            b, se = logistic(Xs, y)
            lines.append("\nLogistic regression (standardised features), outcome = failure:\n")
            lines.append("| Feature | OR per 1 SD | 95% CI |\n|---|---|---|")
            for i, name in enumerate(["log10(rel_area)", "edge_contrast", "edge_gradient", "juxtacortical"]):
                lo, hi = np.exp(b[i + 1] - 1.96 * se[i + 1]), np.exp(b[i + 1] + 1.96 * se[i + 1])
                lines.append(f"| {name} | {np.exp(b[i + 1]):.2f} | [{lo:.2f}, {hi:.2f}] |")
    return "\n".join(lines)


def wilcoxon_pairs(t: pd.DataFrame, pairs: list[tuple[str, str]]) -> str:
    lines = ["| A | B | n | mean ΔDice (A−B) | Wilcoxon p |", "|---|---|---|---|---|"]
    for a, b in pairs:
        da = t[t.variant == a].groupby("image_id").dice.mean()   # 1 value per image
        db = t[t.variant == b].groupby("image_id").dice.mean()
        common = da.index.intersection(db.index)
        if len(common) < 5:
            continue
        diff = da[common] - db[common]
        p = stats.wilcoxon(da[common], db[common]).pvalue if (diff != 0).any() else 1.0
        lines.append(f"| {a} | {b} | {len(common)} | {diff.mean():+.3f} | {p:.2e} |")
    return "\n".join(lines)


def to_md(df: pd.DataFrame) -> str:
    cols = [c for c in df.columns if not c.startswith("_")]
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df[cols].iterrows():
        out.append("| " + " | ".join(str(x) for x in r.values) + " |")
    return "\n".join(out)


# --------------------------------------------------------------------------
def fig_dice_vs_size(t, variants, path):
    fig, ax = plt.subplots(figsize=(6.4, 4))
    for v in variants:
        d = t[t.variant == v]
        pt = d.prompt_type.iloc[0]
        ax.scatter(d.rel_area_pct, d.dice, s=9, alpha=0.35, color=COLORS.get(pt, GRAY), label=v,
                   edgecolors="none")
        # running median
        bins = np.logspace(np.log10(max(d.rel_area_pct.min(), 1e-3)), np.log10(d.rel_area_pct.max()), 12)
        mid, med = [], []
        for lo, hi in zip(bins[:-1], bins[1:]):
            s = d[(d.rel_area_pct >= lo) & (d.rel_area_pct < hi)].dice
            if len(s) >= 5:
                mid.append(np.sqrt(lo * hi)); med.append(s.median())
        ax.plot(mid, med, color=COLORS.get(pt, GRAY), lw=2)
    ax.set_xscale("log")
    ax.set_xlabel("Diện tích khối u (% diện tích ảnh, thang log)")
    ax.set_ylabel("Dice")
    ax.set_ylim(-0.02, 1.02)
    ax.axhline(FAIL_DICE, color=GRAY, lw=0.8, ls="--")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.set_title("Dice theo kích thước tổn thương (đường = trung vị trượt)")
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def fig_strata_box(t, factor, variants, path, title):
    sub = t[t.variant.isin(variants)].dropna(subset=[factor])
    levels = [l for l in (sub[factor].cat.categories if hasattr(sub[factor], "cat") else sorted(sub[factor].unique()))
              if (sub[factor] == l).any()]
    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    w = 0.8 / len(variants)
    for i, v in enumerate(variants):
        data = [sub[(sub.variant == v) & (sub[factor] == l)].dice.values for l in levels]
        pos = np.arange(len(levels)) + (i - (len(variants) - 1) / 2) * w
        col = COLORS.get(sub[sub.variant == v].prompt_type.iloc[0], GRAY)
        bp = ax.boxplot(data, positions=pos, widths=w * 0.85, patch_artist=True, showfliers=False,
                        medianprops=dict(color="#191919", lw=1.2))
        for b in bp["boxes"]:
            b.set(facecolor=col, alpha=0.75, edgecolor="white", linewidth=1)
        ax.plot([], [], color=col, lw=6, alpha=0.75, label=v)
    ax.set_xticks(np.arange(len(levels)), levels, fontsize=8)
    ax.set_ylabel("Dice"); ax.set_ylim(-0.02, 1.02)
    ax.legend(frameon=False, fontsize=8, ncol=len(variants), loc="upper center", bbox_to_anchor=(0.5, -0.12))
    ax.set_title(title)
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def fig_text_sweep(t, normals, path):
    d = t[(t.prompt_type == "text") & (t["mode"].fillna("all") == "all")]
    if d.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.4))
    palette = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
    for i, ((exp, text), g) in enumerate(d.groupby(["exp", "text"])):
        s = g.groupby("threshold").dice.mean()
        axes[0].plot(s.index, s.values, marker="o", ms=4, lw=2, color=palette[i % 8], label=f"{exp}: {text}")
        if normals is not None and not normals.empty:
            n = normals[(normals.exp == exp) & (normals.text == text) & (normals["mode"].fillna("all") == "all")]
            if not n.empty:
                fp = n.groupby("threshold").empty_pred.apply(lambda x: 100 * (1 - x.mean()))
                axes[1].plot(fp.index, fp.values, marker="o", ms=4, lw=2, color=palette[i % 8])
    axes[0].set_xlabel("Ngưỡng confidence"); axes[0].set_ylabel("Dice trung bình (ảnh có u)")
    axes[1].set_xlabel("Ngưỡng confidence"); axes[1].set_ylabel("% ảnh bình thường bị dự đoán có u")
    axes[0].legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--index", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--focus", nargs="*", default=None,
                    help="variants used for strata/failure analysis (default: best of each prompt type for sam3)")
    ap.add_argument("--pairs", nargs="*", default=None, help="A::B pairs for Wilcoxon")
    args = ap.parse_args()

    out = Path(args.out or Path(args.runs[0]) / "summary")
    out.mkdir(parents=True, exist_ok=True)
    df = load_runs(args.runs)
    idx = pd.read_csv(args.index)
    feat_cols = [c for c in idx.columns if c not in df.columns or c == "image_id"]
    df = df.merge(idx[feat_cols], on="image_id", how="left")
    tum = add_strata(df[df.is_tumor == 1])
    normals = df[df.is_tumor == 0]

    mt = main_table(tum)
    (out / "main_table.md").write_text(to_md(mt), encoding="utf-8")
    mt.drop(columns=["_dice"]).to_csv(out / "main_table.csv", index=False)
    print(to_md(mt))

    if args.focus:
        focus = args.focus
    else:  # best SAM 3 variant per prompt type
        s3 = mt[mt.Model.str.startswith("sam3") & ~mt.Variant.str.contains("sel=")]   # what the model really outputs, not oracle
        if s3.empty:
            s3 = mt
        focus = s3.sort_values("_dice", ascending=False).groupby("Prompt").head(1).Variant.tolist()
    print("focus variants:", focus)

    for factor, title in [("size_bin", "Dice theo nhóm kích thước (tertile)"),
                          ("size_fixed", "Dice theo nhóm kích thước (ngưỡng cố định)"),
                          ("boundary_bin", "Dice theo độ rõ ranh giới"),
                          ("cortex_bin", "Dice theo vị trí so với vỏ xương (heuristic)"),
                          ("subtype", "Dice theo loại u"), ("malignancy", "Lành / ác tính"),
                          ("view", "Dice theo tư thế chụp"), ("multiplicity", "Một / nhiều tổn thương")]:
        if factor not in tum:
            continue
        tab, notes = strata_table(tum, factor, focus)
        (out / f"strata_{factor}.md").write_text(to_md(tab) + "\n\n" + "\n".join(f"- {n}" for n in notes),
                                                 encoding="utf-8")
        if factor in {"size_bin", "boundary_bin", "cortex_bin"}:
            fig_strata_box(tum, factor, focus, out / f"fig_{factor}.png", title)

    if "rel_area_pct" in tum:
        fig_dice_vs_size(tum, focus, out / "fig_dice_vs_size.png")
        (out / "failure_factors.md").write_text(failure_factors(tum, focus), encoding="utf-8")

    # text sweep
    tx = tum[tum.prompt_type == "text"]
    if not tx.empty:
        rows = []
        for keys, g in tx.groupby(["exp", "text", "threshold", "mode"], dropna=False):
            n = normals[(normals.exp == keys[0]) & (normals.text == keys[1]) &
                        (normals.threshold == keys[2]) & (normals["mode"] == keys[3])]
            rows.append({"exp": keys[0], "text": keys[1], "thr": keys[2], "mode": keys[3],
                         "Dice": round(g.dice.mean(), 3), "IoU": round(g.iou.mean(), 3),
                         "Precision": round(g.precision.mean(), 3), "Recall": round(g.recall.mean(), 3),
                         "Detected% (tumor imgs)": round(100 * (1 - g.empty_pred.mean()), 1),
                         "FP% (normal imgs)": round(100 * (1 - n.empty_pred.mean()), 1) if len(n) else ""})
        (out / "text_sweep.md").write_text(to_md(pd.DataFrame(rows)), encoding="utf-8")
        fig_text_sweep(tum, normals, out / "fig_text_sweep.png")

    if args.pairs:
        pairs = [tuple(p.split("::")) for p in args.pairs]
        (out / "wilcoxon.md").write_text(wilcoxon_pairs(tum, pairs), encoding="utf-8")
    print("saved ->", out)


if __name__ == "__main__":
    main()
