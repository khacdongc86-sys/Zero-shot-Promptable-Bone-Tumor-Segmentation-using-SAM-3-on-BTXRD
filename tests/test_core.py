"""Unit tests (no GPU, no downloads):  python -m pytest -q tests  (or python tests/test_core.py)"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from btxrd import data as D, difficulty as F, metrics as Mt, prompts as P  # noqa: E402


def disk(h, w, cy, cx, r):
    yy, xx = np.mgrid[:h, :w]
    return (yy - cy) ** 2 + (xx - cx) ** 2 <= r ** 2


def test_metrics_identity_and_empty():
    g = disk(100, 100, 50, 50, 20)
    m = Mt.seg_metrics(g, g)
    assert m["dice"] == 1 and m["iou"] == 1 and m["hd95"] == 0
    e = Mt.seg_metrics(np.zeros_like(g), g)
    assert e["dice"] == 0 and e["empty_pred"] == 1 and np.isclose(e["hd95"], np.hypot(100, 100))
    z = Mt.seg_metrics(np.zeros_like(g), np.zeros_like(g))
    assert z["dice"] == 1 and z["hd95"] == 0


def test_metrics_known_values():
    g = np.zeros((50, 50), bool); g[10:20, 10:20] = True          # 100 px
    p = np.zeros((50, 50), bool); p[10:20, 15:25] = True          # 100 px, overlap 50
    m = Mt.seg_metrics(p, g)
    assert np.isclose(m["dice"], 0.5) and np.isclose(m["iou"], 50 / 150)
    assert np.isclose(m["precision"], 0.5) and np.isclose(m["recall"], 0.5)
    assert np.isclose(m["hd95"], 5.0)                              # shifted by 5 px


def test_hd95_shift():
    g = disk(200, 200, 100, 100, 30)
    p = disk(200, 200, 100, 110, 30)
    assert 8 <= Mt.hd95(p, g) <= 10.5


def test_point_inside_concave():
    m = np.zeros((100, 100), bool); m[10:90, 10:30] = True; m[70:90, 10:90] = True   # L-shape
    pts, lab = P.point_prompts(m, n_pos=3, n_neg=2, rng=np.random.default_rng(0))
    assert lab.tolist() == [1, 1, 1, 0, 0]
    for (x, y), l in zip(pts, lab):
        assert m[int(y), int(x)] == (l == 1)


def test_box_perturb():
    b = np.array([10, 10, 30, 50], np.float32)
    e = P.perturb_box(b, (100, 100), expand=0.1)
    assert np.allclose(e, [8, 6, 32, 54])
    c = P.perturb_box(b, (40, 40), expand=1.0)
    assert c.min() >= 0 and c[2] <= 40 and c[3] <= 40


def test_labelme_parse():
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "IMG1.json"
        json.dump({"imageHeight": 60, "imageWidth": 80, "shapes": [
            {"label": "osteosarcoma", "shape_type": "polygon", "points": [[10, 10], [30, 10], [30, 30], [10, 30]]},
            {"label": "osteosarcoma", "shape_type": "rectangle", "points": [[9, 9], [31, 31]]},
            {"label": "osteosarcoma", "shape_type": "rectangle", "points": [[50, 40], [70, 55]]}]}, open(p, "w"))
        a = D.parse_labelme(p)
        assert len(a.instances) == 2 and a.instances[0].bbox is not None and a.instances[1].polygon is None
        inst = D.rasterize(a)
        assert inst.max() == 1 and 380 < (inst == 1).sum() < 460


def test_difficulty_runs():
    g = np.full((200, 200), 40, np.uint8); g[:, 70:130] = 180
    m = disk(200, 200, 100, 125, 15)   # touches cortex
    f = F.all_features(g, m)
    for k in ["rel_area_pct", "edge_contrast", "cortex_frac", "juxtacortical"]:
        assert k in f
    c = disk(200, 200, 100, 100, 8)    # central lesion
    assert F.cortex_features(g, m)["cortex_frac"] > F.cortex_features(g, c)["cortex_frac"]



def test_saved_variant_matches_first_rows():
    import pandas as pd
    from btxrd.results import saved_variant
    df = pd.DataFrame({"image_id": ["a", "a", "b", "b"], "is_tumor": 1,
                       "text": ["t", "t", "t", "t"], "threshold": [0.1, 0.3, 0.1, 0.3],
                       "mode": ["all", "all", "all", "all"], "dice": [0.1, 0.2, 0.3, 0.4]})
    s = saved_variant(df)
    assert list(s.image_id) == ["a", "b"] and (s.threshold == 0.1).all()
    pv = pd.DataFrame({"image_id": ["a", "a"], "is_tumor": 1, "select": ["score", "oracle"], "dice": [0.3, 0.9]})
    assert saved_variant(pv).dice.tolist() == [0.3]

if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
