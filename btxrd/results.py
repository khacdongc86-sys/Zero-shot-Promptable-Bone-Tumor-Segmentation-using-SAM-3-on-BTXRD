"""Helpers to read result CSVs written by scripts/run_eval.py."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

VARIANT_COLS = ["select", "text", "threshold", "mode"]


def saved_variant(df: pd.DataFrame) -> pd.DataFrame:
    """Rows of the variant whose masks were saved in pred_masks/<exp>/.

    run_eval.py saves only the FIRST variant of each experiment
    (point/box: selects[0], usually "score"; text: texts[0], thresholds[0], modes[0]),
    i.e. the variant of the first row in the CSV. Using these rows guarantees that the
    mask drawn on screen is the one the Dice/HD95 numbers belong to.
    """
    if df.empty:
        return df
    first = df.iloc[0]
    keep = pd.Series(True, index=df.index)
    for c in VARIANT_COLS:
        if c in df and pd.notna(first[c]):
            keep &= df[c] == first[c]
    return df[keep].drop_duplicates("image_id")


def variant_label(df: pd.DataFrame) -> str:
    if df.empty:
        return ""
    first = df.iloc[0]
    parts = [f"{c}={first[c]}" for c in VARIANT_COLS if c in df and pd.notna(first[c])]
    return ", ".join(parts)


def load_exp(run: str | Path, exp: str, tumor_only: bool = True) -> pd.DataFrame:
    df = pd.read_csv(Path(run) / f"{exp}.csv")
    return df[df.is_tumor == 1] if tumor_only else df
