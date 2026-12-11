"""Number of parameters of each model wrapper (for the complexity table of the report).

First looks for the counts logged by run_eval.py ("<kind> parameters: ...M") in
results/*/run_*.log; models not found there are loaded (CPU is enough) and counted.

  python scripts/count_params.py --models sam3_pvs sam3_text sam2_pvs
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def from_logs(results: str) -> dict[str, float]:
    found = {}
    for f in sorted(Path(results).glob("*/run_*.log")):
        for m in re.finditer(r"INFO (\S+) parameters: ([\d.]+)M", f.read_text(encoding="utf-8", errors="ignore")):
            found[m.group(1)] = float(m.group(2))
    return found


def count(kind: str, device: str) -> float:
    from btxrd import models as M
    model = M.build(kind, device=device, dtype="float32")
    n = 0
    for attr in ("model", "det", "sam"):
        sub = getattr(model, attr, None)
        sub = getattr(sub, "model", sub)
        if hasattr(sub, "parameters"):
            n += sum(p.numel() for p in sub.parameters())
    return n / 1e6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["sam3_pvs", "sam3_text", "sam2_pvs"])
    ap.add_argument("--results", default="results")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    logged = from_logs(args.results)
    print("| Model wrapper | Parameters | Source |\n|---|---|---|")
    for k in args.models:
        if k in logged:
            print(f"| {k} | {logged[k]:.1f}M | run log |")
        else:
            print(f"| {k} | {count(k, args.device):.1f}M | counted now |")


if __name__ == "__main__":
    main()
