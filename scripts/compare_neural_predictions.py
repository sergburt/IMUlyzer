"""Compare explicit paired synthetic smoke outputs, not study accuracy."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def compare(baseline, candidate, output):
    files = sorted(baseline.glob("*.npz"))
    if not files or {p.name for p in files} != {p.name for p in candidate.glob("*.npz")}:
        raise ValueError("Comparison sets must be nonempty and identical")
    records = []
    for path in files:
        with np.load(path, allow_pickle=False) as before, np.load(candidate / path.name) as after:
            record = {"case": path.stem, "arrays": {}}
            for field in ("tracks", "visible", "confidence"):
                left, right = before[field], after[field]
                record["arrays"][field] = {
                    "identical": bool(np.array_equal(left, right)),
                    "max_absolute_difference": float(
                        np.max(np.abs(left.astype(float) - right.astype(float)))),
                }
            records.append(record)
    report = {"scope": "synthetic prediction comparison only; not full article reproduction",
              "all_identical": all(a["identical"] for r in records for a in r["arrays"].values()),
              "cases": records}
    if output.exists():
        raise FileExistsError("Preserve previous comparison evidence")
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"cases": len(records), "all_identical": report["all_identical"]}))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not compare(args.baseline, args.candidate, args.output)["all_identical"]:
        raise SystemExit("Prediction differences found; comparison is not an equivalence pass")
