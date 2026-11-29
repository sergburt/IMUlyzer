"""Fail closed if known unused GPL-only Qt modules enter an Apache candidate.

Copyright 2026 Sergejs Burtovojs. SPDX-License-Identifier: Apache-2.0
This narrow exclusion check is not a complete licence audit or clearance.
"""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path

TOKENS = ("qtdatavisualization", "qt6datavisualization", "qtvirtualkeyboard", "qt6virtualkeyboard")


def forbidden(name):
    return any(token in name.lower() for token in TOKENS)


def check(root, analysis=None):
    root = Path(root)
    if not root.is_dir():
        raise ValueError("Candidate directory missing")
    hits = [
        p.relative_to(root).as_posix()
        for p in root.rglob("*")
        if p.is_file() and "licensing" not in p.relative_to(root).parts and forbidden(p.name)
    ]
    if analysis is not None:
        from audit_pyinstaller_modules import entries

        records = entries(ast.literal_eval(Path(analysis).read_text(encoding="utf-8")))
        hits.extend(f"frozen:{name}" for name, _, kind in records if kind != "DATA" and forbidden(name))
    if hits:
        raise ValueError(f"GPL-only Qt payload must not ship in the Apache candidate: {sorted(set(hits))}")
    return {
        "known_gpl_qt_exclusions": "PASS",
        "frozen_analysis_checked": analysis is not None,
        "release_cleared": False,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--analysis", type=Path)
    args = parser.parse_args()
    print(json.dumps(check(args.bundle, args.analysis)))
