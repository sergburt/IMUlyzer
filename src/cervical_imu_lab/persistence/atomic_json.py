"""Atomic JSON persistence shared by retained scientific exporters."""

import json
import os
import tempfile
from pathlib import Path


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=".json-", dir=path.parent)
    os.close(fd)
    try:
        Path(name).write_text(json.dumps(value, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)
