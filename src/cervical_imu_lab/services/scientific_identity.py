"""Stable scientific-result and figure identities, including legacy saved contracts."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

import numpy as np

from cervical_imu_lab.loading_diagnostics import loading_stage
from cervical_imu_lab.persistence.canonical_json import canonical_json_sha256

from .models import RunResult
from .preview_snapshot import checkpoint as _preview_checkpoint


def _canonical_sha256(payload: Mapping[str, Any]) -> str:
    from .preview_snapshot import scoped_json_sha256

    with loading_stage("Canonicalize Publication identity data", nested_only=True):
        value = _json_value(payload)
    scoped = scoped_json_sha256(value)
    if scoped is not None:
        return scoped
    return canonical_json_sha256(value)


def _result_sha256(result: RunResult) -> str:
    """Bind the figure specification to every plotted or selection-relevant value."""
    from .preview_snapshot import memoized
    from .session_verification import verified_digest

    return memoized(
        "digests",
        result,
        lambda: verified_digest("stage14.figure_result.v1", result, lambda: _uncached_result_sha256(result)),
    )


def _uncached_result_sha256(result: RunResult) -> str:

    return _canonical_sha256(
        {
            "run_id": result.run_id,
            "mode": result.mode.value,
            "evidence_tier": result.evidence_tier.value,
            "algorithm": [result.algorithm_name, result.algorithm_version],
            "frame": result.frame,
            "units": [result.position_unit, result.angle_unit],
            "time_s": result.time_s,
            "positions": result.positions,
            "orientations_deg": result.orientations_deg,
            "signal_series": result.signal_series,
            "trial_series": result.trial_series,
            "metrics": result.metrics,
            "diagnostics": result.diagnostics,
            "parameters": result.parameters,
            "context": result.context,
            "warnings": result.warnings,
            "arrays": result.arrays,
            "source_hashes": result.source_hashes,
        }
    )


def _write_canonical_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.write_text(
        json.dumps(
            _json_value(payload),
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )


def _json_value(value: Any) -> Any:
    # Preserve canonical JSON bytes, but do not visit every finite NumPy value
    # through dataclass/ABC inspection (millions of calls for native RUN traces).
    kind = type(value)
    if kind in (str, int, bool, type(None)):
        return value
    if kind is float:
        if math.isfinite(value):
            return value
        return {"nonfinite": "nan" if math.isnan(value) else ("+inf" if value > 0 else "-inf")}
    _preview_checkpoint()
    if kind is dict:
        return {str(key): _json_value(item) for key, item in value.items()}
    if kind in (tuple, list):
        return [_json_value(item) for item in value]
    if is_dataclass(value) and not isinstance(value, type):
        return {field.name: _json_value(getattr(value, field.name)) for field in fields(value)}
    if isinstance(value, np.ndarray):
        if value.dtype.kind in "biu" or (value.dtype.kind == "f" and np.isfinite(value).all()):
            return value.tolist()
        return _json_value(value.tolist())
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return {"nonfinite": "nan" if np.isnan(value) else ("+inf" if value > 0 else "-inf")}
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, StrEnum):
        return value.value
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    return value
