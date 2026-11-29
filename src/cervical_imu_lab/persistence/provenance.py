"""Run provenance construction."""

from __future__ import annotations

import platform
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from cervical_imu_lab import __version__
from cervical_imu_lab.domain import (
    AnalysisConfig,
    CalibrationResult,
    RunProvenance,
    SensorGeometry,
    TrialRecording,
)
from cervical_imu_lab.persistence.hashing import hash_object


def build_provenance(
    recording: TrialRecording,
    geometry: SensorGeometry,
    config: AnalysisConfig,
    calibration: CalibrationResult,
    *,
    deterministic: bool = False,
) -> RunProvenance:
    # Preserve legacy workbook provenance byte-for-byte, but never describe
    # video-derived/in-memory metric geometry as a workbook that was not used.
    source_suffix = Path(geometry.source_path).suffix.casefold() if geometry.source_path else ""
    geometry_source_key = (
        "coordinate_workbook" if source_suffix in {".xlsx", ".xlsm", ".xls"} else "initial_geometry"
    )
    source_hashes = {
        "trial_csv": recording.source_sha256,
        geometry_source_key: geometry.source_sha256,
    }
    configuration_hash = hash_object(config)
    calibration_hash = hash_object(calibration)
    run_id = hash_object(
        {
            "schema": "1.0",
            "sources": source_hashes,
            "configuration": configuration_hash,
            "calibration": calibration_hash,
        }
    )[:24]
    created = (
        "1970-01-01T00:00:00Z"
        if deterministic
        else datetime.now(UTC).isoformat().replace("+00:00", "Z")
    )
    return RunProvenance(
        run_id=run_id,
        schema_version="1.0",
        software_version=__version__,
        source_hashes=source_hashes,
        configuration_hash=configuration_hash,
        calibration_hash=calibration_hash,
        created_utc=created,
        environment={
            "python": platform.python_version(),
            "numpy": np.__version__,
            "platform": platform.platform(),
        },
        scientific_scope=(
            "external sensor-centre sagittal curve relative to C7 placement metadata; "
            "not imaging-verified anatomy or a clinically validated measurement"
        ),
    )
