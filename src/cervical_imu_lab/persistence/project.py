"""Deterministic JSON project specification persistence."""

from __future__ import annotations

import json
from pathlib import Path

from cervical_imu_lab.domain import AnalysisConfig, ProjectSpec
from cervical_imu_lab.persistence.hashing import canonical_json


def load_project(path: str | Path, *, resolve_paths: bool = True) -> ProjectSpec:
    source = Path(path).resolve()
    payload = json.loads(source.read_text(encoding="utf-8"))
    config = AnalysisConfig(**payload.get("analysis_config", {}))
    project = ProjectSpec(
        name=str(payload["name"]),
        trial_files=tuple(str(item) for item in payload["trial_files"]),
        geometry_file=str(payload["geometry_file"]),
        base_sensor_id=payload.get("base_sensor_id"),
        analysis_config=config,
        notes=str(payload.get("notes", "")),
        schema_version=str(payload.get("schema_version", "1.0")),
    )
    return project.resolved(source) if resolve_paths else project


def save_project(project: ProjectSpec, path: str | Path) -> Path:
    destination = Path(path).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(canonical_json(project, indent=2) + "\n", encoding="utf-8")
    return destination


__all__ = ["load_project", "save_project"]
