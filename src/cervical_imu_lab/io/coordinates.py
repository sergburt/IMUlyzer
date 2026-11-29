"""Initial external sensor-coordinate workbook import."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from cervical_imu_lab.domain import SensorCoordinate, SensorGeometry

_ALIASES = {
    "sensor_number": {"sensor_number", "sensor number", "number", "sensor"},
    "sensor_id": {"sensor_designator", "sensor designator", "sensor_id", "sensor id", "designator"},
    "placement": {"vertebrae_placement", "vertebrae placement", "placement", "vertebra"},
    "x": {"x", "x_mm", "x [mm]", "x(mm)"},
    "y": {"y", "y_mm", "y [mm]", "y(mm)"},
    "description": {"description", "sensor_description", "sensor description"},
}


def load_sensor_geometry(
    path: str | Path,
    *,
    base_sensor_id: str | None = None,
    sheet_name: str | None = None,
) -> SensorGeometry:
    """Load ordered sensor centres from an XLSX workbook in millimetres.

    The workbook order is preserved.  If no base is supplied, the final row is
    used as the open-curve base; callers should set this explicitly for new
    experiments rather than relying on that compatibility default.
    """

    try:
        import openpyxl
    except ImportError as exc:  # pragma: no cover - exercised in minimal installations
        raise RuntimeError("openpyxl is required to import coordinate workbooks") from exc

    source = Path(path).resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    workbook = openpyxl.load_workbook(source, read_only=True, data_only=True)
    try:
        sheet = workbook[sheet_name] if sheet_name else workbook.active
        rows = list(sheet.iter_rows(values_only=True))
    finally:
        workbook.close()
    if not rows:
        raise ValueError("coordinate workbook is empty")

    headers = [_normalize_header(value) for value in rows[0]]
    indexes = {
        logical: _find_header(headers, aliases, required=logical != "description")
        for logical, aliases in _ALIASES.items()
    }
    coordinates: list[SensorCoordinate] = []
    for row_number, row in enumerate(rows[1:], start=2):
        if not row or all(value is None or str(value).strip() == "" for value in row):
            continue
        try:
            sensor_number = int(_cell(row, indexes["sensor_number"]))
            sensor_id = str(_cell(row, indexes["sensor_id"])).strip()
            placement = str(_cell(row, indexes["placement"])).strip()
            x_mm = float(_cell(row, indexes["x"]))
            y_mm = float(_cell(row, indexes["y"]))
            description_value = _cell(row, indexes["description"], default="")
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid coordinate workbook row {row_number}") from exc
        coordinates.append(
            SensorCoordinate(
                sensor_number=sensor_number,
                sensor_id=sensor_id,
                vertebrae_placement=placement,
                x_mm=x_mm,
                y_mm=y_mm,
                description=str(description_value or "").strip(),
            )
        )
    if not coordinates:
        raise ValueError("coordinate workbook has no sensor rows")
    selected_base = base_sensor_id or coordinates[-1].sensor_id
    return SensorGeometry(
        coordinates=tuple(coordinates),
        base_sensor_id=selected_base,
        source_path=str(source),
        source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
    )


def _normalize_header(value: Any) -> str:
    return " ".join(str(value or "").strip().lower().replace("-", "_").split())


def _find_header(headers: list[str], aliases: set[str], *, required: bool) -> int | None:
    normalized_aliases = {_normalize_header(alias) for alias in aliases}
    for index, header in enumerate(headers):
        if header in normalized_aliases:
            return index
    if required:
        raise ValueError(f"missing coordinate column; expected one of {sorted(aliases)}")
    return None


def _cell(row: tuple[Any, ...], index: int | None, *, default: Any = None) -> Any:
    if index is None or index >= len(row):
        return default
    return row[index]

