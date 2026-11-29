"""Frozen Methods figure specifications, shared investigation/export data and gates."""

from __future__ import annotations

import csv
import json
import shutil
import tempfile
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

from cervical_imu_lab.estimation.comparison_figure_data import (
    ComparisonFigureId,
    adapt_comparison_run_result,
    build_comparison_figure_data,
)
from cervical_imu_lab.estimation.comparison_runner import comparison_result_identity_sha256
from cervical_imu_lab.estimation.comparison_specs import (
    ComparisonFamily,
    GyroscopeBiasPolicy,
    OrientationEstimator,
    canonical_sha256,
)

from .comparison_figure_renderers import render_comparison_figure
from .comparison_registry import comparison_execution_sha256
from .scientific_figures import FigureExportReceipt, PublicationExportMode
from .sensitivity_views import (
    SensitivitySlice,
    SensitivitySummary,
    apply_sensitivity_slice,
    apply_sensitivity_summary,
)

METHODS_FIGURES = {
    "IMU-C1": "Paired processing-dependence summary",
    "IMU-C2": "Phase-resolved method difference",
    "IMU-C3": "Parameter interaction map",
    "IMU-C4": "Trial configuration envelope",
    "IMU-C5": "Sensor-by-phase dependence",
    "IMU-C6": "Gyro-only negative-control drift",
    "IMU-C7": "OfflineVQF bias/rest diagnostics",
    "IMU-C8": "Completion/failure matrix",
    "IMU-C9": "Trial outcomes across parameter configurations",
}


def eligible_configurations(result, figure_id):
    """The same declared factor eligibility in Methods and Publication."""
    if result is None:
        return ()
    manifest = result.manifest
    configs = tuple({item.configuration_sha256: item for item in manifest.comparators}.values())
    if figure_id == "IMU-C2":
        if manifest.reference.orientation is not OrientationEstimator.CAUSAL_VQF_6D:
            return ()
        return tuple(
            item
            for item in configs
            if item.orientation is OrientationEstimator.OFFLINE_VQF_6D
            and item.bias_policy is GyroscopeBiasPolicy.EXTERNAL_STATIC_PREBIAS
        )
    if figure_id in {"IMU-C3", "IMU-C4"}:
        return (
            tuple(item for item in configs if item.grid_cell is not None)
            if (manifest.family is ComparisonFamily.FIXED_PARAMETER_GRID)
            else ()
        )
    if figure_id == "IMU-C6":
        return tuple(
            item
            for item in configs
            if item.orientation is OrientationEstimator.GYRO_ONLY and item.diagnostic_only
        )
    if figure_id == "IMU-C7":
        if manifest.reference.orientation is not OrientationEstimator.OFFLINE_VQF_6D:
            return ()
        return tuple(item for item in configs if item.orientation is OrientationEstimator.OFFLINE_VQF_6D)
    return configs


@dataclass(frozen=True)
class MethodsFigureSpecification:
    figure_id: str
    run_id: str
    result_sha256: str
    manifest_sha256: str
    comparator_ids: tuple[str, ...]
    c2_unit: str
    figure_data_sha256: str
    caption: str = ""
    schema: str = "cervical_imu_lab.methods_publication.v1"
    execution_sha256: str | None = None
    sensitivity_slice: SensitivitySlice | None = None
    sensitivity_summary: str | None = None

    def __post_init__(self):
        if self.sensitivity_summary is not None:
            SensitivitySummary(self.sensitivity_summary)
            if self.figure_id != "IMU-C3":
                raise ValueError("Sensitivity summary requires C3")
        if self.sensitivity_slice is not None and (
            not isinstance(self.sensitivity_slice, SensitivitySlice) or self.figure_id != "IMU-C3"
        ):
            raise ValueError("Sensitivity slices require C3 and a validated selection")
        if self.execution_sha256 is None:
            if self.schema != "cervical_imu_lab.methods_publication.v1":
                raise ValueError("Legacy Methods figure specification requires schema v1")
        elif (
            self.schema != "cervical_imu_lab.methods_publication.v2"
            or not isinstance(self.execution_sha256, str)
            or len(self.execution_sha256) != 64
            or any(item not in "0123456789abcdef" for item in self.execution_sha256)
        ):
            raise ValueError("Receipt-bound Methods figure specification requires v2 and an exact SHA-256")

    def canonical_payload(self):
        payload = {
            "schema": self.schema,
            "figure_id": self.figure_id,
            "run_id": self.run_id,
            "result_sha256": self.result_sha256,
            "manifest_sha256": self.manifest_sha256,
            "comparator_ids": list(self.comparator_ids),
            "c2_unit": self.c2_unit,
            "figure_data_sha256": self.figure_data_sha256,
            "caption": self.caption,
            "interpretation": "configuration dependence / disagreement, not accuracy",
            "clean_publication_allowed": False,
        }
        if self.execution_sha256 is not None:
            payload["execution_sha256"] = self.execution_sha256
        if self.sensitivity_slice is not None:
            payload["sensitivity_slice"] = self.sensitivity_slice.to_dict()
        if self.sensitivity_summary is not None:
            payload["sensitivity_summary"] = self.sensitivity_summary
        return payload

    @property
    def sha256(self):
        return canonical_sha256(self.canonical_payload())


def figure_data(
    result, figure_id, comparator_ids=None, c2_unit="deg", sensitivity_slice=None, sensitivity_summary=None
):
    ComparisonFigureId(figure_id)  # Stable ID validation before touching data.
    if result is None:
        raise ValueError("Select or load an exact Methods comparison bundle; no source is substituted.")
    eligible = tuple(item.configuration_sha256 for item in eligible_configurations(result, figure_id))
    selected = eligible if comparator_ids is None else tuple(comparator_ids)
    if not selected:
        raise ValueError("No scientifically compatible comparison outputs selected for this figure.")
    if not set(selected).issubset(eligible):
        raise ValueError("Selected comparison outputs are incompatible with this figure's declared factor.")
    data = build_comparison_figure_data(
        adapt_comparison_run_result(result), figure_id, comparator_ids=selected, c2_unit=c2_unit
    )
    return apply_sensitivity_slice(apply_sensitivity_summary(data, sensitivity_summary), sensitivity_slice)


def specify(
    result,
    figure_id,
    comparator_ids=None,
    c2_unit="deg",
    caption="",
    *,
    execution_sha256=None,
    sensitivity_slice=None,
    sensitivity_summary=None,
):
    selection = (
        sensitivity_slice
        if isinstance(sensitivity_slice, SensitivitySlice)
        else SensitivitySlice(**sensitivity_slice)
        if sensitivity_slice is not None
        else None
    )
    data = figure_data(result, figure_id, comparator_ids, c2_unit, selection, sensitivity_summary)
    if execution_sha256 is not None and execution_sha256 != comparison_execution_sha256(result):
        raise ValueError("Methods execution receipt does not match the selected figure source")
    return MethodsFigureSpecification(
        figure_id,
        result.manifest.run_id,
        comparison_result_identity_sha256(result),
        result.manifest.manifest_sha256,
        data.comparator_configuration_sha256,
        c2_unit,
        data.sha256,
        caption,
        schema=(
            "cervical_imu_lab.methods_publication.v2"
            if execution_sha256 is not None
            else "cervical_imu_lab.methods_publication.v1"
        ),
        execution_sha256=execution_sha256,
        sensitivity_slice=selection,
        sensitivity_summary=sensitivity_summary,
    )


def validated_data(result, specification):
    if (
        result is None
        or specification.run_id != result.manifest.run_id
        or specification.manifest_sha256 != result.manifest.manifest_sha256
        or specification.result_sha256 != comparison_result_identity_sha256(result)
    ):
        raise ValueError("Methods source changed or does not match the frozen figure specification.")
    if (
        specification.execution_sha256 is not None
        and specification.execution_sha256 != comparison_execution_sha256(result)
    ):
        raise ValueError("Methods execution receipt changed or differs from the frozen figure specification.")
    data = figure_data(
        result,
        specification.figure_id,
        specification.comparator_ids,
        specification.c2_unit,
        specification.sensitivity_slice,
        specification.sensitivity_summary,
    )
    if data.sha256 != specification.figure_data_sha256:
        raise ValueError("Methods figure data differs from its frozen specification.")
    return data


def render(result, specification):
    from .rendered_figure_cache import render_cached

    data = validated_data(result, specification)
    return render_cached(("methods", specification.sha256), lambda: _render_data(data, specification))


def _render_data(data, specification):
    from .figure_presentation import add_figure_metadata

    output = render_comparison_figure(data)
    if not output.rendered:
        raise ValueError(output.message)
    add_figure_metadata(
        output.figure,
        0.01,
        0.99,
        "DIAGNOSTIC · Methods & sensitivity · not accuracy",
        ha="left",
        va="top",
        fontsize=8,
        color="#92400E",
    )
    if specification.caption:
        output.figure.text(0.01, 0.01, specification.caption, ha="left", va="bottom", fontsize=7)
    return output.figure


def export(result, specification, directory, *, mode=PublicationExportMode.DIAGNOSTIC):
    if mode is not PublicationExportMode.DIAGNOSTIC:
        raise PermissionError(
            "Methods disagreement figures are diagnostic; K8 does not qualify this comparison."
        )
    data = validated_data(result, specification)
    figure = render(result, specification)
    root = Path(directory).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    destination = root / f"{specification.figure_id}_{specification.sha256[:16]}"
    if destination.exists():
        raise FileExistsError("This figure export already exists; select another destination folder.")
    with tempfile.TemporaryDirectory(prefix=".methods-figure-", dir=root) as temp:
        temp_path = Path(temp)
        for format in ("png", "svg", "pdf"):
            figure.savefig(temp_path / f"figure.{format}", format=format, dpi=160)
        (temp_path / "specification.json").write_text(
            json.dumps(specification.canonical_payload(), indent=2, ensure_ascii=False, allow_nan=False),
            encoding="utf-8",
        )
        (temp_path / "figure_data.json").write_text(
            json.dumps(data.to_dict(), indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8"
        )
        for index, table in enumerate(data.tables):
            rows = table.records()
            with (temp_path / f"table_{index:02d}.csv").open("w", newline="", encoding="utf-8") as stream:
                if rows:
                    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
        sums = {p.name: sha256(p.read_bytes()).hexdigest() for p in temp_path.iterdir() if p.is_file()}
        (temp_path / "SHA256SUMS.json").write_text(json.dumps(sums, indent=2), encoding="utf-8")
        # A complete new directory is published; no existing evidence is overwritten.
        shutil.move(str(temp_path), str(destination))
    files = tuple(sorted(p for p in destination.iterdir() if p.is_file()))
    return FigureExportReceipt(specification.sha256, mode, destination, files)
