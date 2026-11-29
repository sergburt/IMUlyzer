"""Shared scientific figure data, rendering and diagnostic exports.

Legacy schema names and inert evidence fields retain saved figure identities.
No validation campaign, release gate or publication workspace is executed here.
"""

from __future__ import annotations

import json
import shutil
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from enum import StrEnum
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np

from cervical_imu_lab.scientific_figures import (
    draw_endpoint_boxplot_figure,
    draw_phase_repeatability_disagreement_figure,
    draw_sensor_displacement_boxplot_figure,
    draw_sensor_phase_repeatability_heatmap_figure,
    draw_sensor_vector_repeatability_figure,
    draw_spatial_profile_icc_figure,
    draw_trial_angle_repeatability_rmse_figure,
    draw_trial_endpoint_trajectory_overlay_figure,
)

from .analysis_catalogue import (
    GEOMETRY_FIGURES,
    NEW_FIGURES,
    PROFILE_FIGURES,
    REPEATABILITY_GAP_FIGURES,
    REPEATABILITY_VIDEO_IDS,
)
from .analysis_selection import LEGACY_STATISTICS_POLICY, AnalysisSpecification, _project_validated_result
from .endpoint_statistics import (
    COMBINED_PANEL,
    EXTENSION_PANEL,
    FLEXION_PANEL,
    endpoint_observations,
    sensor_displacement_observations,
)
from .export import ScientificExportService
from .icc_statistics import spatial_profile_icc_observations
from .models import RunMode, RunResult
from .repeatability_statistics import (
    angle_leave_one_out_observations,
    sensor_phase_leave_one_out_observations,
    sensor_vector_leave_one_out_observations,
    trial_endpoint_trajectories,
)
from .scientific_identity import _canonical_sha256, _json_value, _result_sha256, _write_canonical_json

FIGURE_SPEC_SCHEMA = "cervical_imu_lab.stage14_figure_specification.v1"
FIGURE_EXPORT_SCHEMA = "cervical_imu_lab.stage14_figure_export.v1"

APPROVED_VIDEO_ROLES = (
    "Not used / IMU-only result",
    "Not used / validation evidence only",
    "Comparator (cross-modal disagreement)",
    "Initialization only",
    "Diagnostic correction",
    "Model-assisted estimate",
    "Experimental fusion input",
)
APPROVED_EVIDENCE_CLASSES = (
    "IMU-derived reconstruction",
    "Validation evidence",
    "Automatically tracked / geometry-derived",
    "Directly observed",
    "Manually annotated",
    "Geometry-derived",
    "Model-assisted",
    "Fused",
)
APPROVED_INDEPENDENCE_DECLARATIONS = (
    "Not applicable / no cross-modal comparator",
    "Not independent / shared initialization or correction",
    "Partly dependent; dependencies declared",
    "Independent comparator",
)
APPROVED_DESIGNATIONS = ("Diagnostic", "Main figure", "Supplementary figure")
CLEAN_INFERENTIAL_UNIT = "whole trial; individual frames are not independent participants"
REQUIRED_CLEAN_LIMITATIONS = (
    "Monocular two-dimensional imaging",
    "Out-of-plane movement is incompletely observed",
    "Occlusion and retrospective synchronization",
    "Holder-to-skin and skin-to-vertebra uncertainty",
    "One participant, one session and one attachment configuration",
)
_FORBIDDEN_CLAIM_FRAGMENTS = (
    "verified vertebral displacement",
    "independent clinical accuracy",
    "fully calibrated 3-d ground truth",
    "fully calibrated 3‑d ground truth",
    "video-validated imu accuracy",
)


class PublicationGateStatus(StrEnum):
    """Legacy serialized evidence status; retained only for saved identities."""

    PASS = "pass"
    INCONCLUSIVE = "inconclusive"
    NO_GO = "no_go"


class PublicationExportMode(StrEnum):
    """Serialized export modes; active services support only DIAGNOSTIC."""

    CLEAN = "clean_publication"
    DIAGNOSTIC = "diagnostic"


@dataclass(frozen=True, slots=True)
class FigureDefinition:
    """One scientific renderer exposed in the shared figure catalogue."""

    figure_id: str
    title: str
    family: str
    description: str
    required_source: str = "run_result"
    clean_export_supported: bool = True


@dataclass(frozen=True, slots=True)
class FigureSpecification:
    """Scientific interpretation and filters that uniquely identify a figure."""

    figure_id: str
    run_id: str
    video_role: str
    evidence_class: str
    independence: str
    inferential_unit: str
    designation: str
    limitations: tuple[str, ...]
    filters: Mapping[str, str]
    source_hashes: Mapping[str, str]
    result_sha256: str
    figure_data_sha256: str
    algorithm_name: str
    algorithm_version: str
    coordinate_frame: str
    units: Mapping[str, str]
    parameters: Mapping[str, Any]
    capstone_status: PublicationGateStatus
    capstone_sha256: str
    capstone_verified: bool
    capstone_result_compatible: bool
    scientific_contract_verified: bool
    view_state: Mapping[str, Any] | None = None

    def canonical_payload(self) -> dict[str, Any]:
        return {
            "schema": FIGURE_SPEC_SCHEMA,
            "figure_id": self.figure_id,
            "run_id": self.run_id,
            "video_role": self.video_role,
            "evidence_class": self.evidence_class,
            "independence": self.independence,
            "inferential_unit": self.inferential_unit,
            "designation": self.designation,
            "limitations": list(self.limitations),
            "filters": dict(sorted(self.filters.items())),
            "source_hashes": dict(sorted(self.source_hashes.items())),
            "result_sha256": self.result_sha256,
            "figure_data_sha256": self.figure_data_sha256,
            "algorithm": {"name": self.algorithm_name, "version": self.algorithm_version},
            "coordinate_frame": self.coordinate_frame,
            "units": dict(sorted(self.units.items())),
            "parameters": _json_value(self.parameters),
            "capstone_status": self.capstone_status.value,
            "capstone_sha256": self.capstone_sha256,
            "capstone_verified": self.capstone_verified,
            "capstone_result_compatible": self.capstone_result_compatible,
            "scientific_contract_verified": self.scientific_contract_verified,
            **({"view_state": _json_value(self.view_state)} if self.view_state is not None else {}),
        }

    @property
    def sha256(self) -> str:
        return _canonical_sha256(self.canonical_payload())


@dataclass(frozen=True, slots=True)
class FigureExportReceipt:
    """Files generated for one hash-bound scientific figure."""

    specification_sha256: str
    mode: PublicationExportMode
    directory: Path
    files: tuple[Path, ...]


FIGURE_CATALOG: tuple[FigureDefinition, ...] = (
    FigureDefinition(
        "external_angle_overlay_total",
        "External-angle trial overlay · total",
        "External angle",
        "All retained trial traces with pooled median and IQR shading.",
    ),
    FigureDefinition(
        "external_angle_overlay_flexion",
        "External-angle trial overlay · flexion",
        "External angle",
        "Extension-to-flexion trials only.",
    ),
    FigureDefinition(
        "external_angle_overlay_extension",
        "External-angle trial overlay · extension",
        "External angle",
        "Flexion-to-extension trials only.",
    ),
    FigureDefinition(
        "within_stratum_differences",
        "Signed LOTO differences · IMU and Video · flexion / extension",
        "Repeatability",
        "Signed leave-one-trial-out difference traces; repeatability, not accuracy.",
    ),
    FigureDefinition(
        "endpoint_angle_flexion",
        "Endpoint external-angle change · flexion",
        "Endpoint distributions",
        "Trial-level flexion endpoint distribution.",
    ),
    FigureDefinition(
        "endpoint_angle_extension",
        "Endpoint external-angle change · extension",
        "Endpoint distributions",
        "Trial-level extension endpoint distribution.",
    ),
    FigureDefinition(
        "endpoint_angle_combined",
        "Endpoint external-angle change · combined",
        "Endpoint distributions",
        "Both recorded directions, retained as trial-level observations.",
    ),
    FigureDefinition(
        "sensor_displacement_flexion",
        "Per-sensor endpoint displacement · flexion",
        "Displacement",
        "All eight sensors for extension-to-flexion trials.",
    ),
    FigureDefinition(
        "sensor_displacement_extension",
        "Per-sensor endpoint displacement · extension",
        "Displacement",
        "All eight sensors for flexion-to-extension trials.",
    ),
    FigureDefinition(
        "sensor_displacement_combined",
        "Per-sensor endpoint displacement · combined",
        "Displacement",
        "All eight sensors and both recorded directions.",
    ),
    FigureDefinition(
        "trajectory_flexion",
        "Start/end holder-chain overlay · flexion",
        "Trajectory snapshots",
        "Chronological start and end sensor-centre chains for flexion.",
    ),
    FigureDefinition(
        "trajectory_extension",
        "Start/end holder-chain overlay · extension",
        "Trajectory snapshots",
        "Chronological start and end sensor-centre chains for extension.",
    ),
    FigureDefinition(
        "phase_angle_repeatability",
        "Phase-resolved angular repeatability · IMU and Video · flexion / extension",
        "Repeatability",
        "Median, IQR and P95 absolute LOTO disagreement by phase.",
    ),
    FigureDefinition(
        "trial_angle_rmse",
        "Trial-level angular LOTO RMSE",
        "Repeatability",
        "One angular repeatability RMSE observation per retained trial.",
    ),
    FigureDefinition(
        "sensor_vector_repeatability",
        "Per-sensor displacement-vector repeatability",
        "Repeatability",
        "LOTO start-to-end displacement-vector disagreement per sensor.",
    ),
    FigureDefinition(
        "sensor_phase_heatmap",
        "Sensor-by-phase disagreement heatmap",
        "Repeatability",
        "Localizes repeatability disagreement by sensor and movement phase.",
    ),
    FigureDefinition(
        "comparison_sensor_phase_heatmap",
        "Sensor-by-phase IMU − Video displacement disagreement",
        "Repeatability",
        "Median absolute paired displacement-magnitude differences, not repeatability or accuracy.",
    ),
    FigureDefinition(
        "supplementary_spatial_profile_icc",
        "Spatial-profile ICC · corrected endpoint change · IMU and Video",
        "Supplementary reliability",
        "Assumption-limited spatial-profile ICC with its declared estimand.",
    ),
)

FIGURE_CATALOG += tuple(
    FigureDefinition(
        key,
        title,
        "IMU / Video comparison",
        "Exact-revision comparison; missing observations retained; not ground-truth accuracy.",
    )
    for key, title in NEW_FIGURES.items()
)
FIGURE_CATALOG += tuple(
    FigureDefinition(
        key,
        title,
        "Repeatability",
        "Matched peers and common geometry; repeatability difference, not accuracy.",
    )
    for key, title in REPEATABILITY_GAP_FIGURES.items()
)
FIGURE_CATALOG += tuple(
    FigureDefinition(
        key,
        title,
        "Geometry",
        "Saved positions with straight connectors, as A37; alternate median start/end layout."
        if key == "geometry_retained_postures"
        else "Saved IMU points and straight connectors; spatial sampling, not sparse-system accuracy.",
    )
    for key, title in GEOMETRY_FIGURES.items()
)
_DEFINITIONS = {definition.figure_id: definition for definition in FIGURE_CATALOG}


class ScientificFigureService:
    """Render source-bound Analysis figures and export their exact diagnostic data."""

    def catalogue(self) -> tuple[FigureDefinition, ...]:
        return FIGURE_CATALOG

    def definition(self, figure_id: str) -> FigureDefinition:
        try:
            return _DEFINITIONS[figure_id]
        except KeyError as exc:
            raise ValueError(f"unknown scientific figure: {figure_id}") from exc

    def _source_declarations(
        self,
        *,
        figure_id: str,
        result: RunResult | None,
        capstone: None,
    ) -> tuple[str, str, str] | None:
        """Derive clean-export declarations from the actual evidence provenance."""

        definition = self.definition(figure_id)
        if not definition.clean_export_supported:
            return None
        if result is None:
            return None
        diagnostics = result.diagnostics if isinstance(result.diagnostics, Mapping) else {}
        initial_geometry = diagnostics.get("initial_geometry", {})
        if not isinstance(initial_geometry, Mapping):
            initial_geometry = {}
        model_source = str(
            diagnostics.get("model_source") or initial_geometry.get("source_kind") or ""
        ).strip()
        if model_source == "workbook":
            return (
                "Not used / IMU-only result",
                "IMU-derived reconstruction",
                "Not applicable / no cross-modal comparator",
            )
        if model_source == "video_holder_geometry":
            if initial_geometry.get("video_role") != "initial_geometry_initializer":
                return None
            if initial_geometry.get("independent_ground_truth") is not False:
                return None
            return (
                "Initialization only",
                "IMU-derived reconstruction",
                "Not independent / shared initialization or correction",
            )
        return None

    def is_available(
        self,
        figure_id: str,
        result: RunResult | None,
        capstone: None = None,
    ) -> tuple[bool, str]:
        self.definition(figure_id)
        if capstone is not None:
            raise ValueError("Validation campaign evidence is not an Analysis figure input")
        if result is None:
            return False, "Commit or load a workbench result first"
        if result.mode is not RunMode.COMMITTED:
            return False, "Scientific figures accept committed results only"
        try:
            if figure_id == "sensor_phase_heatmap" and not sensor_phase_leave_one_out_observations(result):
                return False, "No per-sensor phase observations are available"
            if figure_id == "supplementary_spatial_profile_icc" and not (
                spatial_profile_icc_observations(result)
            ):
                return False, "The declared supplementary ICC is not estimable"
        except (KeyError, TypeError, ValueError) as exc:
            return False, str(exc)
        return True, "Available"

    def build_specification(
        self,
        *,
        figure_id: str,
        result: RunResult | None,
        capstone: None,
        video_role: str,
        evidence_class: str,
        independence: str,
        inferential_unit: str,
        designation: str,
        limitations: Sequence[str],
        filters: Mapping[str, str] | None = None,
    ) -> FigureSpecification:
        available, reason = self.is_available(figure_id, result, capstone)
        if not available:
            raise ValueError(reason)
        if video_role not in APPROVED_VIDEO_ROLES:
            raise ValueError("video role is not an approved scientific declaration")
        if evidence_class not in APPROVED_EVIDENCE_CLASSES:
            raise ValueError("evidence class is not an approved scientific declaration")
        if independence not in APPROVED_INDEPENDENCE_DECLARATIONS:
            raise ValueError("independence is not an approved scientific declaration")
        if designation not in APPROVED_DESIGNATIONS:
            raise ValueError("designation is not an approved scientific declaration")
        if not inferential_unit.strip():
            raise ValueError("an inferential unit is required")
        text_contract = " ".join(
            (video_role, evidence_class, independence, inferential_unit, designation)
        ).casefold()
        if any(fragment in text_contract for fragment in _FORBIDDEN_CLAIM_FRAGMENTS):
            raise ValueError("scientifically unsupported accuracy/ground-truth claim")
        clean_limitations = tuple(dict.fromkeys(item.strip() for item in limitations if item.strip()))
        if not clean_limitations:
            raise ValueError("at least one scientific limitation must be retained")
        from .direction_sign import LEGACY, POLICY, POLICY_KEY

        filters = dict(filters or {})
        # New Analysis requests carry a newly prepared payload. Explicit legacy
        # specifications remain reproducible, including frozen Video scalars.
        paired = (
            json.loads(filters["paired_video_boxplots_v1"]) if "paired_video_boxplots_v1" in filters else None
        )
        filters.setdefault(
            POLICY_KEY, POLICY if paired is None or paired.get(POLICY_KEY) == POLICY else LEGACY
        )
        analysis = self._analysis_selection(result, figure_id, filters)
        data_payload = self.figure_data(result, figure_id, capstone=capstone, filters=filters)
        _source_declarations = self._source_declarations(
            figure_id=figure_id,
            result=result,
            capstone=capstone,
        )
        scientific_contract_verified = (
            _source_declarations
            == (
                video_role,
                evidence_class,
                independence,
            )
            and inferential_unit.strip() == CLEAN_INFERENTIAL_UNIT
            and set(REQUIRED_CLEAN_LIMITATIONS).issubset(clean_limitations)
        )
        if analysis is not None and analysis.estimator_branch_ids:
            # A qualified primary result does not qualify a new multi-branch view.
            scientific_contract_verified = False
        if filters and "paired_video_boxplots_v1" in filters:
            scientific_contract_verified = False
        from cervical_imu_lab.video.draft_predictions import LABEL, is_draft_run

        if is_draft_run(result):
            scientific_contract_verified = False
            clean_limitations = (*clean_limitations, LABEL)
        if (
            analysis is not None
            and result is not None
            and (
                analysis.cohort_trial_ids != tuple(result.trial_series)
                or analysis.visible_trial_ids != analysis.cohort_trial_ids
            )
        ):
            # Source qualification does not qualify a new filtered estimand/view.
            scientific_contract_verified = False
        assert result is not None
        compatible = False
        run_id = result.run_id
        sources = dict(result.source_hashes)
        result_digest = _result_sha256(result)
        algorithm_name = result.algorithm_name
        algorithm_version = result.algorithm_version
        coordinate_frame = result.frame
        units = {
            "position": result.position_unit,
            "angle": result.angle_unit,
            "time": "s",
        }
        parameters = dict(result.parameters)
        return FigureSpecification(
            figure_id=figure_id,
            run_id=run_id,
            video_role=video_role.strip(),
            evidence_class=evidence_class.strip(),
            independence=independence.strip(),
            inferential_unit=inferential_unit.strip(),
            designation=designation.strip(),
            limitations=clean_limitations,
            filters=dict(filters or {}),
            source_hashes=sources,
            result_sha256=result_digest,
            figure_data_sha256=_canonical_sha256(data_payload),
            algorithm_name=algorithm_name,
            algorithm_version=algorithm_version,
            coordinate_frame=coordinate_frame,
            units=units,
            parameters=parameters,
            capstone_status=PublicationGateStatus.INCONCLUSIVE,
            capstone_sha256="",
            capstone_verified=False,
            capstone_result_compatible=compatible,
            scientific_contract_verified=scientific_contract_verified,
        )

    def render(self, result, specification, **kwargs):
        from .analysis_catalogue import FIGURE_NUMBERS
        from .analysis_direction_warnings import (
            RENDER_POLICY, add_direction_notice, direction_reviews, saved_direction_flags,
        )
        from .figure_view import apply_view
        from .rendered_figure_cache import render_cached

        mode = kwargs.get("mode", PublicationExportMode.DIAGNOSTIC)
        self._validate_request(result, specification, mode, kwargs.get("capstone"))

        def build():
            figure = self._render_base(result, specification, _validated=True, **kwargs)
            if result is not None and specification.figure_id in FIGURE_NUMBERS:
                analysis = AnalysisSpecification.from_filters(specification.filters or {})
                from .direction_sign import POLICY, POLICY_KEY

                add_direction_notice(
                    figure,
                    saved_direction_flags(
                        result, analysis, corrected=specification.filters.get(POLICY_KEY) == POLICY
                    ),
                    direction_reviews(result, analysis),
                )
            if specification.view_state is not None:
                apply_view(figure, specification.view_state)
            figure._analysis_figure_id = specification.figure_id
            analysis_style = AnalysisSpecification.from_filters(specification.filters or {})
            figure._analysis_style = analysis_style.figure_style if analysis_style else ""
            figure._analysis_branch_count = max(1, len(analysis_style.estimator_branch_ids)) if analysis_style else 1
            if figure._suptitle is None:
                figure.suptitle(self.definition(specification.figure_id).title)
            return figure

        return render_cached(("stage14", RENDER_POLICY, specification.sha256, mode.value), build)

    def _render_base(
        self,
        result: RunResult | None,
        specification: FigureSpecification,
        *,
        capstone: None = None,
        mode: PublicationExportMode = PublicationExportMode.DIAGNOSTIC,
        _validated: bool = False,
    ):
        """Return a new Matplotlib figure for preview or export."""

        if not _validated:
            self._validate_request(result, specification, mode, capstone)
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
        from matplotlib.lines import Line2D

        figure = Figure(figsize=self._figure_size(specification.figure_id))
        FigureCanvasAgg(figure)
        figure_id = specification.figure_id
        from cervical_imu_lab.video.draft_predictions import LABEL, is_draft_run

        from .figure_presentation import add_figure_metadata

        if is_draft_run(result):
            add_figure_metadata(figure, 0.5, 0.94, LABEL, ha="center", color="#92400e", fontsize=11)
        if result is None:  # guarded by _validate_request; retained for type narrowing.
            raise ValueError("this figure requires a committed workbench result")
        analysis = self._analysis_selection(result, figure_id, specification.filters)
        prepared_data = self.figure_data(result, figure_id, filters=specification.filters)
        from .analysis_direction_warnings import presentation_direction_flags

        # Render-only enrichment: never rewrite frozen profiles or numerical data hashes.
        from .direction_sign import POLICY, POLICY_KEY

        prepared_data = {
            **prepared_data,
            "_direction_sign_flags": presentation_direction_flags(
                result, analysis, corrected=specification.filters.get(POLICY_KEY) == POLICY
            ),
        }
        if figure_id in GEOMETRY_FIGURES:
            from .analysis_geometry_rendering import draw_geometry

            return draw_geometry(figure, figure_id, prepared_data)
        if "repeatability_gap" in prepared_data:
            from .analysis_repeatability_gap_rendering import draw_repeatability_gap

            return draw_repeatability_gap(figure, figure_id, prepared_data)
        if "repeatability_comparison" in prepared_data:
            from .analysis_repeatability_rendering import draw_repeatability_comparison

            return draw_repeatability_comparison(figure, figure_id, prepared_data)
        if figure_id in NEW_FIGURES:
            from .analysis_comparison_rendering import draw_comparison

            return draw_comparison(figure, figure_id, prepared_data)
        if "paired_video" in prepared_data:
            from .paired_boxplot_rendering import draw_paired

            return draw_paired(figure, figure_id, prepared_data)
        if analysis is not None and analysis.estimator_branch_ids:
            if len(analysis.estimator_branch_ids) > 1:
                from .estimator_overlays import render_branch_figure

                figure = render_branch_figure(
                    result, figure_id, analysis, self, filters=specification.filters
                )
                if is_draft_run(result):
                    add_figure_metadata(figure, 0.5, 0.94, LABEL, ha="center", color="#92400e", fontsize=11)
                self._add_diagnostic_label(figure, specification, mode)
                return figure
            from .estimator_branches import iter_estimator_branches

            # One selected branch uses the original detailed scientific renderer,
            # including cohort summaries and trial styling. Never substitute the
            # RUN's primary estimator. _validate_request has verified the selected
            # branch data and cohort; the outer specification stays RUN-bound.
            result = iter_estimator_branches(result)[analysis.estimator_branch_ids[0]]
            prepared_data = prepared_data["branches"][analysis.estimator_branch_ids[0]]["data"]
        if analysis is not None:
            result = _project_validated_result(result, analysis)
        phase = 100.0 * np.asarray(
            result.arrays.get("phase_fraction", np.linspace(0.0, 1.0, result.time_s.size))
        )
        summaries_raw = result.diagnostics.get("per_trial_summary", {})
        summaries = summaries_raw if isinstance(summaries_raw, Mapping) else {}
        display_flags = presentation_direction_flags(
            result, corrected=specification.filters.get(POLICY_KEY) == POLICY
        )["primary"]
        summaries = {
            name: {**summary, "gross_direction_sign_consistent": display_flags.get(name)}
            for name, summary in summaries.items()
        }
        if "observations" in prepared_data:
            prepared_data = {**prepared_data, "observations": tuple(
                replace(row, gross_direction_sign_consistent=display_flags.get(row.trial_id))
                if hasattr(row, "gross_direction_sign_consistent") else row
                for row in prepared_data["observations"]
            )}
        from .analysis_artwork_style import SERIES
        series_colors = SERIES

        if figure_id.startswith("external_angle_overlay_"):
            direction = {
                "external_angle_overlay_total": None,
                "external_angle_overlay_flexion": "extension_to_flexion",
                "external_angle_overlay_extension": "flexion_to_extension",
            }[figure_id]
            names = tuple(
                name
                for name in result.trial_series
                if direction is None
                or ScientificExportService._trial_direction(summaries.get(name, {})) == direction
            )
            title = self.definition(figure_id).title
            figure = ScientificExportService._trial_overlay_figure(
                result,
                phase,
                summaries,
                series_colors,
                Figure,
                FigureCanvasAgg,
                Line2D,
                names=names,
                title=f"{title} · n={len(names)}",
                direction_filter=direction,
            )
            for name, line in zip(names, figure.axes[0].lines, strict=False):
                line._exploration_label = name  # UI-only metadata; artwork/legend are unchanged.
            if analysis is not None:
                # Only individual trace artists are hidden; cohort median/IQR
                # remain computed from every selected trial by the same renderer.
                for name, line in zip(names, figure.axes[0].lines, strict=False):
                    line.set_visible(name in analysis.visible_trial_ids)
        elif figure_id == "within_stratum_differences":
            rendered = ScientificExportService._difference_figure(
                result,
                phase,
                summaries,
                series_colors,
                Figure,
                FigureCanvasAgg,
            )
            if rendered is None:
                raise ValueError("at least two trials in a series/direction stratum are required")
            figure = rendered
        elif figure_id.startswith("endpoint_angle_"):
            draw_endpoint_boxplot_figure(
                figure,
                prepared_data["observations"],
                self._panel_from_id(figure_id),
            )
        elif figure_id.startswith("sensor_displacement_"):
            draw_sensor_displacement_boxplot_figure(
                figure,
                prepared_data["observations"],
                self._panel_from_id(figure_id),
            )
        elif figure_id.startswith("trajectory_"):
            movement = FLEXION_PANEL if figure_id.endswith("flexion") else EXTENSION_PANEL
            draw_trial_endpoint_trajectory_overlay_figure(
                figure,
                prepared_data["observations"],
                movement,
            )
        elif figure_id == "phase_angle_repeatability":
            draw_phase_repeatability_disagreement_figure(
                figure,
                prepared_data["observations"],
                phase,
            )
        elif figure_id == "trial_angle_rmse":
            draw_trial_angle_repeatability_rmse_figure(
                figure,
                prepared_data["observations"],
            )
        elif figure_id == "sensor_vector_repeatability":
            draw_sensor_vector_repeatability_figure(
                figure,
                prepared_data["observations"],
            )
        elif figure_id == "sensor_phase_heatmap":
            draw_sensor_phase_repeatability_heatmap_figure(
                figure,
                prepared_data["observations"],
                phase,
            )
        elif figure_id == "supplementary_spatial_profile_icc":
            draw_spatial_profile_icc_figure(figure, prepared_data["observations"])
        else:  # guarded by definition() and kept defensive for future catalogue edits.
            raise ValueError(f"no renderer registered for {figure_id}")

        ScientificExportService._figure_footer(figure, result)
        if analysis is not None:
            add_figure_metadata(
                figure,
                0.105,
                0.115,
                f"Cohort n={len(analysis.cohort_trial_ids)}; visible traces "
                f"n={len(analysis.visible_trial_ids)}; normalized phase; "
                f"{analysis.statistics_policy}; spec {analysis.sha256[:12]}",
                fontsize=6,
                color="#475569",
            )
        self._add_diagnostic_label(figure, specification, mode)
        return figure

    def export_figure_bundle(
        self,
        result: RunResult | None,
        specification: FigureSpecification,
        directory: str | Path,
        *,
        capstone: None = None,
        mode: PublicationExportMode,
        formats: Sequence[str] = ("png", "svg", "pdf"),
    ) -> FigureExportReceipt:
        """Export one figure, its plotted data, and a provenance manifest."""

        self._validate_request(result, specification, mode, capstone)
        normalized_formats = tuple(dict.fromkeys(item.lower().lstrip(".") for item in formats))
        unsupported = set(normalized_formats).difference({"png", "svg", "pdf"})
        if unsupported or not normalized_formats:
            raise ValueError("formats must be a non-empty subset of PNG, SVG and PDF")
        target = Path(directory).expanduser().resolve()
        target.mkdir(parents=True, exist_ok=True)
        suffix = f"diagnostic_{specification.capstone_status.value}"
        stem = f"{specification.run_id}_{specification.figure_id}_{suffix}_{specification.sha256[:12]}"
        final_directory = target / stem
        if final_directory.exists():
            raise FileExistsError(
                f"Scientific figure export already exists and will not be overwritten: {final_directory}"
            )
        temporary = Path(tempfile.mkdtemp(prefix=f".{stem}-", dir=target))
        figure = self.render(result, specification, capstone=capstone, mode=mode)
        written: list[Path] = []
        try:
            for extension in normalized_formats:
                path = temporary / f"{stem}.{extension}"
                figure.savefig(
                    path,
                    dpi=300,
                    metadata={"Creator": "Cervical IMU Lab · Scientific figures"},
                )
                written.append(path)

            data_path = temporary / f"{stem}_data.json"
            data_payload = self.figure_data(
                result,
                specification.figure_id,
                capstone=capstone,
                filters=specification.filters,
            )
            if _canonical_sha256(data_payload) != specification.figure_data_sha256:
                raise ValueError("figure data changed after the specification was created")
            _write_canonical_json(data_path, data_payload)
            written.append(data_path)

            specification_path = temporary / f"{stem}_specification.json"
            specification_payload = {
                **specification.canonical_payload(),
                "specification_sha256": specification.sha256,
            }
            _write_canonical_json(specification_path, specification_payload)
            written.append(specification_path)

            manifest_path = temporary / f"{stem}_manifest.json"
            manifest = {
                "schema": FIGURE_EXPORT_SCHEMA,
                "run_id": specification.run_id,
                "figure_id": specification.figure_id,
                "figure_title": self.definition(specification.figure_id).title,
                "export_mode": mode.value,
                "gate_status": specification.capstone_status.value,
                "gate_verified": specification.capstone_verified,
                "result_gate_compatible": specification.capstone_result_compatible,
                "clean_publication": False,
                "diagnostic_label_required": mode is PublicationExportMode.DIAGNOSTIC,
                "specification_sha256": specification.sha256,
                "figure_data_sha256": specification.figure_data_sha256,
                "specification_file": specification_path.name,
                "data_file": data_path.name,
                "files": [
                    {"name": path.name, "sha256": sha256(path.read_bytes()).hexdigest()} for path in written
                ],
                "claim_boundaries": self.claim_boundaries(specification),
            }
            if any(getattr(figure, "_direction_reviews", {}).values()):
                manifest["direction_presentation"] = {
                    "reviews": figure._direction_reviews,
                    "numerical_sign_diagnostics": figure._direction_sign_diagnostics,
                }
            _write_canonical_json(manifest_path, manifest)
            written.append(manifest_path)
            temporary.replace(final_directory)
        except Exception:
            shutil.rmtree(temporary, ignore_errors=True)
            raise
        final_files = tuple(final_directory / path.name for path in written)
        return FigureExportReceipt(specification.sha256, mode, final_directory, final_files)

    def figure_data(
        self,
        result,
        figure_id,
        *,
        capstone=None,
        filters=None,
    ):
        from .preview_snapshot import memoized_data

        # Cache exists only inside an owned immutable snapshot's verification scope.
        key = (id(result), figure_id, id(capstone), tuple(sorted((filters or {}).items())))

        def build_data():
            data = self._figure_data(result, figure_id, capstone=capstone, filters=filters)
            from .direction_sign import POLICY, POLICY_KEY

            if result is not None and (filters or {}).get(POLICY_KEY) == POLICY:
                from .analysis_direction_warnings import saved_direction_flags

                data = {
                    **data,
                    POLICY_KEY: POLICY,
                    "evaluated_direction_sign_flags": saved_direction_flags(
                        result, self._analysis_selection(result, figure_id, filters), corrected=True
                    ),
                }
            return data

        return memoized_data(key, build_data, owner=(result, capstone))

    def _figure_data(
        self,
        result: RunResult | None,
        figure_id: str,
        *,
        capstone: None = None,
        filters: Mapping[str, str] | None = None,
    ) -> dict[str, Any]:
        """Return the existing renderer inputs in a deterministic JSON form."""

        self.definition(figure_id)
        analysis = self._analysis_selection(result, figure_id, filters)
        if figure_id in GEOMETRY_FIGURES:
            from .analysis_geometry import build_geometry_data

            if result is None:
                raise ValueError("Geometry requires a saved IMU RUN")
            return build_geometry_data(result, figure_id, analysis)
        from .paired_video_boxplots import BOX_IDS, FILTER_KEY, payload_from_filters

        if filters and FILTER_KEY in filters:
            if figure_id not in BOX_IDS and figure_id not in PROFILE_FIGURES:
                raise ValueError("Paired Video observations require a box plot")
            payload = payload_from_filters(filters, analysis)
            if figure_id in REPEATABILITY_GAP_FIGURES:
                from .analysis_comparison_data import validate_profiles
                from .analysis_repeatability_gap import build_repeatability_gap

                validate_profiles(payload, analysis)
                return build_repeatability_gap(result, figure_id, analysis, payload)
            if figure_id in REPEATABILITY_VIDEO_IDS:
                from .analysis_comparison_data import validate_profiles
                from .analysis_repeatability_data import build_repeatability_comparison

                validate_profiles(payload, analysis)
                return build_repeatability_comparison(result, figure_id, analysis, payload)
            if figure_id in NEW_FIGURES:
                from .analysis_comparison_data import validate_profiles

                validate_profiles(payload, analysis)
                from .analysis_grid_blocks import block_metadata

                return {
                    "figure_id": figure_id,
                    "paired_video": payload,
                    "visible_trial_ids": list(analysis.visible_trial_ids),
                    **block_metadata(figure_id),
                }
            from .direction_sign import LEGACY, POLICY_KEY

            original = self._figure_data(
                result,
                figure_id,
                capstone=capstone,
                filters={**analysis.to_filters(), POLICY_KEY: filters.get(POLICY_KEY, LEGACY)},
            )
            return {**original, "paired_video": payload}
        if (
            figure_id in NEW_FIGURES
            or figure_id in REPEATABILITY_GAP_FIGURES
            or figure_id == "comparison_sensor_phase_heatmap"
        ):
            raise ValueError("Prepare this comparison in Analysis with its exact Video bindings")
        if analysis is not None and analysis.estimator_branch_ids:
            from .estimator_overlays import branch_figure_data

            return branch_figure_data(result, figure_id, analysis, self, filters=filters)
        if result is None:
            raise ValueError("this figure requires a committed workbench result")
        if analysis is not None:
            result = _project_validated_result(result, analysis)
        phase = 100.0 * np.asarray(
            result.arrays.get("phase_fraction", np.linspace(0.0, 1.0, result.time_s.size))
        )
        common = {
            "schema": "cervical_imu_lab.stage14_figure_data.v1",
            "figure_id": figure_id,
            "run_id": result.run_id,
            "units": {"angle": result.angle_unit, "position": result.position_unit, "phase": "%"},
        }
        if analysis is not None:
            common["analysis_specification"] = analysis.canonical_payload()
            common["analysis_specification_sha256"] = analysis.sha256
        if figure_id.startswith("external_angle_overlay_") or figure_id == ("within_stratum_differences"):
            direction = {
                "external_angle_overlay_flexion": "extension_to_flexion",
                "external_angle_overlay_extension": "flexion_to_extension",
            }.get(figure_id)
            summaries_raw = result.diagnostics.get("per_trial_summary", {})
            summaries = summaries_raw if isinstance(summaries_raw, Mapping) else {}
            names = tuple(
                name
                for name in result.trial_series
                if direction is None
                or ScientificExportService._trial_direction(summaries.get(name, {})) == direction
            )
            return {
                **common,
                "phase_percent": phase,
                "trial_series": {name: result.trial_series[name] for name in names},
                "per_trial_summary": {name: summaries.get(name, {}) for name in names},
            }
        if figure_id.startswith("endpoint_angle_"):
            from .direction_sign import POLICY, POLICY_KEY

            values: Any = endpoint_observations(result, corrected=(filters or {}).get(POLICY_KEY) == POLICY)
        elif figure_id.startswith("sensor_displacement_"):
            values = sensor_displacement_observations(result)
        elif figure_id.startswith("trajectory_"):
            values = trial_endpoint_trajectories(result)
        elif figure_id in {"phase_angle_repeatability", "trial_angle_rmse"}:
            values = angle_leave_one_out_observations(result)
        elif figure_id == "sensor_vector_repeatability":
            values = sensor_vector_leave_one_out_observations(trial_endpoint_trajectories(result))
        elif figure_id == "sensor_phase_heatmap":
            values = sensor_phase_leave_one_out_observations(result)
        elif figure_id == "supplementary_spatial_profile_icc":
            values = spatial_profile_icc_observations(result)
        else:  # pragma: no cover - defensive future catalogue branch.
            raise ValueError(f"no data adapter registered for {figure_id}")
        return {**common, "phase_percent": phase, "observations": values}

    @staticmethod
    def claim_boundaries(specification: FigureSpecification) -> dict[str, Any]:
        definition = _DEFINITIONS[specification.figure_id]
        clean = False  # Saved evidence labels never authorize release or clean export.
        return {
            "stage_k8_status": specification.capstone_status.value,
            "clean_publication_allowed": clean,
            "typed_publication_renderer": definition.clean_export_supported,
            "scientific_contract_verified": specification.scientific_contract_verified,
            "declared_video_role": specification.video_role,
            "declared_independence": specification.independence,
            "evidence_class": specification.evidence_class,
            "inferential_unit": specification.inferential_unit,
            "limitations": list(specification.limitations),
            "permitted_terms": [
                "holder-geometry-referenced video measurement",
                "two-dimensional external sensor-centre reconstruction",
                "cross-modal IMU/video disagreement",
                "within-session repeatability",
            ],
            "unsupported_terms": [
                "verified vertebral displacement",
                "independent clinical accuracy",
                "fully calibrated 3-D ground truth",
                "video-validated IMU accuracy when video initialized or corrected the IMU result",
            ],
        }

    @staticmethod
    def _panel_from_id(figure_id: str) -> str:
        if figure_id.endswith("flexion"):
            return FLEXION_PANEL
        if figure_id.endswith("extension"):
            return EXTENSION_PANEL
        if figure_id.endswith("combined"):
            return COMBINED_PANEL
        raise ValueError(f"figure has no direction panel: {figure_id}")

    @staticmethod
    def _figure_size(figure_id: str) -> tuple[float, float]:
        if figure_id.startswith("trajectory_"):
            return 7.2, 6.4
        if figure_id == "sensor_phase_heatmap":
            return 10.8, 7.0
        if figure_id.startswith("sensor_"):
            return 10.2, 5.2
        return 9.2, 5.0

    def _validate_request(self, result, specification, mode, capstone=None) -> None:
        self.definition(specification.figure_id)
        if mode is not PublicationExportMode.DIAGNOSTIC:
            raise PermissionError("Scientific figures support diagnostic export only")
        if capstone is not None:
            raise ValueError("Validation campaign evidence is not an Analysis figure input")
        if result is None or result.mode is not RunMode.COMMITTED:
            raise ValueError("Scientific measurement figures require a committed result")
        if specification.run_id != result.run_id:
            raise ValueError("figure specification belongs to a different run")
        if dict(specification.source_hashes) != dict(result.source_hashes):
            raise ValueError("figure specification source hashes do not match the result")
        if specification.result_sha256 != _result_sha256(result):
            raise ValueError("workbench result changed after the figure was specified")
        current_data_sha256 = _canonical_sha256(
            self.figure_data(result, specification.figure_id, filters=specification.filters)
        )
        if specification.figure_data_sha256 != current_data_sha256:
            raise ValueError("figure data changed after the specification was created")
        if specification.capstone_sha256:
            raise ValueError("Retired campaign-bound specifications cannot be used as live Analysis figures")

    def _analysis_selection(
        self,
        result: RunResult | None,
        figure_id: str,
        filters: Mapping[str, str] | None,
    ) -> AnalysisSpecification | None:
        """Resolve only implemented, source-compatible statistical selections."""
        analysis = AnalysisSpecification.from_filters(filters or {})
        if analysis is None:
            return None
        if result is None:
            raise ValueError("analysis selection requires its exact committed source")
        analysis.validate_source(result)
        if analysis.time_basis != "normalized_phase":
            raise ValueError(
                "scientific renderer supports normalized phase only; native time is not converted"
            )
        if analysis.statistics_policy != LEGACY_STATISTICS_POLICY:
            raise ValueError("scientific renderer does not implement the requested statistical policy")
        if (
            figure_id not in PROFILE_FIGURES
            and figure_id not in GEOMETRY_FIGURES
            and analysis.visible_trial_ids != analysis.cohort_trial_ids
            and not figure_id.startswith("external_angle_overlay_")
        ):
            raise ValueError("visible-trace subsets are supported only for external-angle overlay figures")
        return analysis

    @staticmethod
    def _add_diagnostic_label(
        figure: Any,
        specification: FigureSpecification,
        mode: PublicationExportMode,
    ) -> None:
        from .figure_presentation import figure_metadata_enabled

        if not figure_metadata_enabled():
            return
        label = "DIAGNOSTIC · EXTERNAL SENSOR-CENTRE MEASUREMENTS"
        figure.text(
            0.5,
            0.985,
            label,
            ha="center",
            va="top",
            fontsize=8.0,
            fontweight="bold",
            color="#B91C1C",
        )
        figure.text(
            0.5,
            0.5,
            label,
            ha="center",
            va="center",
            fontsize=24,
            fontweight="bold",
            color="#B91C1C",
            alpha=0.09,
            rotation=24,
        )
        figure.text(
            0.985,
            0.012,
            f"Figure spec {specification.sha256[:12]}",
            ha="right",
            va="bottom",
            fontsize=5.5,
            color="#B91C1C",
        )
