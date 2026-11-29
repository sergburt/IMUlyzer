"""Deterministic scientific exports from a committed workbench result."""

from __future__ import annotations

import csv
import json
from collections.abc import Mapping, Sequence
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from textwrap import fill
from typing import Any

import numpy as np

from .endpoint_statistics import (
    ENDPOINT_PANEL_ORDER,
    EXTENSION_PANEL,
    FLEXION_PANEL,
    SENSOR_DISPLACEMENT_PANEL_ORDER,
    endpoint_observations,
    sensor_displacement_observations,
)
from .icc_statistics import (
    ICC_CI_METHOD,
    ICC_COEFFICIENT,
    ICC_DEFINITION,
    ICC_MODEL,
    ICC_TYPE,
    SpatialProfileICCObservation,
    spatial_profile_icc_observations,
)
from .models import ExportReceipt, RunMode, RunResult
from .repeatability_statistics import (
    angle_leave_one_out_observations,
    sensor_phase_leave_one_out_observations,
    sensor_vector_leave_one_out_observations,
    trial_endpoint_trajectories,
)


def _json_value(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (datetime, Path)):
        return str(value)
    if hasattr(value, "value"):
        return value.value
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    return value


class ScientificExportService:
    """Export data and figures without relying on interactive plot screenshots."""

    def export_bundle(
        self, result: RunResult, directory: Path | str, *, include_figures: bool = True
    ) -> ExportReceipt:
        if result.mode is not RunMode.COMMITTED:
            raise ValueError("commit a full run before scientific export")
        directory = Path(directory).expanduser().resolve()
        directory.mkdir(parents=True, exist_ok=True)
        files: list[Path] = []
        from cervical_imu_lab.video.draft_predictions import is_draft_run, LABEL

        if is_draft_run(result):
            draft_notice = directory / "DRAFT_UNREVIEWED_PREDICTIONS.txt"
            draft_notice.write_text(LABEL + "\nNot clean, validated publication evidence.\n", encoding="utf-8")
            files.append(draft_notice)

        manifest_path = directory / f"{result.run_id}_provenance.json"
        manifest = {
            "schema": "cervical-imu-lab.run-export/2",
            **({"draft_label": LABEL, "clean_publication_allowed": False} if is_draft_run(result) else {}),
            "run_id": result.run_id,
            "mode": result.mode.value,
            "evidence_tier": result.evidence_tier.value,
            "algorithm": {
                "name": result.algorithm_name,
                "version": result.algorithm_version,
            },
            "frame": result.frame,
            "coordinate_frame": _json_value(result.diagnostics.get("output_coordinate_frame", {})),
            "units": {"position": result.position_unit, "angle": result.angle_unit, "time": "s"},
            "parameters": _json_value(result.parameters),
            "run_context": _json_value(result.context),
            "metrics": _json_value(result.metrics),
            "diagnostics": _json_value(result.diagnostics),
            "warnings": list(result.warnings),
            "source_hashes": dict(result.source_hashes),
            "completed_at": result.completed_at.isoformat(),
        }
        trajectory_path = directory / f"{result.run_id}_trajectory.csv"
        sensor_ids = tuple(
            result.diagnostics.get(
                "sensor_ids", tuple(f"S{sensor + 1}" for sensor in range(result.sensor_count))
            )
        )
        if len(sensor_ids) != result.sensor_count:
            raise ValueError("diagnostic sensor_ids do not match the trajectory sensor count")
        with trajectory_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                (
                    "time_s",
                    "sensor",
                    "x_anterior_mm",
                    "y_cranial_mm",
                    "z_mm",
                    "tangent_change_deg_ccw_positive",
                )
            )
            for time_index, time_value in enumerate(result.time_s):
                for sensor in range(result.sensor_count):
                    xyz = result.positions[time_index, sensor]
                    writer.writerow(
                        (
                            float(time_value),
                            sensor_ids[sensor],
                            float(xyz[0]),
                            float(xyz[1]),
                            float(xyz[2]),
                            float(result.orientations_deg[time_index, sensor]),
                        )
                    )
        files.append(trajectory_path)

        overlay_path = directory / f"{result.run_id}_trial_overlay.csv"
        names = tuple(result.trial_series)
        phase = np.asarray(result.arrays.get("phase_fraction", np.linspace(0.0, 1.0, result.time_s.size)))
        with overlay_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(("phase_percent", *names))
            for index, phase_value in enumerate(phase):
                writer.writerow(
                    (100.0 * float(phase_value), *(float(result.trial_series[name][index]) for name in names))
                )
        files.append(overlay_path)

        endpoint_path = directory / f"{result.run_id}_trial_endpoints.csv"
        observations = endpoint_observations(result)
        with endpoint_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                (
                    "trial_id",
                    "experiment_series",
                    "recorded_movement",
                    "recorded_direction",
                    "extension_to_flexion_phase_endpoint_deg_ccw_positive",
                    "gross_direction_sign_consistent",
                    "value_source",
                )
            )
            for observation in observations:
                writer.writerow(
                    (
                        observation.trial_id,
                        observation.series,
                        observation.movement,
                        observation.recorded_direction,
                        observation.endpoint_deg,
                        (
                            ""
                            if observation.gross_direction_sign_consistent is None
                            else observation.gross_direction_sign_consistent
                        ),
                        observation.value_source,
                    )
                )
        files.append(endpoint_path)

        displacement_path = directory / f"{result.run_id}_sensor_endpoint_displacements.csv"
        displacement_observations = sensor_displacement_observations(result)
        with displacement_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                (
                    "trial_id",
                    "experiment_series",
                    "recorded_movement",
                    "recorded_direction",
                    "sensor_id",
                    "investigator_placement",
                    "endpoint_displacement_mm",
                    "recorded_delta_x_anterior_mm",
                    "recorded_delta_y_cranial_mm",
                )
            )
            for observation in displacement_observations:
                writer.writerow(
                    (
                        observation.trial_id,
                        observation.series,
                        observation.movement,
                        observation.recorded_direction,
                        observation.sensor_id,
                        observation.placement,
                        observation.displacement_mm,
                        "" if observation.recorded_delta_x_mm is None else observation.recorded_delta_x_mm,
                        "" if observation.recorded_delta_y_mm is None else observation.recorded_delta_y_mm,
                    )
                )
        files.append(displacement_path)

        trajectories = trial_endpoint_trajectories(result)
        trajectory_endpoints_path = directory / f"{result.run_id}_trial_trajectory_endpoints.csv"
        with trajectory_endpoints_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                (
                    "trial_id",
                    "experiment_series",
                    "recorded_movement",
                    "recorded_direction",
                    "snapshot",
                    "geometry_reference_anchored",
                    "sensor_id",
                    "investigator_placement",
                    "x_anterior_mm",
                    "y_cranial_mm",
                )
            )
            for trajectory in trajectories:
                for snapshot, positions in (
                    ("start", trajectory.start_positions_mm),
                    ("end", trajectory.end_positions_mm),
                ):
                    for sensor_id, placement, position in zip(
                        trajectory.sensor_ids,
                        trajectory.placements,
                        positions,
                        strict=True,
                    ):
                        writer.writerow(
                            (
                                trajectory.trial_id,
                                trajectory.series,
                                trajectory.movement,
                                trajectory.recorded_direction,
                                snapshot,
                                trajectory.reference_sample == snapshot,
                                sensor_id,
                                placement,
                                float(position[0]),
                                float(position[1]),
                            )
                        )
        files.append(trajectory_endpoints_path)

        angle_repeatability = angle_leave_one_out_observations(result)
        angle_repeatability_path = directory / f"{result.run_id}_angle_repeatability_loto.csv"
        with angle_repeatability_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                (
                    "trial_id",
                    "experiment_series",
                    "recorded_movement",
                    "recorded_direction",
                    "phase_percent",
                    "signed_loto_angle_difference_deg",
                    "absolute_loto_angle_difference_deg",
                    "trial_loto_rmse_deg",
                    "absolute_endpoint_loto_difference_deg",
                )
            )
            for observation in angle_repeatability:
                for phase_value, difference in zip(
                    100.0 * phase,
                    observation.signed_difference_deg,
                    strict=True,
                ):
                    writer.writerow(
                        (
                            observation.trial_id,
                            observation.series,
                            observation.movement,
                            observation.recorded_direction,
                            float(phase_value),
                            float(difference),
                            float(abs(difference)),
                            observation.rmse_deg,
                            observation.absolute_endpoint_difference_deg,
                        )
                    )
        files.append(angle_repeatability_path)

        sensor_vector_repeatability = sensor_vector_leave_one_out_observations(trajectories)
        sensor_vector_path = directory / f"{result.run_id}_sensor_vector_repeatability_loto.csv"
        with sensor_vector_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                (
                    "trial_id",
                    "experiment_series",
                    "recorded_movement",
                    "recorded_direction",
                    "sensor_id",
                    "investigator_placement",
                    "displacement_vector_loto_disagreement_mm",
                )
            )
            for observation in sensor_vector_repeatability:
                writer.writerow(
                    (
                        observation.trial_id,
                        observation.series,
                        observation.movement,
                        observation.recorded_direction,
                        observation.sensor_id,
                        observation.placement,
                        observation.disagreement_mm,
                    )
                )
        files.append(sensor_vector_path)

        sensor_phase_repeatability = sensor_phase_leave_one_out_observations(result)
        sensor_phase_path = directory / f"{result.run_id}_sensor_phase_repeatability_loto.csv"
        with sensor_phase_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                (
                    "trial_id",
                    "experiment_series",
                    "recorded_movement",
                    "recorded_direction",
                    "phase_percent_extension_to_flexion",
                    "sensor_id",
                    "investigator_placement",
                    "signed_local_tangent_loto_difference_deg",
                    "absolute_local_tangent_loto_difference_deg",
                    "phase_displacement_vector_loto_disagreement_mm",
                )
            )
            for observation in sensor_phase_repeatability:
                for phase_index, phase_value in enumerate(100.0 * phase):
                    for sensor_index, (sensor_id, placement) in enumerate(
                        zip(observation.sensor_ids, observation.placements, strict=True)
                    ):
                        tangent_difference = observation.signed_tangent_difference_deg[
                            phase_index,
                            sensor_index,
                        ]
                        writer.writerow(
                            (
                                observation.trial_id,
                                observation.series,
                                observation.movement,
                                observation.recorded_direction,
                                float(phase_value),
                                sensor_id,
                                placement,
                                float(tangent_difference),
                                float(abs(tangent_difference)),
                                float(
                                    observation.displacement_disagreement_mm[
                                        phase_index,
                                        sensor_index,
                                    ]
                                ),
                            )
                        )
        files.append(sensor_phase_path)

        icc_observations = spatial_profile_icc_observations(result)
        icc_summary_path = directory / f"{result.run_id}_supplementary_spatial_profile_icc.csv"
        with icc_summary_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                (
                    "analysis_status",
                    "metric",
                    "unit",
                    "experiment_series",
                    "recorded_movement",
                    "recorded_direction",
                    "coefficient",
                    "model",
                    "type",
                    "definition",
                    "icc_estimate",
                    "ci95_lower",
                    "ci95_upper",
                    "target_count",
                    "trial_count",
                    "target_sensor_ids",
                    "target_placements",
                    "trial_ids",
                    "target_mean_square",
                    "trial_mean_square",
                    "residual_mean_square",
                    "confidence_interval_method",
                    "estimand",
                    "limitation",
                )
            )
            for observation in icc_observations:
                computation = observation.computation
                writer.writerow(
                    (
                        "exploratory_spatial_profile_only" if computation else "undefined_spatial_profile",
                        observation.metric,
                        observation.unit,
                        observation.series,
                        observation.movement,
                        observation.recorded_direction,
                        ICC_COEFFICIENT,
                        ICC_MODEL,
                        ICC_TYPE,
                        ICC_DEFINITION,
                        computation.estimate if computation else None,
                        computation.ci95_lower if computation else None,
                        computation.ci95_upper if computation else None,
                        len(observation.target_sensor_ids),
                        len(observation.trial_ids),
                        ";".join(observation.target_sensor_ids),
                        ";".join(observation.target_placements),
                        ";".join(observation.trial_ids),
                        computation.target_mean_square if computation else None,
                        computation.occasion_mean_square if computation else None,
                        computation.residual_mean_square if computation else None,
                        ICC_CI_METHOD,
                        observation.estimand,
                        (
                            observation.unavailable_reason
                            + " Seven ordered sensor locations are fixed and spatially dependent; "
                            "the F interval is assumption-limited and this is not participant-level, "
                            "per-sensor, population, or accuracy reliability."
                        ),
                    )
                )
        files.append(icc_summary_path)

        icc_values_path = directory / f"{result.run_id}_supplementary_spatial_profile_icc_values.csv"
        with icc_values_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                (
                    "experiment_series",
                    "recorded_movement",
                    "recorded_direction",
                    "metric",
                    "unit",
                    "trial_id",
                    "sensor_id",
                    "investigator_placement",
                    "endpoint_profile_value",
                    "included_as_icc_target",
                )
            )
            for observation in icc_observations:
                for trial_index, trial_id in enumerate(observation.trial_ids):
                    for target_index, (sensor_id, placement) in enumerate(
                        zip(
                            observation.target_sensor_ids,
                            observation.target_placements,
                            strict=True,
                        )
                    ):
                        writer.writerow(
                            (
                                observation.series,
                                observation.movement,
                                observation.recorded_direction,
                                observation.metric,
                                observation.unit,
                                trial_id,
                                sensor_id,
                                placement,
                                float(observation.values[target_index, trial_index]),
                                True,
                            )
                        )
        files.append(icc_values_path)

        icc_scope = self._supplementary_icc_scope(icc_observations)
        manifest["supplementary_icc"] = icc_scope
        icc_scope_path = directory / f"{result.run_id}_supplementary_icc_scope.json"
        icc_scope_path.write_text(
            json.dumps(icc_scope, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        files.append(icc_scope_path)

        arrays_path = directory / f"{result.run_id}_arrays.npz"
        array_payload: dict[str, np.ndarray] = {
            "time_s": np.asarray(result.time_s),
            "positions_mm": np.asarray(result.positions),
            "orientations_deg": np.asarray(result.orientations_deg),
        }
        array_payload.update(
            {
                f"signal__{_safe_key(name)}": np.asarray(values)
                for name, values in result.signal_series.items()
            }
        )
        array_payload.update(
            {f"trial__{_safe_key(name)}": np.asarray(values) for name, values in result.trial_series.items()}
        )
        array_payload.update(
            {f"array__{_safe_key(name)}": np.asarray(values) for name, values in result.arrays.items()}
        )
        np.savez_compressed(arrays_path, **array_payload)
        files.append(arrays_path)

        figure_files = self._export_matplotlib_figures(result, directory) if include_figures else []
        files.extend(figure_files)

        manifest["export_artifacts"] = [
            {
                "name": path.name,
                "bytes": path.stat().st_size,
                "sha256": sha256(path.read_bytes()).hexdigest(),
            }
            for path in files
        ]
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
        files.insert(0, manifest_path)
        checksums_path = directory / f"{result.run_id}_SHA256SUMS.json"
        checksums_path.write_text(
            json.dumps(
                {path.name: sha256(path.read_bytes()).hexdigest() for path in files},
                indent=2,
                sort_keys=True,
            ),
            encoding="utf-8",
        )
        files.append(checksums_path)
        return ExportReceipt(result.run_id, directory, tuple(files))

    def _export_matplotlib_figures(self, result: RunResult, directory: Path) -> list[Path]:
        try:
            from matplotlib.backends.backend_agg import FigureCanvasAgg
            from matplotlib.figure import Figure
            from matplotlib.lines import Line2D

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
        except Exception:
            return []

        output: list[Path] = []
        phase = 100.0 * np.asarray(
            result.arrays.get("phase_fraction", np.linspace(0.0, 1.0, result.time_s.size))
        )
        raw_summaries = result.diagnostics.get("per_trial_summary", {})
        summaries = raw_summaries if isinstance(raw_summaries, Mapping) else {}
        series_colors = {"E1": "#2563EB", "E2": "#EA580C", "E3": "#7C3AED"}

        overlay_specs = (
            ("trial_overlay", "External-angle trial overlay", None),
            (
                "flexion_trial_overlay",
                "External-angle trial overlay — flexion only",
                "extension_to_flexion",
            ),
            (
                "extension_trial_overlay",
                "External-angle trial overlay — extension only",
                "flexion_to_extension",
            ),
        )
        for stem, base_title, direction_filter in overlay_specs:
            names = tuple(
                name
                for name in result.trial_series
                if direction_filter is None
                or self._trial_direction(summaries.get(name, {})) == direction_filter
            )
            title = base_title if direction_filter is None else f"{base_title} · n={len(names)}"
            overlay = self._trial_overlay_figure(
                result,
                phase,
                summaries,
                series_colors,
                Figure,
                FigureCanvasAgg,
                Line2D,
                names=names,
                title=title,
                direction_filter=direction_filter,
            )
            self._figure_footer(overlay, result)
            output.extend(self._save_figure(overlay, directory, result.run_id, stem))

        difference = self._difference_figure(
            result,
            phase,
            summaries,
            series_colors,
            Figure,
            FigureCanvasAgg,
        )
        if difference is not None:
            self._figure_footer(difference, result)
            output.extend(
                self._save_figure(
                    difference,
                    directory,
                    result.run_id,
                    "within_stratum_differences",
                )
            )

        observations = endpoint_observations(result)
        for panel in ENDPOINT_PANEL_ORDER:
            endpoint_figure = Figure(figsize=(8.2, 4.8))
            FigureCanvasAgg(endpoint_figure)
            draw_endpoint_boxplot_figure(endpoint_figure, observations, panel)
            self._figure_footer(endpoint_figure, result)
            output.extend(
                self._save_figure(
                    endpoint_figure,
                    directory,
                    result.run_id,
                    f"{panel}_trial_endpoint_boxplot",
                )
            )

        displacement_observations = sensor_displacement_observations(result)
        for panel in SENSOR_DISPLACEMENT_PANEL_ORDER:
            displacement_figure = Figure(figsize=(9.2, 5.0))
            FigureCanvasAgg(displacement_figure)
            draw_sensor_displacement_boxplot_figure(
                displacement_figure,
                displacement_observations,
                panel,
            )
            self._figure_footer(displacement_figure, result)
            output.extend(
                self._save_figure(
                    displacement_figure,
                    directory,
                    result.run_id,
                    f"{panel}_sensor_endpoint_displacement_boxplot",
                )
            )

        trajectories = trial_endpoint_trajectories(result)
        trajectory_specs = (
            (
                FLEXION_PANEL,
                "extension_to_flexion_start_end_trajectory_overlay",
            ),
            (
                EXTENSION_PANEL,
                "flexion_to_extension_start_end_trajectory_overlay",
            ),
        )
        for movement, stem in trajectory_specs:
            trajectory_figure = Figure(figsize=(7.2, 6.4))
            FigureCanvasAgg(trajectory_figure)
            draw_trial_endpoint_trajectory_overlay_figure(
                trajectory_figure,
                trajectories,
                movement,
            )
            self._figure_footer(trajectory_figure, result)
            output.extend(
                self._save_figure(
                    trajectory_figure,
                    directory,
                    result.run_id,
                    stem,
                )
            )

        angle_repeatability = angle_leave_one_out_observations(result)
        phase_disagreement = Figure(figsize=(10.2, 5.0))
        FigureCanvasAgg(phase_disagreement)
        draw_phase_repeatability_disagreement_figure(
            phase_disagreement,
            angle_repeatability,
            phase,
        )
        self._figure_footer(phase_disagreement, result)
        output.extend(
            self._save_figure(
                phase_disagreement,
                directory,
                result.run_id,
                "phase_resolved_angle_repeatability_disagreement",
            )
        )

        trial_rmse = Figure(figsize=(9.2, 5.0))
        FigureCanvasAgg(trial_rmse)
        draw_trial_angle_repeatability_rmse_figure(trial_rmse, angle_repeatability)
        self._figure_footer(trial_rmse, result)
        output.extend(
            self._save_figure(
                trial_rmse,
                directory,
                result.run_id,
                "trial_level_angle_repeatability_rmse",
            )
        )

        sensor_vector_repeatability = sensor_vector_leave_one_out_observations(trajectories)
        vector_repeatability = Figure(figsize=(10.2, 5.2))
        FigureCanvasAgg(vector_repeatability)
        draw_sensor_vector_repeatability_figure(
            vector_repeatability,
            sensor_vector_repeatability,
        )
        self._figure_footer(vector_repeatability, result)
        output.extend(
            self._save_figure(
                vector_repeatability,
                directory,
                result.run_id,
                "sensor_displacement_vector_repeatability",
            )
        )

        sensor_phase_repeatability = sensor_phase_leave_one_out_observations(result)
        if sensor_phase_repeatability:
            sensor_phase_heatmap = Figure(figsize=(10.8, 7.0))
            FigureCanvasAgg(sensor_phase_heatmap)
            draw_sensor_phase_repeatability_heatmap_figure(
                sensor_phase_heatmap,
                sensor_phase_repeatability,
                phase,
            )
            self._figure_footer(sensor_phase_heatmap, result)
            output.extend(
                self._save_figure(
                    sensor_phase_heatmap,
                    directory,
                    result.run_id,
                    "sensor_by_phase_repeatability_heatmap",
                )
            )

        icc_observations = spatial_profile_icc_observations(result)
        if icc_observations:
            icc_figure = Figure(figsize=(10.2, 5.2))
            FigureCanvasAgg(icc_figure)
            draw_spatial_profile_icc_figure(icc_figure, icc_observations)
            self._figure_footer(icc_figure, result)
            output.extend(
                self._save_figure(
                    icc_figure,
                    directory,
                    result.run_id,
                    "supplementary_spatial_profile_icc",
                )
            )

        if "sweep_spatial_smoothness" in result.arrays:
            sensitivity = Figure(figsize=(8.2, 4.8))
            FigureCanvasAgg(sensitivity)
            sensitivity.subplots_adjust(left=0.105, right=0.985, top=0.90, bottom=0.20)
            sensitivity_ax = sensitivity.subplots()
            x = np.asarray(result.arrays["sweep_spatial_smoothness"])
            sensitivity_ax.plot(
                x,
                result.arrays["sweep_repeatability_rms_deg"],
                "-o",
                color="#2563EB",
                label="within-stratum repeatability RMS",
            )
            sensitivity_ax.plot(
                x,
                result.arrays["sweep_baseline_difference_deg"],
                "-o",
                color="#EA580C",
                label="baseline-to-robust departure",
            )
            sensitivity_ax.plot(
                x,
                result.arrays["sweep_spatial_roughness_deg"],
                "-o",
                color="#7C3AED",
                label="spatial roughness",
            )
            candidate = float(result.metrics["sweep_candidate_spatial_smoothness"])
            sensitivity_ax.axvline(
                candidate,
                color="#0F766E",
                linestyle="--",
                linewidth=1.4,
                label=f"review candidate {candidate:g}",
            )
            sensitivity_ax.set(
                title="Bounded smoothing sensitivity — no automatic promotion",
                xlabel="Spatial tangent smoothing",
                ylabel="Declared internal objective (deg)",
            )
            sensitivity_ax.grid(alpha=0.2)
            sensitivity_ax.legend(frameon=False, fontsize=8)
            self._figure_footer(sensitivity, result)
            output.extend(self._save_figure(sensitivity, directory, result.run_id, "smoothing_sensitivity"))
        return output

    @staticmethod
    def _supplementary_icc_scope(
        observations: Sequence[SpatialProfileICCObservation],
    ) -> dict[str, Any]:
        strata: list[dict[str, Any]] = []
        seen: set[tuple[str, str]] = set()
        for observation in observations:
            key = (observation.series, observation.movement)
            if key in seen:
                continue
            seen.add(key)
            strata.append(
                {
                    "experiment_series": observation.series,
                    "movement": observation.movement,
                    "recorded_direction": observation.recorded_direction,
                    "target_count": len(observation.target_sensor_ids),
                    "trial_count": len(observation.trial_ids),
                    "target_sensor_ids": list(observation.target_sensor_ids),
                    "target_placements": list(observation.target_placements),
                    "trial_ids": list(observation.trial_ids),
                }
            )
        return {
            "schema": "cervical-imu-lab.supplementary-icc/1",
            "undefined_groups": [
                observation.unavailable_reason for observation in observations
                if observation.computation is None
            ],
            "corpus_design": {
                "participant_count": 1,
                "session_count": 1,
                "attachment_configuration_count": 1,
                "experiment_series": {
                    "E1": "chronological recording block from the same participant/session",
                    "E2": "chronological recording block from the same participant/session",
                    "E3": "chronological recording block from the same participant/session",
                },
                "stratification": "experiment series and recorded movement direction",
            },
            "computed_estimand": {
                "coefficient": ICC_COEFFICIENT,
                "model": ICC_MODEL,
                "type": ICC_TYPE,
                "definition": ICC_DEFINITION,
                "confidence_interval": ICC_CI_METHOD,
                "targets": "seven non-anchored sensor locations S7/C6 through S1/C0",
                "measurement_occasions": "repeat trials within one series and direction",
                "metrics": [
                    "endpoint local-tangent-change spatial profile (deg)",
                    "endpoint displacement-magnitude spatial profile (mm)",
                ],
                "interpretation": (
                    "agreement of the ordered spatial profile for one randomly selected repeat "
                    "trial; not reliability of an individual sensor or participant"
                ),
            },
            "strata": strata,
            "not_estimable_from_this_corpus": [
                {
                    "quantity": "participant-level endpoint external-angle ICC",
                    "reason": (
                        "ICC requires multiple independent targets measured repeatedly; this corpus "
                        "contains only one participant"
                    ),
                },
                {
                    "quantity": "per-sensor participant-level ICC",
                    "reason": (
                        "each sensor placement has repeated trials for only one participant, so "
                        "between-participant target variance is unavailable"
                    ),
                },
                {
                    "quantity": "interday, remount, operator, or population reliability ICC",
                    "reason": (
                        "the retained trials use one day, one session, and one attachment "
                        "configuration"
                    ),
                },
            ],
            "limitations": [
                "sensor locations are ordered and spatially dependent rather than independent random targets",
                "the parametric F confidence intervals are therefore assumption-limited",
                (
                    "large between-sensor gradients can produce a high profile ICC despite "
                    "material absolute disagreement"
                ),
                "ICC is supplementary to trial-level LOTO disagreement and does not measure accuracy",
            ],
            "reporting_guidance": {
                "citation": "Koo TK, Li MY. J Chiropr Med. 2016;15(2):155-163.",
                "doi": "10.1016/j.jcm.2016.02.012",
                "url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC4913118/",
            },
        }

    @staticmethod
    def _trial_direction(summary: Any) -> str:
        if not isinstance(summary, Mapping):
            return ""
        direction = str(summary.get("direction", "")).strip().lower().replace("-", "_")
        aliases = {
            "e_to_f": "extension_to_flexion",
            "f_to_e": "flexion_to_extension",
        }
        return aliases.get(direction, direction)

    @staticmethod
    def _trial_overlay_figure(
        result: RunResult,
        phase: np.ndarray,
        summaries: Mapping[str, Any],
        series_colors: Mapping[str, str],
        figure_type,
        canvas_type,
        line_type,
        *,
        names: tuple[str, ...],
        title: str,
        direction_filter: str | None,
    ):
        """Render the same overlay contract for all trials or one direction."""

        fig = figure_type(figsize=(8.2, 4.8))
        canvas_type(fig)
        fig.subplots_adjust(left=0.105, right=0.985, top=0.90, bottom=0.20)
        ax = fig.subplots()
        present_series: set[str] = set()
        for name in names:
            values = result.trial_series[name]
            raw_summary = summaries.get(name, {})
            summary = raw_summary if isinstance(raw_summary, Mapping) else {}
            series = str(summary.get("series", name.split("_", 1)[0]))
            direction = ScientificExportService._trial_direction(summary)
            inconsistent = summary.get("gross_direction_sign_consistent") is False
            present_series.add(series)
            ax.plot(
                phase,
                values,
                color="#B91C1C" if inconsistent else series_colors.get(series, "#64748B"),
                linestyle="--" if direction == "flexion_to_extension" else "-",
                alpha=0.80 if inconsistent else 0.28,
                linewidth=1.35 if inconsistent else 0.9,
            )

        if names:
            stack = np.stack([result.trial_series[name] for name in names], axis=0)
            lower, median, upper = np.percentile(stack, (25, 50, 75), axis=0)
            ax.fill_between(phase, lower, upper, color="#0F766E", alpha=0.09, gid="iqr-band")
            ax.plot(phase, median, color="#0F766E", linewidth=2.4)
        else:
            ax.text(
                0.5,
                0.5,
                "No trials of this direction in the committed run",
                transform=ax.transAxes,
                ha="center",
                va="center",
                fontsize=8,
                color="#64748B",
            )
            if phase.size:
                ax.set_xlim(float(phase[0]), float(phase[-1]))

        ax.set(
            title=title,
            xlabel="Normalized extension-to-flexion phase (%)",
            ylabel=f"Signed external-angle change ({result.angle_unit}; CCW +)",
        )
        ax.grid(alpha=0.2)

        legend_series = tuple(series_colors) if direction_filter is None else tuple(
            series for series in series_colors if series in present_series
        )
        legend = [
            line_type([0], [0], color=series_colors[series], linewidth=1.5, label=series)
            for series in legend_series
        ]
        if direction_filter in (None, "extension_to_flexion"):
            legend.append(
                line_type([0], [0], color="#475569", linewidth=1.4, label="solid E-to-F")
            )
        if direction_filter in (None, "flexion_to_extension"):
            legend.append(
                line_type(
                    [0],
                    [0],
                    color="#475569",
                    linewidth=1.4,
                    linestyle="--",
                    label="dashed F-to-E",
                )
            )
        if names:
            legend.append(
                line_type([0], [0], color="#0F766E", linewidth=2.4, label="pooled median")
            )
        if any(
            isinstance(summaries.get(name), Mapping)
            and summaries[name].get("gross_direction_sign_consistent") is False
            for name in names
        ):
            legend.append(
                line_type(
                    [0],
                    [0],
                    color="#B91C1C",
                    linewidth=1.5,
                    label="direction-sign warning",
                )
            )
        if legend:
            ax.legend(handles=legend, frameon=False, fontsize=7, ncol=4, loc="upper left")
        return fig

    @staticmethod
    def _difference_figure(
        result: RunResult,
        phase: np.ndarray,
        summaries: Mapping[str, Any],
        series_colors: Mapping[str, str],
        figure_type,
        canvas_type,
    ):
        groups: dict[str, list[str]] = {}
        for name in result.trial_series:
            summary = summaries.get(name, {})
            if not isinstance(summary, Mapping) or not summary:
                continue
            key = f"{summary.get('series', '?')}::{summary.get('direction', '?')}"
            groups.setdefault(key, []).append(name)
        groups = {key: names for key, names in groups.items() if len(names) >= 2}
        if not groups:
            return None
        fig = figure_type(figsize=(8.2, 4.8))
        canvas_type(fig)
        fig.subplots_adjust(left=0.105, right=0.985, top=0.90, bottom=0.20)
        ax = fig.subplots()
        all_differences = []
        for names in groups.values():
            for name in names:
                others = [result.trial_series[item] for item in names if item != name]
                difference = np.asarray(result.trial_series[name]) - np.median(others, axis=0)
                all_differences.append(difference)
                summary = summaries[name]
                inconsistent = summary.get("gross_direction_sign_consistent") is False
                ax.plot(
                    phase,
                    difference,
                    color=(
                        "#B91C1C"
                        if inconsistent
                        else series_colors.get(str(summary.get("series")), "#64748B")
                    ),
                    linestyle=("--" if summary.get("direction") == "flexion_to_extension" else "-"),
                    alpha=0.80 if inconsistent else 0.32,
                    linewidth=1.35 if inconsistent else 0.9,
                )
        stack = np.stack(all_differences)
        ax.plot(
            phase,
            np.median(stack, axis=0),
            color="#0F766E",
            linewidth=2.2,
            label="median signed difference",
        )
        ax.axhline(0.0, color="#475569", linewidth=0.8)
        ax.set(
            title="Within-series/direction leave-one-trial-out differences",
            xlabel="Normalized extension-to-flexion phase (%)",
            ylabel=f"Signed external-angle difference ({result.angle_unit}; CCW +)",
        )
        ax.grid(alpha=0.2)
        ax.legend(frameon=False, fontsize=8)
        return fig

    @staticmethod
    def _figure_footer(figure, result: RunResult) -> None:
        from .figure_presentation import figure_metadata_enabled

        if not figure_metadata_enabled():
            return
        from cervical_imu_lab.video.draft_predictions import is_draft_run, LABEL

        if is_draft_run(result):
            figure.text(0.5, 0.98, LABEL, ha="center", va="top", color="#92400e", fontsize=11)
        figure.text(0.105, 0.080, f"run: {result.run_id}", fontsize=6.5, color="#475569")
        footer_width = max(72, int(float(figure.get_figwidth()) * 15.0))
        figure.text(
            0.105,
            0.020,
            fill(
                f"{result.evidence_tier.value} · frame: {result.frame}",
                width=footer_width,
            ),
            fontsize=6.2,
            color="#475569",
            va="bottom",
            linespacing=1.15,
        )

    @staticmethod
    def _save_figure(
        figure,
        directory: Path,
        run_id: str,
        stem: str,
    ) -> list[Path]:
        from .figure_typography import apply_figure_typography

        apply_figure_typography(figure)
        output = []
        for extension in ("svg", "pdf", "png"):
            path = directory / f"{run_id}_{stem}.{extension}"
            figure.savefig(path, dpi=300, metadata={"Creator": "Cervical IMU Lab"})
            output.append(path)
        return output


def _safe_key(value: str) -> str:
    return "".join(character if character.isalnum() else "_" for character in value).strip("_")
