from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from cervical_imu_lab.estimation.comparison_figure_data import (
    AttemptFigureState,
    ComparisonFigureId,
    ComparisonOutcome,
    FigureDataState,
    FigureDisplayMode,
    IncompatibleRunPolicy,
    adapt_comparison_run_result,
    build_comparison_figure_data,
    build_comparison_figure_run_set,
    build_imu_c1_data,
    build_imu_c3_data,
    build_imu_c8_data,
    load_comparison_figure_dataset,
    prepare_comparison_figure_run_set,
)
from cervical_imu_lab.estimation.comparison_runner import (
    AttemptOutput,
    AttemptRecord,
    AttemptStatus,
    ComparisonRunResult,
    RunState,
    build_attempts,
)
from cervical_imu_lab.estimation.comparison_specs import (
    AlgorithmConfiguration,
    AnalysisScope,
    ComparisonFamily,
    ComparisonManifest,
    ComparisonMode,
    EvidenceDigest,
    FunctionalAxisSource,
    FunctionalAxisSpec,
    GyroscopeBiasPolicy,
    OrientationEstimator,
    ReconstructionMode,
    ReconstructionSpec,
    ScopeKind,
    StaticCalibrationSource,
    StaticCalibrationSpec,
    generate_fixed_27_cell_configurations,
)
from cervical_imu_lab.persistence.comparison_bundle import export_comparison_bundle
from cervical_imu_lab.services.comparison_figure_renderers import render_comparison_figure

SENSORS = ("S8", "S7", "S6", "S5", "S4", "S3", "S2", "S1")
TRIALS = ("E1_1", "E2_2")


def _configuration(
    orientation: OrientationEstimator,
    *,
    bias: GyroscopeBiasPolicy = GyroscopeBiasPolicy.EXTERNAL_STATIC_PREBIAS,
    diagnostic_only: bool = False,
) -> AlgorithmConfiguration:
    return AlgorithmConfiguration(
        orientation=orientation,
        bias_policy=bias,
        static_calibration=StaticCalibrationSpec(StaticCalibrationSource.AUTOMATIC_QUIET_WINDOW),
        functional_axis=FunctionalAxisSpec(FunctionalAxisSource.SAME_TRIAL),
        reconstruction=ReconstructionSpec(ReconstructionMode.ROBUST_SPATIAL, 0.2, 3.0),
        diagnostic_only=diagnostic_only,
    )


def _manifest(
    reference: AlgorithmConfiguration,
    comparators: tuple[AlgorithmConfiguration, ...],
    *,
    family: ComparisonFamily = ComparisonFamily.MATCHED_ORIENTATION,
) -> ComparisonManifest:
    return ComparisonManifest(
        family=family,
        mode=ComparisonMode.SCIENTIFIC_COMPARABLE,
        scope=AnalysisScope(ScopeKind.EXPLICIT_TRIALS, TRIALS),
        reference=reference,
        comparators=comparators,
        sources=tuple(
            EvidenceDigest(f"trial:{trial_id}", f"{index + 1:x}" * 64)
            for index, trial_id in enumerate(TRIALS)
        ),
        code_identity=EvidenceDigest("source_tree", "f" * 64),
    )


def _factor(configuration: AlgorithmConfiguration) -> float:
    if configuration.grid_cell is not None:
        cell = configuration.grid_cell
        huber = 0.0 if cell.spatial_lambda == 0.0 else 0.002 * cell.huber_threshold_deg
        return 1.0 + 0.01 * cell.tau_acc_s + 0.10 * cell.spatial_lambda + huber
    return {
        OrientationEstimator.CAUSAL_VQF_6D: 1.0,
        OrientationEstimator.OFFLINE_VQF_6D: (
            1.16
            if configuration.bias_policy is GyroscopeBiasPolicy.NATIVE_VQF_RAW_GYRO
            else 1.12
        ),
        OrientationEstimator.COMPLEMENTARY_6D: 1.25,
        OrientationEstimator.GYRO_ONLY: 1.75,
    }[configuration.orientation]


def _output(
    trial_id: str,
    configuration: AlgorithmConfiguration,
    *,
    common_pipeline_sha256: str,
    source_sha256: str,
    invalid_schema: bool = False,
    violate_lambda_zero: bool = False,
) -> AttemptOutput:
    time_s = np.asarray([0.0, 1.0, 2.0, 3.0])
    phase = np.asarray([0.0, 100.0 / 3.0, 200.0 / 3.0, 100.0])
    factor = _factor(configuration)
    if (
        violate_lambda_zero
        and configuration.grid_cell is not None
        and configuration.grid_cell.spatial_lambda == 0.0
        and configuration.grid_cell.huber_threshold_deg == 6.0
    ):
        factor += 0.01
    sensor_number = np.arange(8, dtype=float)[None, :]
    phase_fraction = (phase / 100.0)[:, None]
    functional = factor * (4.0 * phase_fraction + 0.2 * sensor_number)
    position = np.zeros((4, 8, 3), dtype=float)
    position[:, :, 0] = factor * phase_fraction * sensor_number
    position[:, :, 1] = factor * 0.5 * phase_fraction * sensor_number
    position[:, 0] = 0.0
    external = factor * phase * 0.2
    valid = np.ones((4, 8), dtype=np.bool_)
    if invalid_schema:
        valid[1, 2] = False  # finite values intentionally violate the NaN-at-invalid contract
    arrays: dict[str, np.ndarray] = {
        "time_s": time_s,
        "phase_percent": phase,
        "external_angle_deg": external,
        "functional_orientation_deg": functional,
        "sensing_centre_position_mm": position,
        "valid_mask": valid,
    }
    if configuration.orientation is OrientationEstimator.OFFLINE_VQF_6D:
        bias = np.full((4, 8, 3), 0.01 * factor)
        sigma = np.full((4, 8), 0.001 * factor)
        rest = np.zeros((4, 8), dtype=np.bool_)
        rest[0] = True
        arrays.update(
            {
                "gyro_bias_rad_s": bias,
                "gyro_bias_sigma_rad_s": sigma,
                "rest_detected": rest,
            }
        )
    series = trial_id.split("_", 1)[0]
    direction = "extension_to_flexion" if trial_id.endswith("1") else "flexion_to_extension"
    return AttemptOutput(
        arrays,
        metadata={
            "schema": "cervical_imu_lab.imu_comparison_attempt_output.v1",
            "trial_id": trial_id,
            "series_id": series,
            "direction": direction,
            "sensor_ids": list(SENSORS),
            "anchor_sensor_id": "S8",
            "anchor_is_constructed_zero": True,
            "coordinate_frame": "S8/C7 body-relative physiological +X anterior +Y cranial",
            "estimand_id": "external_sensor_centre_curve_and_functional_orientation",
            "geometry_sha256": "a" * 64,
            "configuration_sha256": configuration.configuration_sha256,
            "common_pipeline_sha256": common_pipeline_sha256,
            "source_sha256": source_sha256,
            "units": {
                "time_s": "s",
                "phase_percent": "%",
                "external_angle_deg": "deg",
                "functional_orientation_deg": "deg",
                "sensing_centre_position_mm": "mm",
            },
        },
        valid_observation_count=int(valid.sum()),
        missing_observation_count=int((~valid).sum()),
    )


def _result(
    manifest: ComparisonManifest,
    *,
    statuses: dict[tuple[str, str], AttemptStatus] | None = None,
    invalid: set[tuple[str, str]] | None = None,
    violate_lambda_zero: bool = False,
) -> ComparisonRunResult:
    statuses = statuses or {}
    invalid = invalid or set()
    records: list[AttemptRecord] = []
    for attempt in build_attempts(manifest):
        key = (attempt.trial_id, attempt.configuration.configuration_sha256)
        status = statuses.get(key, AttemptStatus.COMPLETED)
        output = None
        message = ""
        exception = ""
        if status in {AttemptStatus.COMPLETED, AttemptStatus.CACHED}:
            output = _output(
                attempt.trial_id,
                attempt.configuration,
                common_pipeline_sha256=manifest.common_pipeline.common_pipeline_sha256,
                source_sha256=next(
                    item.sha256
                    for item in manifest.sources
                    if item.name == f"trial:{attempt.trial_id}"
                ),
                invalid_schema=key in invalid,
                violate_lambda_zero=violate_lambda_zero,
            )
        else:
            message = f"synthetic {status.value}"
            exception = "RuntimeError" if status is AttemptStatus.FAILED else ""
        records.append(AttemptRecord(attempt, status, 0.0, output, message, exception))
    record_statuses = {item.status for item in records}
    if record_statuses & {AttemptStatus.CANCELLED, AttemptStatus.NOT_ATTEMPTED_CANCELLED}:
        state = RunState.CANCELLED
    elif record_statuses & {AttemptStatus.FAILED, AttemptStatus.MISSING}:
        state = RunState.COMPLETE_WITH_FAILURES
    else:
        state = RunState.COMPLETE
    return ComparisonRunResult(manifest, state, tuple(records), 1.0)


def _matched_dataset(*comparators: AlgorithmConfiguration):
    reference = _configuration(OrientationEstimator.CAUSAL_VQF_6D)
    manifest = _manifest(reference, tuple(comparators))
    return adapt_comparison_run_result(_result(manifest))


def _grid_dataset(*, violate_lambda_zero: bool = False):
    reference = _configuration(OrientationEstimator.CAUSAL_VQF_6D)
    configurations = generate_fixed_27_cell_configurations(reference)
    manifest = _manifest(reference, configurations, family=ComparisonFamily.FIXED_PARAMETER_GRID)
    return adapt_comparison_run_result(
        _result(manifest, violate_lambda_zero=violate_lambda_zero)
    )


def _bias_dataset():
    external = _configuration(OrientationEstimator.OFFLINE_VQF_6D)
    native = _configuration(
        OrientationEstimator.OFFLINE_VQF_6D,
        bias=GyroscopeBiasPolicy.NATIVE_VQF_RAW_GYRO,
    )
    manifest = _manifest(external, (native,), family=ComparisonFamily.OFFLINE_VQF_BIAS_POLICY)
    return adapt_comparison_run_result(_result(manifest))


def test_completed_output_schema_is_strict_and_never_falls_back_to_reference() -> None:
    comparator = _configuration(OrientationEstimator.COMPLEMENTARY_6D)
    reference = _configuration(OrientationEstimator.CAUSAL_VQF_6D)
    manifest = _manifest(reference, (comparator,))
    invalid_key = (TRIALS[0], comparator.configuration_sha256)
    dataset = adapt_comparison_run_result(_result(manifest, invalid={invalid_key}))

    invalid_attempt = dataset.attempt(TRIALS[0], comparator)
    assert invalid_attempt.state is AttemptFigureState.UNAVAILABLE
    assert "NaN" in invalid_attempt.reason
    c1 = build_imu_c1_data(dataset)
    row = next(
        item
        for item in c1.table("paired_effects").records()
        if item["trial_id"] == TRIALS[0]
    )
    assert row["state"] == "unavailable"
    assert row["value"] is None


def test_c1_uses_paired_trial_estimands_and_excludes_s8_from_spatial_rms() -> None:
    comparator = _configuration(OrientationEstimator.COMPLEMENTARY_6D)
    dataset = _matched_dataset(comparator)
    first = build_imu_c1_data(dataset)
    second = build_imu_c1_data(dataset)

    assert first.sha256 == second.sha256
    rows = first.table("paired_effects").records()
    spatial = next(
        row
        for row in rows
        if row["trial_id"] == TRIALS[0]
        and row["outcome"] == ComparisonOutcome.WHOLE_CHAIN_RMS_MM.value
    )
    reference_data = dataset.attempt(TRIALS[0], dataset.result.manifest.reference).data
    comparator_data = dataset.attempt(TRIALS[0], comparator).data
    assert reference_data is not None and comparator_data is not None
    expected = np.sqrt(
        np.mean(
            np.sum(
                np.square(
                    comparator_data.sensing_centre_position_mm[:, 1:]
                    - reference_data.sensing_centre_position_mm[:, 1:]
                ),
                axis=2,
            )
        )
    )
    assert spatial["value"] == pytest.approx(expected)
    assert spatial["expected_observations"] == 4 * 7
    assert "not_accuracy" in first.to_dict()["scientific_interpretation"]


def test_overlay_limit_switches_to_small_multiples_and_rejects_forced_overplot() -> None:
    comparators = (
        _configuration(OrientationEstimator.OFFLINE_VQF_6D),
        _configuration(OrientationEstimator.COMPLEMENTARY_6D),
        _configuration(OrientationEstimator.GYRO_ONLY, diagnostic_only=True),
    )
    dataset = _matched_dataset(*comparators)
    assert build_imu_c1_data(dataset).display_mode is FigureDisplayMode.SMALL_MULTIPLES
    with pytest.raises(ValueError, match="reference plus two"):
        build_imu_c1_data(dataset, display_mode=FigureDisplayMode.OVERLAY)


def test_selected_run_set_merges_only_compatible_prespecified_comparators() -> None:
    offline = _matched_dataset(_configuration(OrientationEstimator.OFFLINE_VQF_6D))
    complementary = _matched_dataset(_configuration(OrientationEstimator.COMPLEMENTARY_6D))

    run_set = prepare_comparison_figure_run_set((offline, complementary))
    figures = build_comparison_figure_run_set(run_set, ComparisonFigureId.IMU_C1)

    assert len(run_set.partitions) == 1
    assert len(run_set.partitions[0].result.manifest.comparators) == 2
    assert len(figures) == 1
    assert len(figures[0].comparator_configuration_sha256) == 2
    assert len(figures[0].provenance.selected_runs) == 2
    rows = figures[0].table("paired_effects").records()
    assert len(rows) == 2 * len(TRIALS) * 4


def test_selected_run_set_rejects_or_partitions_incompatible_families() -> None:
    matched = _matched_dataset(_configuration(OrientationEstimator.OFFLINE_VQF_6D))
    grid = _grid_dataset()
    with pytest.raises(ValueError, match="not scientifically comparable"):
        prepare_comparison_figure_run_set((matched, grid))

    partitioned = prepare_comparison_figure_run_set(
        (matched, grid), on_incompatible=IncompatibleRunPolicy.PARTITION
    )
    assert len(partitioned.partitions) == 2
    assert partitioned.issues


def test_c3_marks_and_verifies_lambda_zero_structural_equivalence() -> None:
    verified = build_imu_c3_data(_grid_dataset())
    equivalence = verified.table("lambda_zero_equivalence").records()
    assert len(equivalence) == 3
    assert {row["status"] for row in equivalence} == {"verified"}
    inactive = [
        row for row in verified.table("interaction_cells").records() if row["huber_structurally_inactive"]
    ]
    assert len(inactive) == 18  # 9 cells × two direction strata
    assert all(row["equivalence_status"] == "verified" for row in inactive)
    assert {row["orientation_branch"] for row in inactive} == {"causal_vqf_6d"}

    violated = build_imu_c3_data(_grid_dataset(violate_lambda_zero=True))
    statuses = {row["status"] for row in violated.table("lambda_zero_equivalence").records()}
    assert "violated" in statuses
    assert violated.state is FigureDataState.PARTIAL


def test_c8_preserves_failed_missing_cancelled_and_schema_unavailable_states() -> None:
    comparator = _configuration(OrientationEstimator.COMPLEMENTARY_6D)
    reference = _configuration(OrientationEstimator.CAUSAL_VQF_6D)
    manifest = _manifest(reference, (comparator,))
    statuses = {
        (TRIALS[0], reference.configuration_sha256): AttemptStatus.FAILED,
        (TRIALS[0], comparator.configuration_sha256): AttemptStatus.MISSING,
        (TRIALS[1], reference.configuration_sha256): AttemptStatus.CANCELLED,
    }
    invalid = {(TRIALS[1], comparator.configuration_sha256)}
    data = build_imu_c8_data(
        adapt_comparison_run_result(_result(manifest, statuses=statuses, invalid=invalid))
    )

    states = {row["figure_state"] for row in data.table("attempt_coverage").records()}
    assert states == {"failed", "missing", "cancelled", "unavailable"}
    assert data.state is FigureDataState.PARTIAL


def test_bundle_loader_attaches_bundle_and_result_hashes(tmp_path: Path) -> None:
    comparator = _configuration(OrientationEstimator.COMPLEMENTARY_6D)
    result = _result(_manifest(_configuration(OrientationEstimator.CAUSAL_VQF_6D), (comparator,)))
    path = export_comparison_bundle(result, tmp_path / "comparison.imucmp")

    dataset = load_comparison_figure_dataset(path)

    assert dataset.provenance.bundle_path == str(path.resolve())
    assert dataset.provenance.bundle_sha256 is not None
    assert dataset.provenance.result_sha256 is not None
    assert len(dataset.provenance.bundle_sha256) == 64


def test_imu_c1_through_c9_render_headlessly_or_report_honest_unavailability() -> None:
    offline = _configuration(OrientationEstimator.OFFLINE_VQF_6D)
    gyro = _configuration(OrientationEstimator.GYRO_ONLY, diagnostic_only=True)
    matched_offline = _matched_dataset(offline)
    matched_gyro = _matched_dataset(gyro)
    grid = _grid_dataset()
    bias = _bias_dataset()

    figure_data = (
        build_comparison_figure_data(matched_offline, ComparisonFigureId.IMU_C1),
        build_comparison_figure_data(matched_offline, ComparisonFigureId.IMU_C2),
        build_comparison_figure_data(grid, ComparisonFigureId.IMU_C3),
        build_comparison_figure_data(grid, ComparisonFigureId.IMU_C4),
        build_comparison_figure_data(matched_offline, ComparisonFigureId.IMU_C5),
        build_comparison_figure_data(matched_gyro, ComparisonFigureId.IMU_C6),
        build_comparison_figure_data(bias, ComparisonFigureId.IMU_C7),
        build_comparison_figure_data(matched_offline, ComparisonFigureId.IMU_C8),
        build_comparison_figure_data(matched_offline, ComparisonFigureId.IMU_C9),
    )
    for data in figure_data:
        assert data.state is not FigureDataState.UNAVAILABLE, data.message
        rendered = render_comparison_figure(data)
        assert rendered.rendered
        assert rendered.figure is not None
        rendered.figure.canvas.draw()

    unavailable = build_comparison_figure_data(matched_offline, ComparisonFigureId.IMU_C7)
    assert unavailable.state is FigureDataState.UNAVAILABLE
    rendered = render_comparison_figure(unavailable)
    assert not rendered.rendered
    assert rendered.figure is None


def test_c3_rejects_mixed_unit_outcome() -> None:
    with pytest.raises(ValueError, match="separated angular or spatial"):
        build_imu_c3_data(
            _grid_dataset(), outcome=ComparisonOutcome.WHOLE_PHASE_EXTERNAL_ANGLE_RMS_DEG
        )
