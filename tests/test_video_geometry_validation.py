from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from cervical_imu_lab.video.geometry_validation import (
    GeometryEvidenceRole,
    GeometrySensitivityScenario,
    GeometrySource,
    GeometryValidationCase,
    build_geometry_sensitivity_matrix,
    build_geometry_validation_bundle,
    evaluate_geometry_case,
    evaluate_geometry_matrix,
    export_geometry_validation_bundle,
)
from cervical_imu_lab.video.validation_protocol import GeometrySensitivityCellManifest

SOURCE_HASH = "a" * 64
CONFIG_HASH = "b" * 64
PROTOCOL_HASH = "c" * 64
PARTITION_HASH = "d" * 64
CAMPAIGN_HASH = "e" * 64
SCHEDULE_HASH = "f" * 64
NOMINAL_SCENARIO = GeometrySensitivityScenario(scenario_id="nominal")
SCALE_DOWN_SCENARIO = GeometrySensitivityScenario(
    scenario_id="scale-down",
    apparent_scale_factor=0.99,
)
SCALE_UP_SCENARIO = GeometrySensitivityScenario(
    scenario_id="scale-up",
    apparent_scale_factor=1.01,
)
_NON_SCALE_FACTORS = (
    "holder_dimension_factor",
    "center_offset_parallel_delta_mm",
    "center_offset_normal_delta_mm",
    "camera_facing_sign",
    "initial_horizontal_translation_mm",
    "inter_holder_spacing_factor",
    "link_length_factor",
)


def _case(
    *,
    translation_x: float = 0.0,
    held_out: bool = True,
    scenario: GeometrySensitivityScenario = NOMINAL_SCENARIO,
) -> GeometryValidationCase:
    reference = np.asarray(
        [
            [[0.0, 0.0], [0.0, 20.0], [1.0, 40.0]],
            [[0.0, 0.0], [2.0, 20.0], [5.0, 40.0]],
            [[0.0, 0.0], [4.0, 20.0], [9.0, 40.0]],
        ]
    )
    candidate = reference + np.asarray([translation_x, 0.0])
    valid = np.ones((3, 3), dtype=bool)
    return GeometryValidationCase(
        series_id="E1",
        trial_id="E1_1",
        direction="E-to-F",
        source_video_sha256=SOURCE_HASH,
        configuration_sha256=CONFIG_HASH,
        protocol_sha256=PROTOCOL_HASH,
        partition_manifest_sha256=PARTITION_HASH,
        annotation_campaign_payload_sha256=CAMPAIGN_HASH,
        annotation_schedule_sha256=SCHEDULE_HASH,
        estimand_id="geometry-centre-disagreement",
        geometry_source=GeometrySource.VIDEO_HOLDER_SCALED,
        evidence_role=GeometryEvidenceRole.GEOMETRY_DERIVED,
        sensor_ids=("S8", "S7", "S6"),
        frame_indices=np.asarray([10, 11, 12]),
        presentation_timestamps_s=np.asarray([0.333, 0.367, 0.401]),
        reference_positions=reference,
        candidate_positions=candidate,
        reference_valid=valid,
        candidate_valid=valid,
        units="mm",
        reviewed_baseline_frame_index=10,
        expected_adjacent_lengths=np.asarray([20.0, 20.0]),
        scenario=scenario,
        held_out=held_out,
    )


def _locked_manifest(
    *scenarios: GeometrySensitivityScenario,
    waived_factors: tuple[str, ...] = (),
) -> GeometrySensitivityCellManifest:
    created = datetime(2026, 8, 27, 10, tzinfo=UTC)
    return GeometrySensitivityCellManifest(
        manifest_id="geometry-sensitivity-v1",
        expected_held_out_trial_ids=("E1_1",),
        expected_execution_configuration_sha256=(CONFIG_HASH,),
        scenario_payload_by_id={
            scenario.scenario_id: scenario.canonical_payload for scenario in scenarios
        },
        scenario_configuration_sha256_by_id={
            scenario.scenario_id: scenario.configuration_sha256 for scenario in scenarios
        },
        created_at_utc=created,
        factor_waivers_by_id={
            factor_id: {
                "factor_id": factor_id,
                "reason_code": "bounded_by_independent_evidence",
                "scientific_justification": (
                    "This compact unit fixture fixes the factor; the complete isolated "
                    "factor matrix is tested independently before any scientific run."
                ),
                "evidence_sha256": "1" * 64,
            }
            for factor_id in waived_factors
        },
    ).lock(created + timedelta(minutes=1))


def test_geometry_report_preserves_translation_and_s8_relative_invariance() -> None:
    report = evaluate_geometry_case(_case(translation_x=10.0))

    assert report.summary["coordinate_disagreement"]["median"] == pytest.approx(10.0)
    assert report.summary["s8_relative_coordinate_disagreement"]["maximum"] == pytest.approx(0.0)
    assert report.summary["candidate_coverage"] == 1.0
    assert report.scientific_scope["imu_used_for_method_selection"] is False
    assert report.scientific_scope["cad_or_3d_used"] is False


def test_geometry_validation_requires_held_out_evidence() -> None:
    with pytest.raises(ValueError, match="held-out"):
        _case(held_out=False)


def test_geometry_validation_requires_missing_coordinates_to_remain_nan() -> None:
    case = _case()
    candidate = np.asarray(case.candidate_positions).copy()
    valid = np.asarray(case.candidate_valid).copy()
    valid[1, 1] = False
    with pytest.raises(ValueError, match="must remain NaN"):
        GeometryValidationCase(
            series_id=case.series_id,
            trial_id=case.trial_id,
            direction=case.direction,
            source_video_sha256=case.source_video_sha256,
            configuration_sha256=case.configuration_sha256,
            protocol_sha256=case.protocol_sha256,
            partition_manifest_sha256=case.partition_manifest_sha256,
            annotation_campaign_payload_sha256=case.annotation_campaign_payload_sha256,
            annotation_schedule_sha256=case.annotation_schedule_sha256,
            estimand_id=case.estimand_id,
            geometry_source=case.geometry_source,
            evidence_role=case.evidence_role,
            sensor_ids=case.sensor_ids,
            frame_indices=case.frame_indices,
            presentation_timestamps_s=case.presentation_timestamps_s,
            reference_positions=case.reference_positions,
            candidate_positions=candidate,
            reference_valid=case.reference_valid,
            candidate_valid=valid,
            units=case.units,
            reviewed_baseline_frame_index=10,
        )


def test_geometry_sensitivity_matrix_is_deterministic_and_includes_facing() -> None:
    first = build_geometry_sensitivity_matrix()
    second = build_geometry_sensitivity_matrix()

    assert [item.configuration_sha256 for item in first] == [
        item.configuration_sha256 for item in second
    ]
    assert {item.camera_facing_sign for item in first} == {-1, 1}
    assert {item.inter_holder_spacing_factor for item in first} == {0.98, 1.0, 1.02}
    assert {item.link_length_factor for item in first} == {0.98, 1.0, 1.02}
    assert {item.center_offset_parallel_delta_mm for item in first} >= {-1.0, 0.0, 1.0}
    assert {item.center_offset_normal_delta_mm for item in first} >= {-1.0, 0.0, 1.0}
    assert any(item.hypothesis == "coordinate_translation_invariance" for item in first)
    manifest = _locked_manifest(*first)
    assert {
        row["status"] for row in manifest.factor_coverage_by_id.values()
    } == {"covered"}


def test_geometry_sensitivity_manifest_rejects_nominal_only_or_tampered_payload() -> None:
    with pytest.raises(ValueError, match="nominal-only"):
        _locked_manifest(NOMINAL_SCENARIO)

    tampered = dict(SCALE_UP_SCENARIO.canonical_payload)
    tampered["apparent_scale_factor"] = 1.02
    created = datetime(2026, 8, 27, 10, tzinfo=UTC)
    with pytest.raises(ValueError, match="hashes do not bind"):
        GeometrySensitivityCellManifest(
            manifest_id="geometry-sensitivity-tampered",
            expected_held_out_trial_ids=("E1_1",),
            expected_execution_configuration_sha256=(CONFIG_HASH,),
            scenario_payload_by_id={
                NOMINAL_SCENARIO.scenario_id: NOMINAL_SCENARIO.canonical_payload,
                SCALE_DOWN_SCENARIO.scenario_id: SCALE_DOWN_SCENARIO.canonical_payload,
                SCALE_UP_SCENARIO.scenario_id: tampered,
            },
            scenario_configuration_sha256_by_id={
                scenario.scenario_id: scenario.configuration_sha256
                for scenario in (
                    NOMINAL_SCENARIO,
                    SCALE_DOWN_SCENARIO,
                    SCALE_UP_SCENARIO,
                )
            },
            created_at_utc=created,
            factor_waivers_by_id={
                factor_id: {
                    "factor_id": factor_id,
                    "reason_code": "bounded_by_independent_evidence",
                    "scientific_justification": (
                        "This compact unit fixture fixes the factor; the complete isolated "
                        "factor matrix is tested independently before any scientific run."
                    ),
                    "evidence_sha256": "1" * 64,
                }
                for factor_id in _NON_SCALE_FACTORS
            },
        )


def test_geometry_sensitivity_matrix_accepts_both_sensor_centre_offset_axes() -> None:
    matrix = build_geometry_sensitivity_matrix(
        dimension_factors=(1.0,),
        center_offset_parallel_deltas_mm=(-0.5, 0.5),
        center_offset_normal_deltas_mm=(-0.25, 0.25),
        camera_facing_signs=(1,),
        inter_holder_spacing_factors=(1.0,),
        link_length_factors=(1.0,),
        scale_factors=(1.0,),
        include_nominal_only_translation_check=False,
    )

    assert {
        (item.center_offset_parallel_delta_mm, item.center_offset_normal_delta_mm)
        for item in matrix
    } == {(-0.5, -0.25), (-0.5, 0.25), (0.5, -0.25), (0.5, 0.25)}


def test_geometry_matrix_rejects_duplicate_trial_configuration() -> None:
    case = _case()
    with pytest.raises(ValueError, match="duplicate"):
        evaluate_geometry_matrix((case, case))


def test_geometry_case_identity_binds_coordinate_evidence() -> None:
    nominal = _case(translation_x=0.0)
    shifted = _case(translation_x=10.0)
    assert nominal.evidence_sha256 != shifted.evidence_sha256
    assert evaluate_geometry_case(nominal).case_id != evaluate_geometry_case(shifted).case_id


def test_geometry_bundle_requires_complete_predeclared_coverage_and_exports(tmp_path) -> None:
    cases = tuple(
        _case(scenario=scenario)
        for scenario in (
            NOMINAL_SCENARIO,
            SCALE_DOWN_SCENARIO,
            SCALE_UP_SCENARIO,
        )
    )
    reports = tuple(evaluate_geometry_case(case) for case in cases)
    bundle = build_geometry_validation_bundle(
        cases,
        expected_case_ids=tuple(report.case_id for report in reports),
        expected_trial_ids=(cases[0].trial_id,),
        expected_configuration_sha256=(CONFIG_HASH,),
        locked_sensitivity_manifest=_locked_manifest(
            NOMINAL_SCENARIO,
            SCALE_DOWN_SCENARIO,
            SCALE_UP_SCENARIO,
            waived_factors=_NON_SCALE_FACTORS,
        ),
    )
    payload = bundle.to_dict()

    assert payload["complete"] is True
    assert payload["expected_case_ids"] == payload["observed_case_ids"]
    assert payload["bundle_sha256"] == bundle.bundle_sha256
    assert export_geometry_validation_bundle(bundle, tmp_path / "geometry.json").is_file()
    with pytest.raises(ValueError, match="coverage"):
        build_geometry_validation_bundle(
            cases,
            expected_case_ids=("missing-case",),
            expected_trial_ids=(cases[0].trial_id,),
            expected_configuration_sha256=(CONFIG_HASH,),
            locked_sensitivity_manifest=_locked_manifest(
                NOMINAL_SCENARIO,
                SCALE_DOWN_SCENARIO,
                SCALE_UP_SCENARIO,
                waived_factors=_NON_SCALE_FACTORS,
            ),
        )


def test_geometry_bundle_requires_exact_locked_trial_config_scenario_cartesian_cells() -> None:
    nominal = _case(scenario=NOMINAL_SCENARIO)
    scale_down = _case(scenario=SCALE_DOWN_SCENARIO)
    scale_up = _case(scenario=SCALE_UP_SCENARIO)
    manifest = _locked_manifest(
        NOMINAL_SCENARIO,
        SCALE_DOWN_SCENARIO,
        SCALE_UP_SCENARIO,
        waived_factors=_NON_SCALE_FACTORS,
    )

    with pytest.raises(ValueError, match="every locked Cartesian"):
        build_geometry_validation_bundle(
            (nominal,),
            expected_case_ids=(nominal.evidence_sha256,),
            expected_trial_ids=(nominal.trial_id,),
            expected_configuration_sha256=(CONFIG_HASH,),
            locked_sensitivity_manifest=manifest,
        )

    bundle = build_geometry_validation_bundle(
        (nominal, scale_down, scale_up),
        expected_case_ids=(
            nominal.evidence_sha256,
            scale_down.evidence_sha256,
            scale_up.evidence_sha256,
        ),
        expected_trial_ids=(nominal.trial_id,),
        expected_configuration_sha256=(CONFIG_HASH,),
        locked_sensitivity_manifest=manifest,
    )
    assert set(bundle.to_dict()["observed_cell_ids"]) == set(manifest.expected_cell_ids)


def test_geometry_hashed_metadata_is_deeply_immutable() -> None:
    metadata = {"review": {"revision": 1}}
    base = _case()
    case = GeometryValidationCase(
        **{
            field: getattr(base, field)
            for field in base.__dataclass_fields__
            if field != "metadata"
        },
        metadata=metadata,
    )
    digest = case.evidence_sha256
    metadata["review"]["revision"] = 2

    assert case.metadata["review"]["revision"] == 1
    assert case.evidence_sha256 == digest
    with pytest.raises(TypeError):
        case.metadata["review"]["revision"] = 3
