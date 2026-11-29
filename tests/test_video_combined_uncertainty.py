from __future__ import annotations

from dataclasses import replace

import pytest

from cervical_imu_lab.video.combined_uncertainty import (
    ContinuousUncertaintySource,
    DiscreteAlternative,
    DiscreteScenarioSet,
    JointUncertaintyPlan,
    ResultQuantityClass,
    SamplingDistribution,
    UncertaintyComponentKind,
    export_joint_uncertainty_report,
    holder_measurement_evaluator,
    propagate_joint_uncertainty,
    stage_k7_completeness,
)


def _plan(*, probabilities: bool = False) -> JointUncertaintyPlan:
    nominal = {
        "lower_x_px": 10.0,
        "lower_y_px": 30.0,
        "upper_x_px": 10.0,
        "upper_y_px": 50.0,
        "edge_height_mm": 12.0,
        "offset_parallel_mm": 0.0,
        "offset_normal_mm": 3.0,
        "facing_sign": 1.0,
        "video_scale_mm_per_px": 0.6,
        "neutral_angle_deg": 90.0,
        "synchronization_offset_s": 0.05,
        "observation_time_s": 2.0,
    }
    sources = (
        ContinuousUncertaintySource(
            "annotation", "lower_x_px", UncertaintyComponentKind.ANNOTATION, 0.3, "px",
            evidence="repeated manual endpoints", evidence_sha256="a" * 64
        ),
        ContinuousUncertaintySource(
            "inter-rater", "lower_y_px", UncertaintyComponentKind.INTER_RATER, 0.2, "px",
            evidence="reviewer campaign", evidence_sha256="b" * 64
        ),
        ContinuousUncertaintySource(
            "holder dimension",
            "edge_height_mm",
            UncertaintyComponentKind.HOLDER_DIMENSION,
            0.1,
            "mm",
            evidence="holder metrology",
            evidence_sha256="c" * 64,
        ),
        ContinuousUncertaintySource(
            "centre offset",
            "offset_normal_mm",
            UncertaintyComponentKind.SENSOR_CENTER_OFFSET,
            0.1,
            "mm",
            evidence="sensor-centre metrology",
            evidence_sha256="c" * 64,
        ),
        ContinuousUncertaintySource(
            "video scale",
            "video_scale_mm_per_px",
            UncertaintyComponentKind.VIDEO_SCALE,
            0.01,
            "mm/px",
            evidence="scale study",
            evidence_sha256="c" * 64,
        ),
        ContinuousUncertaintySource(
            "synchronization",
            "synchronization_offset_s",
            UncertaintyComponentKind.SYNCHRONIZATION,
            0.01,
            "s",
            evidence="synchronization ensemble",
            evidence_sha256="f" * 64,
        ),
        ContinuousUncertaintySource(
            "neutral", "neutral_angle_deg", UncertaintyComponentKind.NEUTRAL_REFERENCE, 0.4, "deg",
            evidence="neutral interval", evidence_sha256="1" * 64
        ),
        ContinuousUncertaintySource(
            "tracker",
            "upper_x_px",
            UncertaintyComponentKind.TRACKER_VARIABILITY,
            0.4,
            "px",
            distribution=SamplingDistribution.RECTANGULAR,
            evidence="held-out tracker variability",
            evidence_sha256="b" * 64,
        ),
    )
    alternatives = (
        DiscreteAlternative(
            "facing-positive",
            {"facing_sign": 1.0},
            0.5 if probabilities else None,
            evidence="documented positive-facing hypothesis",
        ),
        DiscreteAlternative(
            "facing-negative",
            {"facing_sign": -1.0},
            0.5 if probabilities else None,
            evidence="documented negative-facing hypothesis",
        ),
    )
    return JointUncertaintyPlan(
        protocol_sha256="3" * 64,
        configuration_sha256="4" * 64,
        nominal_parameters=nominal,
        continuous_sources=sources,
        scenario_sets=(
            DiscreteScenarioSet(
                "facing model",
                UncertaintyComponentKind.MODEL_FORM,
                alternatives,
                evidence_sha256="c" * 64,
                probability_basis_sha256="5" * 64 if probabilities else None,
            ),
        ),
        quantity_classes={
            "holder_angle_deg": ResultQuantityClass.MEASUREMENT_UNCERTAINTY,
            "neutral_relative_holder_angle_deg": ResultQuantityClass.MEASUREMENT_UNCERTAINTY,
            "sensor_center_x_mm": ResultQuantityClass.MEASUREMENT_UNCERTAINTY,
            "sensor_center_y_mm": ResultQuantityClass.MEASUREMENT_UNCERTAINTY,
            "synchronized_video_time_s": ResultQuantityClass.MEASUREMENT_UNCERTAINTY,
        },
        upstream_artifact_sha256={
            "annotation_campaign": "a" * 64,
            "tracker_metrics": "b" * 64,
            "geometry_validation": "c" * 64,
            "synchronization_validation": "f" * 64,
            "batch_validation": "6" * 64,
            "provenance_bundle": "1" * 64,
        },
    )


def test_joint_uncertainty_keeps_nonprobabilistic_models_separate() -> None:
    plan = _plan(probabilities=False)
    report = propagate_joint_uncertainty(plan, holder_measurement_evaluator, samples=800, seed=7)

    assert len(report.scenarios) == 2
    assert report.weighted_mixture is None
    assert report.stage_k7_completeness["complete"] is True
    assert "sensor_center_x_mm" in report.scenario_envelopes
    assert report.scientific_scope["non_probabilistic_model_alternatives_pooled"] is False
    assert set(report.one_at_a_time_standard_uncertainty) == {
        source.name for source in plan.continuous_sources
    }


def test_joint_uncertainty_can_mix_only_declared_probabilities() -> None:
    report = propagate_joint_uncertainty(
        _plan(probabilities=True), holder_measurement_evaluator, samples=600, seed=11
    )

    assert report.weighted_mixture is not None
    assert report.weighted_mixture["holder_angle_deg"].count == 600


def test_stage_k7_completeness_reports_missing_components() -> None:
    plan = JointUncertaintyPlan(
        protocol_sha256="3" * 64,
        configuration_sha256="4" * 64,
        nominal_parameters={"x": 0.0},
        continuous_sources=(
            ContinuousUncertaintySource(
                "annotation", "x", UncertaintyComponentKind.ANNOTATION, 1.0, "px",
                evidence="annotation study", evidence_sha256="a" * 64
            ),
        ),
        quantity_classes={"x": ResultQuantityClass.MEASUREMENT_UNCERTAINTY},
    )

    status = stage_k7_completeness(plan)
    assert status["complete"] is False
    assert "synchronization" in status["missing_component_kinds"]
    assert "model_form_or_out_of_plane" in status["missing_component_kinds"]


def test_unknown_systematic_does_not_replace_model_form_or_out_of_plane() -> None:
    nominal = {"x": 0.0}
    sources = tuple(
        ContinuousUncertaintySource(
            kind.value,
            "x",
            kind,
            1.0,
            "arbitrary",
            evidence=f"evidence for {kind.value}",
            evidence_sha256=f"{index:x}" * 64,
        )
        for index, kind in enumerate(
            (
                UncertaintyComponentKind.ANNOTATION,
                UncertaintyComponentKind.INTER_RATER,
                UncertaintyComponentKind.HOLDER_DIMENSION,
                UncertaintyComponentKind.SENSOR_CENTER_OFFSET,
                UncertaintyComponentKind.VIDEO_SCALE,
                UncertaintyComponentKind.SYNCHRONIZATION,
                UncertaintyComponentKind.NEUTRAL_REFERENCE,
                UncertaintyComponentKind.TRACKER_VARIABILITY,
                UncertaintyComponentKind.UNKNOWN_SYSTEMATIC,
            ),
            start=1,
        )
    )
    plan = JointUncertaintyPlan(
        protocol_sha256="3" * 64,
        configuration_sha256="4" * 64,
        nominal_parameters=nominal,
        continuous_sources=sources,
        quantity_classes={"x": ResultQuantityClass.UNKNOWN_SYSTEMATIC},
    )

    status = stage_k7_completeness(plan)
    assert status["complete"] is False
    assert "unknown_systematic" in status["present_component_kinds"]
    assert "model_form_or_out_of_plane" in status["missing_component_kinds"]


def test_k7_component_evidence_must_match_its_upstream_artifact() -> None:
    plan = _plan()
    changed = replace(
        plan,
        upstream_artifact_sha256={
            **dict(plan.upstream_artifact_sha256),
            "tracker_metrics": "9" * 64,
        },
    )

    status = stage_k7_completeness(changed)
    assert status["complete"] is False
    assert "upstream_evidence_mismatch:inter-rater" in status[
        "missing_component_kinds"
    ]
    assert "upstream_evidence_mismatch:tracker" in status[
        "missing_component_kinds"
    ]


def test_discrete_scenario_evidence_is_bound_into_the_plan_digest() -> None:
    plan = _plan()
    scenario = plan.scenario_sets[0]
    changed = replace(
        plan,
        scenario_sets=(replace(scenario, evidence_sha256="d" * 64),),
        upstream_artifact_sha256={
            **dict(plan.upstream_artifact_sha256),
            "geometry_validation": "d" * 64,
        },
    )

    assert changed.plan_sha256 != plan.plan_sha256


def test_uncertainty_plan_and_report_are_immutable_and_exportable(tmp_path) -> None:
    plan = _plan(probabilities=True)
    original_hash = plan.plan_sha256

    with pytest.raises(TypeError):
        plan.nominal_parameters["lower_x_px"] = 99.0
    assert plan.plan_sha256 == original_hash

    report = propagate_joint_uncertainty(plan, holder_measurement_evaluator, samples=300, seed=2)
    payload = report.to_dict()
    assert payload["complete"] is True
    assert payload["report_sha256"] == report.report_sha256
    assert payload["scientific_scope"]["probability_basis_sha256"] == ["5" * 64]
    assert payload["upstream_artifact_sha256"]["tracker_metrics"] == "b" * 64
    assert export_joint_uncertainty_report(report, tmp_path / "uncertainty.json").is_file()
