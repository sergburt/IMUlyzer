"""Strict typed Stage K acceptance-criteria artifact tests."""

from __future__ import annotations

import copy
from datetime import UTC, datetime, timedelta

import pytest

from cervical_imu_lab.video.acceptance_criteria import (
    AcceptanceComparator,
    AcceptanceCriteriaArtifact,
    AcceptanceCriteriaBindings,
    AcceptanceCriteriaValidationError,
    AcceptanceCriterion,
    AcceptanceUnit,
    PilotEvidenceBasis,
    export_acceptance_criteria_artifact,
    load_acceptance_criteria_artifact,
    validate_acceptance_criteria_artifact,
)

CREATED = datetime(2026, 8, 1, 9, 0, tzinfo=UTC)
PILOT_COMPLETED = CREATED + timedelta(hours=2)
LOCKED = PILOT_COMPLETED + timedelta(hours=1)
CONFIGURATIONS = ("5" * 64, "6" * 64)


def _criterion(
    criterion_id: str = "point_p95_px",
    *,
    estimand_id: str = "point_disagreement",
    statistic_id: str = "p95",
    comparator: AcceptanceComparator = AcceptanceComparator.LESS_THAN_OR_EQUAL,
    threshold: float = 3.0,
    unit: AcceptanceUnit = AcceptanceUnit.PIXEL,
) -> AcceptanceCriterion:
    return AcceptanceCriterion(
        criterion_id=criterion_id,
        estimand_id=estimand_id,
        statistic_id=statistic_id,
        comparator=comparator,
        threshold=threshold,
        unit=unit,
        pilot_basis_id="pilot_basis_v1",
        threshold_derivation_id="pilot_p95_plus_margin_v1",
    )


def _artifact(*, criteria: tuple[AcceptanceCriterion, ...] | None = None) -> AcceptanceCriteriaArtifact:
    rows = criteria or (
        _criterion(),
        _criterion(
            "measured_coverage_min",
            estimand_id="measured_coverage",
            statistic_id="fraction",
            comparator=AcceptanceComparator.GREATER_THAN_OR_EQUAL,
            threshold=0.8,
            unit=AcceptanceUnit.FRACTION,
        ),
    )
    return AcceptanceCriteriaArtifact(
        criteria_set_id="stage_k_acceptance_v1",
        created_at_utc=CREATED,
        locked_at_utc=LOCKED,
        pilot_basis=PilotEvidenceBasis(
            basis_id="pilot_basis_v1",
            pilot_trial_ids=("E2_1", "E1_1"),
            pilot_evidence_sha256="1" * 64,
            pilot_summary_sha256="2" * 64,
            derivation_protocol_id="pilot_threshold_derivation_v1",
            completed_at_utc=PILOT_COMPLETED,
        ),
        bindings=AcceptanceCriteriaBindings(
            protocol_id="stage_k_validation",
            protocol_version="1.0.0",
            protocol_binding_sha256="3" * 64,
            partition_manifest_sha256="4" * 64,
            configuration_matrix_sha256="7" * 64,
            expected_configuration_sha256=tuple(reversed(CONFIGURATIONS)),
        ),
        expected_estimand_ids=tuple(row.estimand_id for row in reversed(rows)),
        criteria=tuple(reversed(rows)),
    )


def test_artifact_is_canonical_numeric_pilot_and_configuration_bound(tmp_path) -> None:
    artifact = _artifact()
    payload = artifact.to_dict()

    assert [row["criterion_id"] for row in payload["criteria"]] == [
        "measured_coverage_min",
        "point_p95_px",
    ]
    assert payload["bindings"]["expected_configuration_sha256"] == sorted(CONFIGURATIONS)
    assert payload["pilot_basis"]["pilot_trial_ids"] == ["E1_1", "E2_1"]
    assert len(artifact.artifact_sha256) == 64
    assert artifact.criteria_by_id["point_p95_px"].accepts(3.0) is True
    assert artifact.criteria_by_id["point_p95_px"].accepts(3.01) is False
    assert artifact.criteria_by_id["measured_coverage_min"].accepts(0.8) is True

    path = export_acceptance_criteria_artifact(artifact, tmp_path)
    loaded = load_acceptance_criteria_artifact(
        path,
        expected_artifact_sha256=artifact.artifact_sha256,
        expected_protocol_binding_sha256="3" * 64,
        expected_configuration_matrix_sha256="7" * 64,
        expected_configuration_sha256=CONFIGURATIONS,
        evaluation_started_at_utc=LOCKED + timedelta(seconds=1),
    )
    assert loaded == artifact


@pytest.mark.parametrize(
    ("field", "value", "match"),
    (
        ("criterion_id", "threshold described in notes", "canonical"),
        ("estimand_id", "unspecified", "non-placeholder"),
        ("comparator", "maximum", "supported operator"),
        ("unit", "see notes", "canonical unit"),
        ("threshold", "3.0", "JSON number"),
    ),
)
def test_criterion_rejects_generic_text_and_untyped_thresholds(field, value, match) -> None:
    values = {
        "criterion_id": "point_p95_px",
        "estimand_id": "point_disagreement",
        "statistic_id": "p95",
        "comparator": AcceptanceComparator.LESS_THAN_OR_EQUAL,
        "threshold": 3.0,
        "unit": AcceptanceUnit.PIXEL,
        "pilot_basis_id": "pilot_basis_v1",
        "threshold_derivation_id": "pilot_p95_plus_margin_v1",
    }
    values[field] = value
    with pytest.raises(AcceptanceCriteriaValidationError, match=match):
        AcceptanceCriterion(**values)


def test_artifact_rejects_chronology_estimand_and_pilot_ambiguity() -> None:
    valid = _artifact()
    with pytest.raises(AcceptanceCriteriaValidationError, match="before criteria creation"):
        AcceptanceCriteriaArtifact(
            criteria_set_id=valid.criteria_set_id,
            created_at_utc=CREATED,
            locked_at_utc=LOCKED,
            pilot_basis=PilotEvidenceBasis(
                basis_id="pilot_basis_v1",
                pilot_trial_ids=("E1_1",),
                pilot_evidence_sha256="1" * 64,
                pilot_summary_sha256="2" * 64,
                derivation_protocol_id="pilot_threshold_derivation_v1",
                completed_at_utc=CREATED - timedelta(seconds=1),
            ),
            bindings=valid.bindings,
            expected_estimand_ids=valid.expected_estimand_ids,
            criteria=valid.criteria,
        )
    with pytest.raises(AcceptanceCriteriaValidationError, match="strictly after pilot"):
        AcceptanceCriteriaArtifact(
            criteria_set_id=valid.criteria_set_id,
            created_at_utc=CREATED,
            locked_at_utc=PILOT_COMPLETED,
            pilot_basis=valid.pilot_basis,
            bindings=valid.bindings,
            expected_estimand_ids=valid.expected_estimand_ids,
            criteria=valid.criteria,
        )
    with pytest.raises(AcceptanceCriteriaValidationError, match="cover exactly"):
        AcceptanceCriteriaArtifact(
            criteria_set_id=valid.criteria_set_id,
            created_at_utc=CREATED,
            locked_at_utc=LOCKED,
            pilot_basis=valid.pilot_basis,
            bindings=valid.bindings,
            expected_estimand_ids=("point_disagreement",),
            criteria=valid.criteria,
        )
    alien = _criterion("alien", estimand_id="point_disagreement")
    alien = AcceptanceCriterion(
        **{
            **alien.canonical_payload(),
            "pilot_basis_id": "another_pilot_basis",
        }
    )
    with pytest.raises(AcceptanceCriteriaValidationError, match="pilot evidence basis"):
        _artifact(criteria=(alien,))


def test_validator_rejects_unknown_prose_and_post_lock_substitution() -> None:
    artifact = _artifact()
    payload = artifact.to_dict()
    with_unknown = copy.deepcopy(payload)
    with_unknown["notes"] = "accept when it looks plausible"
    with pytest.raises(AcceptanceCriteriaValidationError, match="unknown=.*notes"):
        validate_acceptance_criteria_artifact(with_unknown)

    tampered = copy.deepcopy(payload)
    tampered["criteria"][1]["threshold"] = 30.0
    with pytest.raises(AcceptanceCriteriaValidationError, match="hash does not bind"):
        validate_acceptance_criteria_artifact(tampered)

    changed = _artifact(
        criteria=(
            _criterion(threshold=30.0),
            _criterion(
                "measured_coverage_min",
                estimand_id="measured_coverage",
                statistic_id="fraction",
                comparator=AcceptanceComparator.GREATER_THAN_OR_EQUAL,
                threshold=0.8,
                unit=AcceptanceUnit.FRACTION,
            ),
        )
    )
    with pytest.raises(AcceptanceCriteriaValidationError, match="prelocked semantic digest"):
        validate_acceptance_criteria_artifact(
            changed.to_dict(),
            expected_artifact_sha256=artifact.artifact_sha256,
        )

    with pytest.raises(AcceptanceCriteriaValidationError, match="locked before evaluation"):
        validate_acceptance_criteria_artifact(
            payload,
            evaluation_started_at_utc=LOCKED,
        )


def test_validator_rejects_binding_drift_and_noncanonical_order() -> None:
    artifact = _artifact()
    payload = artifact.to_dict()
    with pytest.raises(AcceptanceCriteriaValidationError, match="another protocol"):
        validate_acceptance_criteria_artifact(
            payload,
            expected_protocol_binding_sha256="8" * 64,
        )
    with pytest.raises(AcceptanceCriteriaValidationError, match="complete expected configuration"):
        validate_acceptance_criteria_artifact(
            payload,
            expected_configuration_sha256=("5" * 64,),
        )

    reordered = copy.deepcopy(payload)
    reordered["criteria"].reverse()
    with pytest.raises(AcceptanceCriteriaValidationError, match="not in canonical form"):
        validate_acceptance_criteria_artifact(reordered)
