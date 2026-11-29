"""Typed Methods evidence snapshots; inspection is not numerical acceptance.

This adapter consumes the calibration review registry and raw-source inspection,
not current UI controls. It does not call calibration, axis estimation or a runner.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from cervical_imu_lab.estimation.comparison_specs import (
    AxisTrialEvidence,
    EvidenceDigest,
    EvidenceSnapshot,
    FunctionalAxisSource,
    FunctionalAxisSpec,
    StaticCalibrationSource,
    StaticCalibrationSpec,
    canonical_sha256,
)
from cervical_imu_lab.estimation.corpus_comparison import (
    ComparisonEvidenceResolver,
    ReviewedStaticInterval,
    SharedFunctionalAxes,
)

from .calibration_review import (
    CalibrationReview,
    CalibrationReviewStore,
    CalibrationScope,
    acceptance_matches_result,
    native_window,
)

CALIBRATION_SCHEMA = "cervical_imu_lab.methods_session_calibration.v1"
AXIS_SELECTION_SCHEMA = "cervical_imu_lab.methods_axis_selection.v1"
CALIBRATION_SNAPSHOT_NAME = "methods:session_calibration"
AXIS_SELECTION_NAME = "methods:axis_selection"
REVIEW_ELIGIBILITY = "reviewed_request_with_per_attempt_numerical_checks_v1"


def _json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _bounds(value: Sequence[float], label: str) -> tuple[float, float]:
    if len(value) != 2:
        raise ValueError(f"{label}: exactly two bounds are required")
    start, stop = float(value[0]), float(value[1])
    if not all(math.isfinite(item) for item in (start, stop)) or stop <= start:
        raise ValueError(f"{label}: finite increasing bounds are required")
    return start, stop


@dataclass(frozen=True, slots=True)
class MethodsCalibrationReceipt:
    review: CalibrationReview
    native_bounds_s: tuple[float, float]
    native_window_s: tuple[float, float]
    sensor_ids: tuple[str, ...]
    source_path: str
    acceptance_reference_status: str = "not_present"

    def __post_init__(self) -> None:
        review = self.review
        if review.request != "reviewed_window" or review.config_sha256 is None:
            raise ValueError(
                f"{review.scope.trial_id}: an exact configured reviewed-window request is required"
            )
        bounds = _bounds(self.native_bounds_s, "synchronized native bounds")
        window = _bounds(self.native_window_s, "reviewed native window")
        if native_window(review, native_bounds_s=bounds) != window:
            raise ValueError(f"{review.scope.trial_id}: native window differs from the reviewed request")
        sensors = tuple(self.sensor_ids)
        if not sensors or any(not isinstance(item, str) or not item.strip() for item in sensors):
            raise ValueError("reviewed calibration requires explicit raw sensor identities")
        if len(sensors) != len(set(sensors)):
            raise ValueError("reviewed calibration sensor identities are ambiguous")
        expected_status = "verified_reference" if review.acceptance is not None else "not_present"
        if self.acceptance_reference_status != expected_status:
            raise ValueError("review and matching core-acceptance provenance must remain distinct")
        object.__setattr__(self, "native_bounds_s", bounds)
        object.__setattr__(self, "native_window_s", window)
        object.__setattr__(self, "sensor_ids", sensors)

    @property
    def trial_id(self) -> str:
        return self.review.scope.trial_id

    @property
    def receipt_sha256(self) -> str:
        return canonical_sha256(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {
            "review": self.review.to_dict(),
            "review_request_sha256": self.review.request_sha256(),
            "native_bounds_s": list(self.native_bounds_s),
            "native_window_s": list(self.native_window_s),
            "native_time_origin_s": self.native_bounds_s[0],
            "sensor_ids": list(self.sensor_ids),
            "source_path": self.source_path,
            "acceptance_reference_status": self.acceptance_reference_status,
            "methods_calibration_acceptance": "pending_per_attempt_numerical_checks",
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> MethodsCalibrationReceipt:
        receipt = cls(
            review=CalibrationReview.from_dict(value["review"]),
            native_bounds_s=tuple(value["native_bounds_s"]),
            native_window_s=tuple(value["native_window_s"]),
            sensor_ids=tuple(value["sensor_ids"]),
            source_path=str(value["source_path"]),
            acceptance_reference_status=value["acceptance_reference_status"],
        )
        if receipt.to_dict() != dict(value):
            raise ValueError("Methods calibration receipt fields or identities differ")
        return receipt


@dataclass(frozen=True, slots=True)
class MethodsCalibrationSnapshot:
    session_id: str
    receipts: tuple[MethodsCalibrationReceipt, ...]

    def __post_init__(self) -> None:
        receipts = tuple(sorted(self.receipts, key=lambda item: item.trial_id))
        if not self.session_id or not receipts:
            raise ValueError("Methods calibration snapshot requires a session and nonempty trial coverage")
        if len({item.trial_id for item in receipts}) != len(receipts):
            raise ValueError("Methods calibration snapshot repeats a selected trial")
        if any(item.review.scope.session_id != self.session_id for item in receipts):
            raise ValueError("Methods calibration snapshot contains another session's review")
        if len({item.review.config_sha256 for item in receipts}) != 1:
            raise ValueError("Methods calibration reviews have inconsistent current configuration identities")
        object.__setattr__(self, "receipts", receipts)

    @property
    def trial_ids(self) -> tuple[str, ...]:
        return tuple(item.trial_id for item in self.receipts)

    def _payload(self) -> dict[str, Any]:
        return {
            "schema": CALIBRATION_SCHEMA,
            "eligibility_policy": REVIEW_ELIGIBILITY,
            "session_id": self.session_id,
            "receipts": [item.to_dict() for item in self.receipts],
        }

    @property
    def snapshot_sha256(self) -> str:
        return canonical_sha256(self._payload())

    @property
    def manifest_snapshot(self) -> EvidenceSnapshot:
        return EvidenceSnapshot(CALIBRATION_SNAPSHOT_NAME, _json(self._payload()))

    @property
    def static_spec(self) -> StaticCalibrationSpec:
        return StaticCalibrationSpec(StaticCalibrationSource.INVESTIGATOR_REVIEWED, self.snapshot_sha256)

    @property
    def status_summary(self) -> str:
        referenced = sum(item.review.acceptance is not None for item in self.receipts)
        return (
            f"{len(self.receipts)} reviewed requests; "
            f"{referenced} matching prior core-acceptance references. "
            "Methods numerical acceptance pending for every attempt."
        )

    def source_digests(self) -> tuple[EvidenceDigest, ...]:
        return (
            EvidenceDigest(CALIBRATION_SNAPSHOT_NAME, self.snapshot_sha256),
            *(
                EvidenceDigest(f"methods:calibration_receipt:{item.trial_id}", item.receipt_sha256)
                for item in self.receipts
            ),
        )

    def to_resolver(self, base: ComparisonEvidenceResolver | None = None) -> ComparisonEvidenceResolver:
        base = base or ComparisonEvidenceResolver()
        snapshots = {item.name: item for item in base.evidence_snapshots}
        snapshots[CALIBRATION_SNAPSHOT_NAME] = self.manifest_snapshot
        return ComparisonEvidenceResolver(
            reviewed_static={
                item.trial_id: ReviewedStaticInterval(
                    item.trial_id, *item.native_window_s, self.snapshot_sha256
                )
                for item in self.receipts
            },
            shared_axes=base.shared_axes,
            evidence_snapshots=tuple(snapshots.values()),
        )

    def to_dict(self) -> dict[str, Any]:
        return {**self._payload(), "snapshot_sha256": self.snapshot_sha256}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> MethodsCalibrationSnapshot:
        if value.get("schema") != CALIBRATION_SCHEMA or value.get("eligibility_policy") != REVIEW_ELIGIBILITY:
            raise ValueError("Unsupported Methods calibration evidence schema or eligibility policy")
        snapshot = cls(
            session_id=value["session_id"],
            receipts=tuple(MethodsCalibrationReceipt.from_dict(item) for item in value["receipts"]),
        )
        if snapshot.to_dict() != dict(value):
            raise ValueError("Methods calibration snapshot SHA-256 or fields differ")
        return snapshot

    @classmethod
    def from_manifest_snapshot(cls, snapshot: EvidenceSnapshot) -> MethodsCalibrationSnapshot:
        if snapshot.name != CALIBRATION_SNAPSHOT_NAME:
            raise ValueError("Not a Methods session calibration evidence snapshot")
        return cls.from_dict({**json.loads(snapshot.canonical_json), "snapshot_sha256": snapshot.sha256})


def build_session_calibration_snapshot(
    *,
    session_id: str,
    trial_ids: Sequence[str],
    source_hashes: Mapping[str, str],
    review_store: CalibrationReviewStore,
    input_provider: Callable[[str], Mapping[str, Any]],
    configuration_sha256: str,
    accepted_results: Mapping[str, Any] | None = None,
) -> MethodsCalibrationSnapshot:
    """Resolve every selected request and raw time origin, without any estimator.

    An accepted result is optional. If a review claims one, its immutable reference
    must match; that historic acceptance is never applied to Methods outputs.
    """
    selected = tuple(sorted(trial_ids))
    if not selected or len(selected) != len(set(selected)):
        raise ValueError("Methods calibration requires nonempty, unique trial selection")
    receipts = []
    errors = []
    for trial_id in selected:
        try:
            expected = source_hashes.get(trial_id)
            if expected is None:
                raise ValueError("exact selected raw-source identity is unavailable")
            scope = CalibrationScope(session_id, trial_id, expected)
            review = review_store.get(scope)
            if review is None:
                raise ValueError("matching session/trial/source review is missing or stale")
            if review.request != "reviewed_window":
                raise ValueError(
                    f"review request is {review.request}; explicitly review a valid window in Data QC"
                )
            if review.config_sha256 != configuration_sha256:
                raise ValueError("review configuration differs from the current Data QC configuration")
            raw = input_provider(trial_id)
            if raw.get("trial_id") != trial_id or raw.get("source_sha256") != expected:
                raise ValueError("inspected raw trial/source identity differs from the selected review")
            times = np.asarray(raw["native_time_s"], dtype=float)
            if times.ndim != 1 or len(times) < 2 or not np.all(np.isfinite(times)):
                raise ValueError("synchronized native time is unavailable or nonfinite")
            if not np.all(np.diff(times) > 0):
                raise ValueError("synchronized native time is not strictly increasing")
            bounds = (float(times[0]), float(times[-1]))
            window = native_window(review, native_bounds_s=bounds)
            if review.acceptance is not None:
                result = (accepted_results or {}).get(review.acceptance.result_id)
                if result is None or not acceptance_matches_result(review, result):
                    raise ValueError("claimed prior core acceptance is missing or does not match the review")
            receipts.append(
                MethodsCalibrationReceipt(
                    review=review,
                    native_bounds_s=bounds,
                    native_window_s=window,
                    sensor_ids=tuple(raw["sensor_ids"]),
                    source_path=str(raw.get("source_path", "")),
                    acceptance_reference_status="verified_reference"
                    if review.acceptance is not None
                    else "not_present",
                )
            )
        except (ValueError, TypeError, KeyError, OSError) as exc:
            errors.append(f"{trial_id}: {exc}")
    if errors:
        raise ValueError("Session calibration coverage is unavailable: " + "; ".join(errors))
    return MethodsCalibrationSnapshot(session_id, tuple(receipts))


def build_axis_selection(
    mapping: Mapping[str, str],
    artifacts: Mapping[str, SharedFunctionalAxes],
) -> tuple[FunctionalAxisSpec, tuple[EvidenceDigest, ...], EvidenceSnapshot]:
    """Freeze an explicit artifact for EACH evaluated trial, including original bytes."""
    if not mapping:
        raise ValueError("Select a saved protected-axis artifact for every evaluated trial")
    assignments = []
    selected_artifacts = {}
    for trial_id, digest in sorted(mapping.items()):
        artifact = artifacts.get(digest)
        if artifact is None or artifact.evidence_sha256 != digest:
            raise ValueError(f"{trial_id}: selected protected-axis artifact is unavailable or changed")
        assignment = AxisTrialEvidence(trial_id, digest, artifact.contributing_trial_ids)
        assignments.append(assignment)
        selected_artifacts[digest] = {
            "sensor_ids": list(artifact.sensor_ids),
            "axes_sensor_frame": artifact.axes_sensor_frame.tolist(),
            "contributing_trial_ids": list(artifact.contributing_trial_ids),
            "evidence_sha256": digest,
            "coordinate_frame": "sensor_local_xyz",
            "original_bytes_hex": artifact.source_bytes.hex() if artifact.source_bytes is not None else None,
            "provenance": artifact.provenance,
        }
    snapshot = EvidenceSnapshot(
        AXIS_SELECTION_NAME,
        _json(
            {
                "schema": AXIS_SELECTION_SCHEMA,
                "assignments": [item.to_dict() for item in assignments],
                "artifacts": selected_artifacts,
                "new_axis_estimation": False,
            }
        ),
    )
    specification = FunctionalAxisSpec(
        FunctionalAxisSource.HELD_OUT_SESSION_SHARED,
        evidence_sha256=snapshot.sha256,
        contributing_trial_ids=tuple(
            sorted({item for assignment in assignments for item in assignment.contributing_trial_ids})
        ),
        trial_evidence=tuple(assignments),
    )
    sources = (
        EvidenceDigest(AXIS_SELECTION_NAME, snapshot.sha256),
        *(EvidenceDigest(f"shared_axes:{digest}", digest) for digest in sorted(selected_artifacts)),
    )
    return specification, sources, snapshot


def axes_from_snapshot(snapshot: EvidenceSnapshot) -> dict[str, SharedFunctionalAxes]:
    """Restore retained saved evidence without creating or selecting a new axis."""
    payload = json.loads(snapshot.canonical_json)
    if snapshot.name != AXIS_SELECTION_NAME or payload.get("schema") != AXIS_SELECTION_SCHEMA:
        raise ValueError("Unsupported protected-axis selection snapshot")
    artifacts = {}
    for digest, item in payload["artifacts"].items():
        if item.get("coordinate_frame") != "sensor_local_xyz" or item.get("evidence_sha256") != digest:
            raise ValueError("Protected-axis artifact frame/identity differs")
        artifacts[digest] = SharedFunctionalAxes(
            tuple(item["sensor_ids"]),
            np.asarray(item["axes_sensor_frame"], dtype=float),
            tuple(item["contributing_trial_ids"]),
            digest,
            source_bytes=(
                bytes.fromhex(item["original_bytes_hex"])
                if item.get("original_bytes_hex") is not None
                else None
            ),
            provenance_json=_json(item.get("provenance", {})),
        )
    rows = payload["assignments"]
    if len({item["trial_id"] for item in rows}) != len(rows):
        raise ValueError("Protected-axis snapshot repeats trial mapping")
    _, _, rebuilt = build_axis_selection(
        {item["trial_id"]: item["evidence_sha256"] for item in rows}, artifacts
    )
    if rebuilt.sha256 != snapshot.sha256:
        raise ValueError("Protected-axis snapshot fields differ from immutable artifacts/mapping")
    return artifacts
