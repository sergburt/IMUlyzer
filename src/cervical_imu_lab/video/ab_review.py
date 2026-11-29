"""Matched, video-only A/B review of two holder-tracking results.

This module compares algorithm/configuration *disagreement*.  It has no IMU,
manual-label, accuracy, or ground-truth input.  A pair is accepted only when the
immutable source digest, source frames, actual presentation timestamps, and
ordered holder identities are exactly the same.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from .comparison import chain_tangent_angles_deg, wrap_angle_difference_deg
from .models import TrackingResult
from .neutral_cycles import (
    NeutralEstimate,
    estimate_neutral_reference,
    neutral_reference_outputs,
)
from .rigid_holder import tracking_holder_orientations_rad, tracking_sensor_positions_mm
from .selection import TemporalSelection

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]
_SHA256 = re.compile(r"^[0-9a-fA-F]{64}$")


def _readonly(value: object, *, dtype: Any, ndim: int, label: str) -> NDArray[Any]:
    array = np.asarray(value, dtype=dtype).copy()
    if array.ndim != ndim:
        raise ValueError(f"{label} must have {ndim} dimensions")
    array.setflags(write=False)
    return array


def _broadcast_valid(valid: BoolArray, shape: tuple[int, ...]) -> BoolArray:
    if shape[: valid.ndim] != valid.shape:
        raise ValueError("series validity shape must be a leading prefix of its values")
    expanded = valid.reshape((*valid.shape, *((1,) * (len(shape) - valid.ndim))))
    return np.broadcast_to(expanded, shape)


@dataclass(frozen=True, slots=True, eq=False)
class PairedSeries:
    """One synchronized A/B series with B-minus-A disagreement."""

    name: str
    units: str
    values_a: FloatArray
    values_b: FloatArray
    delta_b_minus_a: FloatArray
    pair_valid: BoolArray
    circular: bool = False
    interpretation: str = "algorithm_or_configuration_disagreement_not_accuracy"

    def __post_init__(self) -> None:
        if not self.name or not self.units:
            raise ValueError("paired series requires a name and units")
        values_a = np.asarray(self.values_a, dtype=np.float64).copy()
        values_b = np.asarray(self.values_b, dtype=np.float64).copy()
        delta = np.asarray(self.delta_b_minus_a, dtype=np.float64).copy()
        valid = np.asarray(self.pair_valid, dtype=np.bool_).copy()
        if values_a.shape != values_b.shape or values_a.shape != delta.shape:
            raise ValueError("paired A, B, and disagreement arrays must have identical shapes")
        broadcast = _broadcast_valid(valid, values_a.shape)
        if np.isfinite(delta[~broadcast]).any():
            raise ValueError("A/B disagreement must remain NaN outside matched valid observations")
        for array in (values_a, values_b, delta, valid):
            array.setflags(write=False)
        object.__setattr__(self, "values_a", values_a)
        object.__setattr__(self, "values_b", values_b)
        object.__setattr__(self, "delta_b_minus_a", delta)
        object.__setattr__(self, "pair_valid", valid)

    def descriptor(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "units": self.units,
            "value_shape": list(self.values_a.shape),
            "validity_shape": list(self.pair_valid.shape),
            "delta_definition": "B_minus_A",
            "circular_difference": self.circular,
            "matched_valid_count": int(np.count_nonzero(self.pair_valid)),
            "interpretation": self.interpretation,
        }


@dataclass(frozen=True, slots=True, eq=False)
class PairedABReview:
    """Strictly matched A/B evidence and derived video-only disagreement."""

    source_sha256: str
    label_a: str
    label_b: str
    backend_id_a: str
    backend_id_b: str
    sensor_ids: tuple[str, ...]
    frame_indices: NDArray[np.int64]
    timestamps_s: FloatArray
    valid_a: BoolArray
    valid_b: BoolArray
    pair_valid: BoolArray
    missingness_code: NDArray[np.uint8]
    series: Mapping[str, PairedSeries]
    neutral_estimate_a: NeutralEstimate | None = None
    neutral_estimate_b: NeutralEstimate | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not _SHA256.fullmatch(self.source_sha256):
            raise ValueError("A/B source SHA-256 must contain exactly 64 hexadecimal characters")
        if not self.label_a or not self.label_b:
            raise ValueError("A/B labels cannot be empty")
        sensor_ids = tuple(str(sensor_id) for sensor_id in self.sensor_ids)
        if not sensor_ids or len(sensor_ids) != len(set(sensor_ids)):
            raise ValueError("A/B holder identities must be non-empty and unique")
        frames = _readonly(self.frame_indices, dtype=np.int64, ndim=1, label="A/B frame indices")
        timestamps = _readonly(self.timestamps_s, dtype=np.float64, ndim=1, label="A/B timestamps")
        valid_a = _readonly(self.valid_a, dtype=np.bool_, ndim=2, label="A validity")
        valid_b = _readonly(self.valid_b, dtype=np.bool_, ndim=2, label="B validity")
        pair_valid = _readonly(self.pair_valid, dtype=np.bool_, ndim=2, label="pair validity")
        missingness = _readonly(
            self.missingness_code,
            dtype=np.uint8,
            ndim=2,
            label="A/B missingness code",
        )
        expected = (frames.size, len(sensor_ids))
        if timestamps.shape != frames.shape:
            raise ValueError("A/B frame and presentation-time vectors must match")
        if valid_a.shape != expected or valid_b.shape != expected:
            raise ValueError("A/B validity must have shape (frame, holder)")
        if pair_valid.shape != expected or missingness.shape != expected:
            raise ValueError("A/B pair validity and missingness must have shape (frame, holder)")
        if not np.array_equal(pair_valid, valid_a & valid_b):
            raise ValueError("pair validity must equal the intersection of A and B validity")
        expected_missingness = _missingness_code(valid_a, valid_b)
        if not np.array_equal(missingness, expected_missingness):
            raise ValueError("A/B missingness codes do not match the supplied validity masks")
        frozen_series = MappingProxyType(dict(self.series))
        if not frozen_series:
            raise ValueError("A/B review requires at least one synchronized series")
        if any(key != item.name for key, item in frozen_series.items()):
            raise ValueError("A/B series mapping keys must equal their declared names")
        if (self.neutral_estimate_a is None) != (self.neutral_estimate_b is None):
            raise ValueError("paired A/B neutral references must be present for both sides or neither")
        if self.neutral_estimate_a is not None and self.neutral_estimate_b is not None:
            for label, neutral in (
                ("A", self.neutral_estimate_a),
                ("B", self.neutral_estimate_b),
            ):
                if neutral.sensor_ids != sensor_ids:
                    raise ValueError(f"neutral reference {label} holder identities differ from A/B")
                timeline = {int(frame): float(timestamps[index]) for index, frame in enumerate(frames)}
                for frame, pts in zip(
                    neutral.sample_frame_indices,
                    neutral.sample_pts_s,
                    strict=True,
                ):
                    if int(frame) not in timeline or timeline[int(frame)] != float(pts):
                        raise ValueError(
                            f"neutral reference {label} does not match the paired source timeline"
                        )
            if not np.array_equal(
                self.neutral_estimate_a.sample_frame_indices,
                self.neutral_estimate_b.sample_frame_indices,
            ) or not np.array_equal(
                self.neutral_estimate_a.sample_pts_s,
                self.neutral_estimate_b.sample_pts_s,
            ):
                raise ValueError("paired A/B neutral references must use the same reviewed interval")
        object.__setattr__(self, "source_sha256", self.source_sha256.lower())
        object.__setattr__(self, "sensor_ids", sensor_ids)
        object.__setattr__(self, "frame_indices", frames)
        object.__setattr__(self, "timestamps_s", timestamps)
        object.__setattr__(self, "valid_a", valid_a)
        object.__setattr__(self, "valid_b", valid_b)
        object.__setattr__(self, "pair_valid", pair_valid)
        object.__setattr__(self, "missingness_code", missingness)
        object.__setattr__(self, "series", frozen_series)
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))

    def json_payload(self) -> dict[str, Any]:
        """Return strict-JSON metadata; non-finite reference values become null."""

        payload = {
            "schema": "cervical_imu_lab.paired_ab_review.v1",
            "source_sha256": self.source_sha256,
            "label_a": self.label_a,
            "label_b": self.label_b,
            "backend_id_a": self.backend_id_a,
            "backend_id_b": self.backend_id_b,
            "sensor_ids": list(self.sensor_ids),
            "frame_count": int(self.frame_indices.size),
            "delta_definition": "B_minus_A",
            "missingness_code_meanings": {
                "0": "both_valid",
                "1": "A_only_valid",
                "2": "B_only_valid",
                "3": "neither_valid",
            },
            "series": {name: item.descriptor() for name, item in self.series.items()},
            "neutral_estimate_a": (
                None if self.neutral_estimate_a is None else self.neutral_estimate_a.to_dict()
            ),
            "neutral_estimate_b": (
                None if self.neutral_estimate_b is None else self.neutral_estimate_b.to_dict()
            ),
            "metadata": dict(self.metadata),
            "independent_accuracy": False,
            "scientific_interpretation": (
                "paired video-algorithm/configuration disagreement; neither side is ground truth"
            ),
            "imu_used_for_selection_or_scoring": False,
            "manual_label_disagreement_called_accuracy": False,
            "arrays_file_format": "NPZ_numeric_and_unicode_arrays_allow_pickle_false",
        }
        return _json_safe(payload)

    def npz_payload(self) -> dict[str, NDArray[Any]]:
        """Return only non-object arrays that load safely with allow_pickle=False."""

        payload: dict[str, NDArray[Any]] = {
            "frame_indices": np.asarray(self.frame_indices, dtype=np.int64),
            "timestamps_s": np.asarray(self.timestamps_s, dtype=np.float64),
            "sensor_ids": np.asarray(self.sensor_ids, dtype=np.str_),
            "valid_a": np.asarray(self.valid_a, dtype=np.bool_),
            "valid_b": np.asarray(self.valid_b, dtype=np.bool_),
            "pair_valid": np.asarray(self.pair_valid, dtype=np.bool_),
            "missingness_code": np.asarray(self.missingness_code, dtype=np.uint8),
        }
        for name, item in self.series.items():
            payload[f"{name}__a"] = np.asarray(item.values_a, dtype=np.float64)
            payload[f"{name}__b"] = np.asarray(item.values_b, dtype=np.float64)
            payload[f"{name}__delta_b_minus_a"] = np.asarray(
                item.delta_b_minus_a, dtype=np.float64
            )
            payload[f"{name}__pair_valid"] = np.asarray(item.pair_valid, dtype=np.bool_)
        if any(array.dtype.hasobject for array in payload.values()):
            raise TypeError("A/B NPZ payload cannot contain object arrays")
        return payload


def build_paired_ab_review(
    result_a: TrackingResult,
    result_b: TrackingResult,
    *,
    source_sha256_a: str | None = None,
    source_sha256_b: str | None = None,
    label_a: str = "A",
    label_b: str = "B",
    temporal_selection: TemporalSelection | None = None,
    base_sensor_id: str = "S8",
    x_anterior_sign: int = 1,
    neutral_min_valid_samples: int = 3,
) -> PairedABReview:
    """Construct a strict, synchronized A/B review without interpolation.

    Source digests may be supplied explicitly or read from recognized tracking
    metadata.  An explicit digest cannot override contradictory embedded
    provenance.  Physical millimetre outputs are included only when each side's
    documented holder geometry and visible base make them calculable.
    """

    source_a = _resolve_source_sha256(result_a, source_sha256_a, label="A")
    source_b = _resolve_source_sha256(result_b, source_sha256_b, label="B")
    if source_a != source_b:
        raise ValueError("A/B results refer to different immutable source SHA-256 digests")
    _validate_matching_evidence(result_a, result_b)
    if temporal_selection is not None:
        temporal_selection.validate_against_timeline(
            result_a.frame_indices, result_a.timestamps_s
        )
        temporal_hash = temporal_selection.source_video_sha256.lower()
        if temporal_hash and temporal_hash != source_a:
            raise ValueError("temporal selection refers to a different source video")
    if x_anterior_sign not in {-1, 1}:
        raise ValueError("declared anterior direction must be -1 or +1")

    valid_a = np.asarray(result_a.valid, dtype=np.bool_)
    valid_b = np.asarray(result_b.valid, dtype=np.bool_)
    series: dict[str, PairedSeries] = {}

    centers_a = _masked(result_a.centers_xy, valid_a)
    centers_b = _masked(result_b.centers_xy, valid_b)
    series["centers_px"] = _paired_series(
        "centers_px", "upright_source_px", centers_a, centers_b, valid_a, valid_b
    )
    endpoints_a = _masked(result_a.endpoints_xy, valid_a)
    endpoints_b = _masked(result_b.endpoints_xy, valid_b)
    series["endpoints_px"] = _paired_series(
        "endpoints_px", "upright_source_px", endpoints_a, endpoints_b, valid_a, valid_b
    )
    orientation_a = _masked(result_a.orientation_rad, valid_a)
    orientation_b = _masked(result_b.orientation_rad, valid_b)
    series["image_holder_orientation_rad"] = _paired_series(
        "image_holder_orientation_rad",
        "rad",
        orientation_a,
        orientation_b,
        valid_a,
        valid_b,
        circular="rad",
    )
    series["confidence"] = _paired_series(
        "confidence",
        "backend_reported_unit_interval",
        np.asarray(result_a.confidence, dtype=np.float64),
        np.asarray(result_b.confidence, dtype=np.float64),
        valid_a,
        valid_b,
    )

    external_a = _geometric_external_angle_deg(centers_a, result_a.sensor_ids, base_sensor_id)
    external_b = _geometric_external_angle_deg(centers_b, result_b.sensor_ids, base_sensor_id)
    external_valid_a = np.isfinite(external_a)
    external_valid_b = np.isfinite(external_b)
    series["external_angle_deg"] = _paired_series(
        "external_angle_deg",
        "deg",
        external_a,
        external_b,
        external_valid_a,
        external_valid_b,
        circular="deg",
    )

    body_positions_a, position_reason_a = _physical_positions(
        result_a, base_sensor_id=base_sensor_id, x_anterior_sign=x_anterior_sign
    )
    body_positions_b, position_reason_b = _physical_positions(
        result_b, base_sensor_id=base_sensor_id, x_anterior_sign=x_anterior_sign
    )
    body_valid_a = np.isfinite(body_positions_a).all(axis=2)
    body_valid_b = np.isfinite(body_positions_b).all(axis=2)
    series["body_relative_position_mm"] = _paired_series(
        "body_relative_position_mm",
        "mm",
        body_positions_a,
        body_positions_b,
        body_valid_a,
        body_valid_b,
    )
    body_orientation_a, orientation_reason_a = _physical_orientations(
        result_a, base_sensor_id=base_sensor_id, x_anterior_sign=x_anterior_sign
    )
    body_orientation_b, orientation_reason_b = _physical_orientations(
        result_b, base_sensor_id=base_sensor_id, x_anterior_sign=x_anterior_sign
    )
    body_orientation_valid_a = np.isfinite(body_orientation_a)
    body_orientation_valid_b = np.isfinite(body_orientation_b)
    series["body_relative_holder_orientation_rad"] = _paired_series(
        "body_relative_holder_orientation_rad",
        "rad",
        body_orientation_a,
        body_orientation_b,
        body_orientation_valid_a,
        body_orientation_valid_b,
        circular="rad",
    )

    neutral_a = neutral_b = None
    if temporal_selection is not None:
        neutral_a = estimate_neutral_reference(
            result_a.frame_indices,
            result_a.timestamps_s,
            body_positions_a,
            body_orientation_a,
            external_a,
            temporal_selection,
            sensor_ids=result_a.sensor_ids,
            holder_valid=result_a.valid,
            external_valid=external_valid_a,
            min_valid_samples=neutral_min_valid_samples,
        )
        neutral_b = estimate_neutral_reference(
            result_b.frame_indices,
            result_b.timestamps_s,
            body_positions_b,
            body_orientation_b,
            external_b,
            temporal_selection,
            sensor_ids=result_b.sensor_ids,
            holder_valid=result_b.valid,
            external_valid=external_valid_b,
            min_valid_samples=neutral_min_valid_samples,
        )
        referenced_a = neutral_reference_outputs(
            result_a.frame_indices,
            result_a.timestamps_s,
            body_positions_a,
            body_orientation_a,
            external_a,
            neutral_a,
            holder_valid=result_a.valid,
            external_valid=external_valid_a,
        )
        referenced_b = neutral_reference_outputs(
            result_b.frame_indices,
            result_b.timestamps_s,
            body_positions_b,
            body_orientation_b,
            external_b,
            neutral_b,
            holder_valid=result_b.valid,
            external_valid=external_valid_b,
        )
        neutral_position_valid_a = np.isfinite(referenced_a.position_delta_xy).all(axis=2)
        neutral_position_valid_b = np.isfinite(referenced_b.position_delta_xy).all(axis=2)
        series["neutral_displacement_xy_mm"] = _paired_series(
            "neutral_displacement_xy_mm",
            "mm",
            referenced_a.position_delta_xy,
            referenced_b.position_delta_xy,
            neutral_position_valid_a,
            neutral_position_valid_b,
        )
        magnitude_a = np.linalg.norm(referenced_a.position_delta_xy, axis=2)
        magnitude_b = np.linalg.norm(referenced_b.position_delta_xy, axis=2)
        series["neutral_displacement_magnitude_mm"] = _paired_series(
            "neutral_displacement_magnitude_mm",
            "mm",
            magnitude_a,
            magnitude_b,
            np.isfinite(magnitude_a),
            np.isfinite(magnitude_b),
        )
        series["neutral_holder_orientation_delta_rad"] = _paired_series(
            "neutral_holder_orientation_delta_rad",
            "rad",
            referenced_a.holder_orientation_delta_rad,
            referenced_b.holder_orientation_delta_rad,
            np.isfinite(referenced_a.holder_orientation_delta_rad),
            np.isfinite(referenced_b.holder_orientation_delta_rad),
            circular="rad",
        )
        series["neutral_external_angle_delta_deg"] = _paired_series(
            "neutral_external_angle_delta_deg",
            "deg",
            referenced_a.external_angle_delta_deg,
            referenced_b.external_angle_delta_deg,
            np.isfinite(referenced_a.external_angle_delta_deg),
            np.isfinite(referenced_b.external_angle_delta_deg),
            circular="deg",
        )

    metadata = {
        "offline_primary": True,
        "timeline_alignment": "exact_source_frame_and_actual_pts_no_interpolation",
        "sensor_alignment": "exact_ordered_identity_match",
        "delta_definition": "B_minus_A",
        "raw_missingness_preserved": True,
        "physical_availability": {
            "body_position_a": position_reason_a,
            "body_position_b": position_reason_b,
            "body_orientation_a": orientation_reason_a,
            "body_orientation_b": orientation_reason_b,
        },
        "neutral_reference": (
            "not_requested"
            if temporal_selection is None
            else "separate_robust_interval_estimate_per_A_and_B_same_reviewed_interval"
        ),
        "selection_rule": "video_evidence_only; no IMU or label score",
        "independent_accuracy": False,
    }
    return PairedABReview(
        source_sha256=source_a,
        label_a=label_a,
        label_b=label_b,
        backend_id_a=result_a.backend_id,
        backend_id_b=result_b.backend_id,
        sensor_ids=result_a.sensor_ids,
        frame_indices=result_a.frame_indices,
        timestamps_s=result_a.timestamps_s,
        valid_a=valid_a,
        valid_b=valid_b,
        pair_valid=valid_a & valid_b,
        missingness_code=_missingness_code(valid_a, valid_b),
        series=series,
        neutral_estimate_a=neutral_a,
        neutral_estimate_b=neutral_b,
        metadata=metadata,
    )


def save_paired_ab_review(
    review: PairedABReview,
    destination: str | Path,
    *,
    stem: str = "paired_ab_review",
) -> dict[str, Path]:
    """Persist strict JSON plus non-pickled NPZ arrays."""

    directory = Path(destination)
    directory.mkdir(parents=True, exist_ok=True)
    json_path = directory / f"{stem}.json"
    arrays_path = directory / f"{stem}.npz"
    np.savez_compressed(arrays_path, **review.npz_payload())
    payload = review.json_payload()
    payload["arrays_filename"] = arrays_path.name
    payload["arrays_sha256"] = _file_sha256(arrays_path)
    json_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    return {"metadata": json_path, "arrays": arrays_path}


def load_paired_ab_review(
    metadata_path: str | Path,
    arrays_path: str | Path | None = None,
) -> PairedABReview:
    """Load and fully validate a saved review without enabling pickle.

    The JSON schema, exact NPZ file digest, expected array inventory, sensor
    identities, series descriptors, and neutral references are all restored and
    revalidated through the immutable scientific dataclasses.
    """

    metadata_file = Path(metadata_path)
    payload = json.loads(
        metadata_file.read_text(encoding="utf-8"),
        parse_constant=_reject_nonstandard_json_constant,
    )
    if not isinstance(payload, dict):
        raise ValueError("A/B metadata root must be a JSON object")
    if payload.get("schema") != "cervical_imu_lab.paired_ab_review.v1":
        raise ValueError("unsupported paired A/B review schema")
    if payload.get("delta_definition") != "B_minus_A":
        raise ValueError("unsupported paired A/B review delta definition")
    if (
        payload.get("independent_accuracy") is not False
        or payload.get("imu_used_for_selection_or_scoring") is not False
        or payload.get("manual_label_disagreement_called_accuracy") is not False
    ):
        raise ValueError("paired A/B metadata violates the disagreement-only scientific contract")
    recorded_name = payload.get("arrays_filename")
    if not isinstance(recorded_name, str) or Path(recorded_name).name != recorded_name:
        raise ValueError("A/B metadata contains an invalid arrays filename")
    resolved_arrays = metadata_file.parent / recorded_name if arrays_path is None else Path(arrays_path)
    recorded_digest = str(payload.get("arrays_sha256", "")).lower()
    if not _SHA256.fullmatch(recorded_digest):
        raise ValueError("A/B metadata does not contain a valid arrays SHA-256")
    if _file_sha256(resolved_arrays) != recorded_digest:
        raise ValueError("paired A/B arrays SHA-256 differs from the metadata record")

    series_descriptors = payload.get("series")
    if not isinstance(series_descriptors, dict) or not series_descriptors:
        raise ValueError("A/B metadata contains no series descriptors")
    core_keys = {
        "frame_indices",
        "timestamps_s",
        "sensor_ids",
        "valid_a",
        "valid_b",
        "pair_valid",
        "missingness_code",
    }
    expected_keys = set(core_keys)
    for name in series_descriptors:
        expected_keys.update(
            {
                f"{name}__a",
                f"{name}__b",
                f"{name}__delta_b_minus_a",
                f"{name}__pair_valid",
            }
        )
    with np.load(resolved_arrays, allow_pickle=False) as archive:
        if set(archive.files) != expected_keys:
            missing = sorted(expected_keys - set(archive.files))
            unexpected = sorted(set(archive.files) - expected_keys)
            raise ValueError(
                f"paired A/B array inventory differs; missing={missing}, unexpected={unexpected}"
            )
        arrays = {name: np.asarray(archive[name]) for name in archive.files}
    if any(array.dtype.hasobject for array in arrays.values()):
        raise TypeError("paired A/B arrays cannot contain object data")

    recorded_sensor_ids = tuple(str(item) for item in payload.get("sensor_ids", ()))
    array_sensor_ids = tuple(str(item) for item in arrays["sensor_ids"].tolist())
    if recorded_sensor_ids != array_sensor_ids:
        raise ValueError("paired A/B sensor identities differ between JSON and NPZ")
    if int(payload.get("frame_count", -1)) != int(arrays["frame_indices"].size):
        raise ValueError("paired A/B frame count differs between JSON and NPZ")
    series: dict[str, PairedSeries] = {}
    for name, descriptor in series_descriptors.items():
        if not isinstance(descriptor, dict) or descriptor.get("name") != name:
            raise ValueError(f"paired A/B series descriptor {name!r} is invalid")
        if descriptor.get("delta_definition") != "B_minus_A":
            raise ValueError(f"paired A/B series {name!r} has an unsupported delta definition")
        if list(arrays[f"{name}__a"].shape) != descriptor.get("value_shape"):
            raise ValueError(f"paired A/B series {name!r} value shape differs from metadata")
        if list(arrays[f"{name}__pair_valid"].shape) != descriptor.get("validity_shape"):
            raise ValueError(f"paired A/B series {name!r} validity shape differs from metadata")
        series[name] = PairedSeries(
            name=name,
            units=str(descriptor["units"]),
            values_a=arrays[f"{name}__a"],
            values_b=arrays[f"{name}__b"],
            delta_b_minus_a=arrays[f"{name}__delta_b_minus_a"],
            pair_valid=arrays[f"{name}__pair_valid"],
            circular=bool(descriptor.get("circular_difference", False)),
            interpretation=str(
                descriptor.get(
                    "interpretation", "algorithm_or_configuration_disagreement_not_accuracy"
                )
            ),
        )
    neutral_a = _neutral_from_json(payload.get("neutral_estimate_a"))
    neutral_b = _neutral_from_json(payload.get("neutral_estimate_b"))
    return PairedABReview(
        source_sha256=str(payload["source_sha256"]),
        label_a=str(payload["label_a"]),
        label_b=str(payload["label_b"]),
        backend_id_a=str(payload["backend_id_a"]),
        backend_id_b=str(payload["backend_id_b"]),
        sensor_ids=recorded_sensor_ids,
        frame_indices=arrays["frame_indices"],
        timestamps_s=arrays["timestamps_s"],
        valid_a=arrays["valid_a"],
        valid_b=arrays["valid_b"],
        pair_valid=arrays["pair_valid"],
        missingness_code=arrays["missingness_code"],
        series=series,
        neutral_estimate_a=neutral_a,
        neutral_estimate_b=neutral_b,
        metadata=payload.get("metadata", {}),
    )


def _paired_series(
    name: str,
    units: str,
    values_a: object,
    values_b: object,
    valid_a: object,
    valid_b: object,
    *,
    circular: Literal["rad", "deg"] | None = None,
) -> PairedSeries:
    a = np.asarray(values_a, dtype=np.float64).copy()
    b = np.asarray(values_b, dtype=np.float64).copy()
    if a.shape != b.shape:
        raise ValueError(f"A/B {name} shapes differ")
    mask_a = np.asarray(valid_a, dtype=np.bool_)
    mask_b = np.asarray(valid_b, dtype=np.bool_)
    if mask_a.shape != mask_b.shape:
        raise ValueError(f"A/B {name} validity shapes differ")
    pair = mask_a & mask_b
    broadcast = _broadcast_valid(pair, a.shape)
    delta = b - a
    if circular == "rad":
        delta = np.arctan2(np.sin(delta), np.cos(delta))
    elif circular == "deg":
        delta = wrap_angle_difference_deg(delta)
    delta[~broadcast] = np.nan
    return PairedSeries(
        name=name,
        units=units,
        values_a=a,
        values_b=b,
        delta_b_minus_a=delta,
        pair_valid=pair,
        circular=circular is not None,
    )


def _masked(values: object, valid: BoolArray) -> FloatArray:
    output = np.asarray(values, dtype=np.float64).copy()
    broadcast = _broadcast_valid(valid, output.shape)
    output[~broadcast] = np.nan
    return output


def _geometric_external_angle_deg(
    centers_xy: FloatArray,
    sensor_ids: tuple[str, ...],
    base_sensor_id: str,
) -> FloatArray:
    if base_sensor_id not in sensor_ids:
        return np.full(centers_xy.shape[0], np.nan, dtype=np.float64)
    base = sensor_ids.index(base_sensor_id)
    if base not in {0, len(sensor_ids) - 1}:
        raise ValueError("A/B external-angle base sensor must be an endpoint of the holder chain")
    tip = len(sensor_ids) - 1 if base == 0 else 0
    tangent = chain_tangent_angles_deg(centers_xy)
    return wrap_angle_difference_deg(tangent[:, tip] - tangent[:, base])


def _physical_positions(
    result: TrackingResult,
    *,
    base_sensor_id: str,
    x_anterior_sign: int,
) -> tuple[FloatArray, str]:
    shape = (result.frame_count, result.holder_count, 2)
    try:
        values = tracking_sensor_positions_mm(
            result,
            base_sensor_id=base_sensor_id,
            body_relative=True,
            x_sign=x_anterior_sign,
        )
    except (KeyError, ValueError) as exc:
        return np.full(shape, np.nan, dtype=np.float64), f"unavailable: {exc}"
    return np.asarray(values, dtype=np.float64), "available_from_declared_holder_geometry"


def _physical_orientations(
    result: TrackingResult,
    *,
    base_sensor_id: str,
    x_anterior_sign: int,
) -> tuple[FloatArray, str]:
    shape = (result.frame_count, result.holder_count)
    try:
        values = tracking_holder_orientations_rad(
            result,
            base_sensor_id=base_sensor_id,
            x_sign=x_anterior_sign,
            body_relative=True,
        )
    except (KeyError, ValueError) as exc:
        return np.full(shape, np.nan, dtype=np.float64), f"unavailable: {exc}"
    return np.asarray(values, dtype=np.float64), "available_in_declared_physiological_frame"


def _validate_matching_evidence(result_a: TrackingResult, result_b: TrackingResult) -> None:
    if not np.array_equal(result_a.frame_indices, result_b.frame_indices):
        raise ValueError("A/B results must contain identical absolute source frame indices")
    if not np.array_equal(result_a.timestamps_s, result_b.timestamps_s):
        raise ValueError("A/B results must contain identical actual presentation timestamps")
    if result_a.sensor_ids != result_b.sensor_ids:
        raise ValueError("A/B results must contain identical ordered sensor identities")


def _resolve_source_sha256(
    result: TrackingResult,
    explicit: str | None,
    *,
    label: str,
) -> str:
    metadata = result.metadata
    candidates: set[str] = set()
    for path in (
        ("source_sha256",),
        ("source_video_sha256",),
        ("tracker_input_preprocessing", "source_sha256"),
        ("source_video", "sha256"),
    ):
        value: Any = metadata
        for key in path:
            if not isinstance(value, Mapping) or key not in value:
                value = None
                break
            value = value[key]
        if value is not None:
            digest = str(value).lower()
            if not _SHA256.fullmatch(digest):
                raise ValueError(f"result {label} contains an invalid embedded source SHA-256")
            candidates.add(digest)
    if len(candidates) > 1:
        raise ValueError(f"result {label} contains contradictory source SHA-256 provenance")
    embedded = next(iter(candidates), None)
    if explicit is not None:
        digest = str(explicit).lower()
        if not _SHA256.fullmatch(digest):
            raise ValueError(f"explicit result {label} source SHA-256 is invalid")
        if embedded is not None and embedded != digest:
            raise ValueError(f"explicit result {label} source SHA-256 contradicts embedded provenance")
        return digest
    if embedded is None:
        raise ValueError(
            f"result {label} has no source SHA-256; supply it explicitly or attach source provenance"
        )
    return embedded


def _missingness_code(valid_a: BoolArray, valid_b: BoolArray) -> NDArray[np.uint8]:
    code = np.full(valid_a.shape, 3, dtype=np.uint8)
    code[valid_a & valid_b] = 0
    code[valid_a & ~valid_b] = 1
    code[~valid_a & valid_b] = 2
    return code


def _json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, (np.integer, int)) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if np.isfinite(number) else None
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if value is None or isinstance(value, str):
        return value
    return str(value)


def _neutral_from_json(payload: Any) -> NeutralEstimate | None:
    if payload is None:
        return None
    if not isinstance(payload, dict):
        raise ValueError("paired A/B neutral reference must be a JSON object or null")
    return NeutralEstimate.from_dict(_null_numeric_values_to_nan(payload))


def _null_numeric_values_to_nan(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _null_numeric_values_to_nan(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_null_numeric_values_to_nan(item) for item in value]
    return float("nan") if value is None else value


def _file_sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        while block := handle.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _reject_nonstandard_json_constant(value: str) -> None:
    raise ValueError(f"non-standard JSON numeric constant is not allowed: {value}")


__all__ = [
    "PairedABReview",
    "PairedSeries",
    "build_paired_ab_review",
    "load_paired_ab_review",
    "save_paired_ab_review",
]
