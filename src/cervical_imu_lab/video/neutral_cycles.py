"""Robust neutral references and offline, review-gated movement segmentation.

Nothing in this module infers anatomical neutral autonomously.  A reviewed
neutral interval defines the reference.  Later neutral dwells and crossings are
only *proposals* until a reviewer confirms them.  Cycle detection is offline by
design and preserves missing samples rather than interpolating across gaps.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray
from scipy.signal import find_peaks

from .selection import TemporalSelection

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]
ReviewStatus = Literal["proposed", "confirmed", "rejected"]
EventKind = Literal["dwell", "crossing"]


def _readonly(value: object, *, dtype: Any, ndim: int, label: str) -> NDArray[Any]:
    array = np.asarray(value, dtype=dtype).copy()
    if array.ndim != ndim:
        raise ValueError(f"{label} must have {ndim} dimensions")
    array.setflags(write=False)
    return array


def _wrap_radians(values: object) -> FloatArray:
    array = np.asarray(values, dtype=np.float64)
    return (array + np.pi) % (2.0 * np.pi) - np.pi


def _wrap_degrees(values: object) -> FloatArray:
    array = np.asarray(values, dtype=np.float64)
    return (array + 180.0) % 360.0 - 180.0


def _robust_circular_location(values: FloatArray, *, min_samples: int) -> tuple[float, int]:
    finite = values[np.isfinite(values)]
    count = int(finite.size)
    if count < min_samples:
        return float("nan"), count
    seed = float(np.arctan2(np.sum(np.sin(finite)), np.sum(np.cos(finite))))
    residuals = _wrap_radians(finite - seed)
    return float(_wrap_radians(seed + np.median(residuals))), count


@dataclass(frozen=True, slots=True)
class NeutralEstimate:
    """Robust interval estimate; unavailable references remain NaN."""

    sensor_ids: tuple[str, ...]
    sample_frame_indices: NDArray[np.int64]
    sample_pts_s: FloatArray
    position_xy: FloatArray
    holder_orientation_rad: FloatArray
    external_angle_deg: float
    position_valid_counts: NDArray[np.int64]
    orientation_valid_counts: NDArray[np.int64]
    external_angle_valid_count: int
    min_valid_samples: int
    method: str = "coordinate_median_and_circular_median"

    def __post_init__(self) -> None:
        sensor_ids = tuple(str(item) for item in self.sensor_ids)
        if not sensor_ids or len(sensor_ids) != len(set(sensor_ids)):
            raise ValueError("neutral estimate sensor identifiers must be non-empty and unique")
        frames = _readonly(
            self.sample_frame_indices,
            dtype=np.int64,
            ndim=1,
            label="neutral sample frame indices",
        )
        timestamps = _readonly(
            self.sample_pts_s,
            dtype=np.float64,
            ndim=1,
            label="neutral sample timestamps",
        )
        positions = _readonly(self.position_xy, dtype=np.float64, ndim=2, label="neutral positions")
        orientations = _readonly(
            self.holder_orientation_rad,
            dtype=np.float64,
            ndim=1,
            label="neutral holder orientations",
        )
        position_counts = _readonly(
            self.position_valid_counts,
            dtype=np.int64,
            ndim=1,
            label="neutral position counts",
        )
        orientation_counts = _readonly(
            self.orientation_valid_counts,
            dtype=np.int64,
            ndim=1,
            label="neutral orientation counts",
        )
        holder_count = len(sensor_ids)
        if frames.shape != timestamps.shape or frames.size == 0:
            raise ValueError("neutral estimate needs equal non-empty frame and timestamp vectors")
        if positions.shape != (holder_count, 2):
            raise ValueError("neutral positions must have shape (holder, 2)")
        if orientations.shape != (holder_count,):
            raise ValueError("neutral orientations must have shape (holder,)")
        if position_counts.shape != (holder_count,) or orientation_counts.shape != (holder_count,):
            raise ValueError("neutral valid-count vectors must have one entry per holder")
        if self.min_valid_samples < 1:
            raise ValueError("minimum valid neutral sample count must be positive")
        if self.external_angle_valid_count < 0:
            raise ValueError("external-angle valid count cannot be negative")
        object.__setattr__(self, "sensor_ids", sensor_ids)
        object.__setattr__(self, "sample_frame_indices", frames)
        object.__setattr__(self, "sample_pts_s", timestamps)
        object.__setattr__(self, "position_xy", positions)
        object.__setattr__(self, "holder_orientation_rad", orientations)
        object.__setattr__(self, "position_valid_counts", position_counts)
        object.__setattr__(self, "orientation_valid_counts", orientation_counts)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "cervical_imu_lab.neutral_estimate.v1",
            "sensor_ids": list(self.sensor_ids),
            "sample_frame_indices": self.sample_frame_indices.tolist(),
            "sample_pts_s": self.sample_pts_s.tolist(),
            "position_xy": self.position_xy.tolist(),
            "holder_orientation_rad": self.holder_orientation_rad.tolist(),
            "external_angle_deg": self.external_angle_deg,
            "position_valid_counts": self.position_valid_counts.tolist(),
            "orientation_valid_counts": self.orientation_valid_counts.tolist(),
            "external_angle_valid_count": self.external_angle_valid_count,
            "min_valid_samples": self.min_valid_samples,
            "method": self.method,
            "missing_references_are_nan": True,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> NeutralEstimate:
        return cls(
            sensor_ids=tuple(payload["sensor_ids"]),
            sample_frame_indices=np.asarray(payload["sample_frame_indices"], dtype=np.int64),
            sample_pts_s=np.asarray(payload["sample_pts_s"], dtype=np.float64),
            position_xy=np.asarray(payload["position_xy"], dtype=np.float64),
            holder_orientation_rad=np.asarray(
                payload["holder_orientation_rad"], dtype=np.float64
            ),
            external_angle_deg=float(payload["external_angle_deg"]),
            position_valid_counts=np.asarray(payload["position_valid_counts"], dtype=np.int64),
            orientation_valid_counts=np.asarray(
                payload["orientation_valid_counts"], dtype=np.int64
            ),
            external_angle_valid_count=int(payload["external_angle_valid_count"]),
            min_valid_samples=int(payload["min_valid_samples"]),
            method=str(payload.get("method", "coordinate_median_and_circular_median")),
        )


@dataclass(frozen=True, slots=True)
class NeutralReferencedOutputs:
    """Observed signals expressed relative to a robust reviewed neutral estimate."""

    frame_indices: NDArray[np.int64]
    timestamps_s: FloatArray
    position_delta_xy: FloatArray
    holder_orientation_delta_rad: FloatArray
    external_angle_delta_deg: FloatArray
    neutral: NeutralEstimate

    def __post_init__(self) -> None:
        frames = _readonly(self.frame_indices, dtype=np.int64, ndim=1, label="frame indices")
        timestamps = _readonly(self.timestamps_s, dtype=np.float64, ndim=1, label="timestamps")
        positions = _readonly(
            self.position_delta_xy,
            dtype=np.float64,
            ndim=3,
            label="neutral-referenced positions",
        )
        orientations = _readonly(
            self.holder_orientation_delta_rad,
            dtype=np.float64,
            ndim=2,
            label="neutral-referenced orientations",
        )
        external = _readonly(
            self.external_angle_delta_deg,
            dtype=np.float64,
            ndim=1,
            label="neutral-referenced external angle",
        )
        if frames.shape != timestamps.shape or frames.shape != external.shape:
            raise ValueError("neutral-referenced timelines must have equal lengths")
        if positions.shape != (frames.size, len(self.neutral.sensor_ids), 2):
            raise ValueError("neutral-referenced positions have incompatible dimensions")
        if orientations.shape != (frames.size, len(self.neutral.sensor_ids)):
            raise ValueError("neutral-referenced orientations have incompatible dimensions")
        object.__setattr__(self, "frame_indices", frames)
        object.__setattr__(self, "timestamps_s", timestamps)
        object.__setattr__(self, "position_delta_xy", positions)
        object.__setattr__(self, "holder_orientation_delta_rad", orientations)
        object.__setattr__(self, "external_angle_delta_deg", external)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "cervical_imu_lab.neutral_referenced_outputs.v1",
            "frame_indices": self.frame_indices.tolist(),
            "timestamps_s": self.timestamps_s.tolist(),
            "position_delta_xy": self.position_delta_xy.tolist(),
            "holder_orientation_delta_rad": self.holder_orientation_delta_rad.tolist(),
            "external_angle_delta_deg": self.external_angle_delta_deg.tolist(),
            "neutral": self.neutral.to_dict(),
            "missing_observations_remain_nan": True,
        }


def estimate_neutral_reference(
    frame_indices: object,
    timestamps_s: object,
    positions_xy: object,
    holder_orientation_rad: object,
    external_angle_deg: object,
    temporal_selection: TemporalSelection,
    *,
    sensor_ids: tuple[str, ...] | None = None,
    holder_valid: object | None = None,
    external_valid: object | None = None,
    min_valid_samples: int = 3,
) -> NeutralEstimate:
    """Estimate reviewed neutral without imputing any missing holder observations."""

    frames, timestamps, positions, orientations, external = _validated_signals(
        frame_indices,
        timestamps_s,
        positions_xy,
        holder_orientation_rad,
        external_angle_deg,
    )
    if min_valid_samples < 1:
        raise ValueError("minimum valid neutral sample count must be positive")
    temporal_selection.validate_against_timeline(frames, timestamps)
    neutral_mask = temporal_selection.neutral_mask(frames, timestamps)
    sample_frames = frames[neutral_mask]
    sample_timestamps = timestamps[neutral_mask]
    if sample_frames.size < 1:
        raise ValueError("reviewed neutral interval contains no tracking samples")

    holder_count = positions.shape[1]
    ids = sensor_ids or tuple(f"holder_{index + 1}" for index in range(holder_count))
    if len(ids) != holder_count:
        raise ValueError("sensor identifier count must match holder data")
    position_valid = np.isfinite(positions).all(axis=2)
    orientation_valid = np.isfinite(orientations)
    if holder_valid is not None:
        supplied = np.asarray(holder_valid, dtype=bool)
        if supplied.shape != position_valid.shape:
            raise ValueError("holder validity mask must have shape (time, holder)")
        position_valid &= supplied
        orientation_valid &= supplied
    ext_valid = np.isfinite(external)
    if external_valid is not None:
        supplied_external = np.asarray(external_valid, dtype=bool)
        if supplied_external.shape != ext_valid.shape:
            raise ValueError("external-angle validity mask must have shape (time,)")
        ext_valid &= supplied_external

    neutral_positions = np.full((holder_count, 2), np.nan, dtype=np.float64)
    neutral_orientations = np.full(holder_count, np.nan, dtype=np.float64)
    position_counts = np.zeros(holder_count, dtype=np.int64)
    orientation_counts = np.zeros(holder_count, dtype=np.int64)
    for holder in range(holder_count):
        observed_positions = neutral_mask & position_valid[:, holder]
        observed_orientations = neutral_mask & orientation_valid[:, holder]
        position_counts[holder] = int(np.count_nonzero(observed_positions))
        if position_counts[holder] >= min_valid_samples:
            neutral_positions[holder] = np.median(positions[observed_positions, holder], axis=0)
        neutral_orientations[holder], orientation_counts[holder] = _robust_circular_location(
            orientations[observed_orientations, holder], min_samples=min_valid_samples
        )

    observed_external = neutral_mask & ext_valid
    external_count = int(np.count_nonzero(observed_external))
    neutral_external = float("nan")
    if external_count >= min_valid_samples:
        radians, _ = _robust_circular_location(
            np.deg2rad(external[observed_external]), min_samples=min_valid_samples
        )
        neutral_external = float(np.rad2deg(radians))
    return NeutralEstimate(
        sensor_ids=tuple(ids),
        sample_frame_indices=sample_frames,
        sample_pts_s=sample_timestamps,
        position_xy=neutral_positions,
        holder_orientation_rad=neutral_orientations,
        external_angle_deg=neutral_external,
        position_valid_counts=position_counts,
        orientation_valid_counts=orientation_counts,
        external_angle_valid_count=external_count,
        min_valid_samples=min_valid_samples,
    )


def neutral_reference_outputs(
    frame_indices: object,
    timestamps_s: object,
    positions_xy: object,
    holder_orientation_rad: object,
    external_angle_deg: object,
    neutral: NeutralEstimate,
    *,
    holder_valid: object | None = None,
    external_valid: object | None = None,
) -> NeutralReferencedOutputs:
    """Subtract reviewed neutral while retaining every original missing-data gap."""

    frames, timestamps, positions, orientations, external = _validated_signals(
        frame_indices,
        timestamps_s,
        positions_xy,
        holder_orientation_rad,
        external_angle_deg,
    )
    if positions.shape[1] != len(neutral.sensor_ids):
        raise ValueError("neutral reference holder count differs from the signal")
    position_valid = np.isfinite(positions).all(axis=2)
    orientation_valid = np.isfinite(orientations)
    if holder_valid is not None:
        supplied = np.asarray(holder_valid, dtype=bool)
        if supplied.shape != position_valid.shape:
            raise ValueError("holder validity mask must have shape (time, holder)")
        position_valid &= supplied
        orientation_valid &= supplied
    ext_valid = np.isfinite(external)
    if external_valid is not None:
        supplied_external = np.asarray(external_valid, dtype=bool)
        if supplied_external.shape != ext_valid.shape:
            raise ValueError("external-angle validity mask must have shape (time,)")
        ext_valid &= supplied_external

    position_delta = positions - neutral.position_xy[None, :, :]
    orientation_delta = _wrap_radians(orientations - neutral.holder_orientation_rad[None, :])
    external_delta = _wrap_degrees(external - neutral.external_angle_deg)
    position_delta[~position_valid] = np.nan
    orientation_delta[~orientation_valid] = np.nan
    external_delta[~ext_valid] = np.nan
    return NeutralReferencedOutputs(
        frame_indices=frames,
        timestamps_s=timestamps,
        position_delta_xy=position_delta,
        holder_orientation_delta_rad=orientation_delta,
        external_angle_delta_deg=external_delta,
        neutral=neutral,
    )


@dataclass(frozen=True, slots=True)
class NeutralEventCandidate:
    """A neutral event proposal that has no scientific status until reviewed."""

    candidate_id: str
    kind: EventKind
    start_frame_index: int
    end_frame_index: int
    representative_frame_index: int
    start_pts_s: float
    end_pts_s: float
    representative_pts_s: float
    score: float
    review_status: ReviewStatus = "proposed"

    def __post_init__(self) -> None:
        if not self.candidate_id:
            raise ValueError("neutral candidate identifier is required")
        if self.kind not in {"dwell", "crossing"}:
            raise ValueError("neutral event kind must be dwell or crossing")
        if self.review_status not in {"proposed", "confirmed", "rejected"}:
            raise ValueError("neutral candidate review status is invalid")
        if not self.start_frame_index <= self.representative_frame_index <= self.end_frame_index:
            raise ValueError("neutral representative frame must lie inside its candidate interval")
        if not self.start_pts_s <= self.representative_pts_s <= self.end_pts_s:
            raise ValueError("neutral representative PTS must lie inside its candidate interval")
        if not np.isfinite(self.score) or not 0.0 <= self.score <= 1.0:
            raise ValueError("neutral candidate score must be between zero and one")

    @property
    def confirmed(self) -> bool:
        return self.review_status == "confirmed"

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "kind": self.kind,
            "start": {"frame_index": self.start_frame_index, "pts_s": self.start_pts_s},
            "end": {"frame_index": self.end_frame_index, "pts_s": self.end_pts_s},
            "representative": {
                "frame_index": self.representative_frame_index,
                "pts_s": self.representative_pts_s,
            },
            "score": self.score,
            "review_status": self.review_status,
            "automatic_confirmation": False,
        }


def propose_neutral_events(
    frame_indices: object,
    timestamps_s: object,
    neutral_angle_deg: object,
    *,
    tolerance_deg: float = 2.0,
    minimum_dwell_s: float = 0.3,
    maximum_dwell_speed_deg_s: float = 5.0,
    crossing_window_deg: float = 4.0,
) -> tuple[NeutralEventCandidate, ...]:
    """Propose neutral dwells/crossings without interpolation or auto-confirmation."""

    frames, timestamps, signal = _validated_scalar_signal(
        frame_indices, timestamps_s, neutral_angle_deg
    )
    if tolerance_deg <= 0.0 or minimum_dwell_s < 0.0:
        raise ValueError("neutral tolerance must be positive and dwell duration non-negative")
    if maximum_dwell_speed_deg_s < 0.0 or crossing_window_deg <= 0.0:
        raise ValueError("neutral speed and crossing window thresholds are invalid")
    near = np.isfinite(signal) & (np.abs(signal) <= tolerance_deg)
    dwells: list[NeutralEventCandidate] = []
    dwell_sample_ranges: list[tuple[int, int]] = []
    for start, stop in _contiguous_true_runs(near, frames, timestamps):
        duration = float(timestamps[stop] - timestamps[start])
        if duration < minimum_dwell_s:
            continue
        values = signal[start : stop + 1]
        interval_times = timestamps[start : stop + 1]
        if values.size > 1:
            speeds = np.abs(np.diff(values) / np.diff(interval_times))
            max_speed = float(np.max(speeds))
        else:
            max_speed = 0.0
        if max_speed > maximum_dwell_speed_deg_s:
            continue
        representative = start + int(np.argmin(np.abs(values)))
        max_abs = float(np.max(np.abs(values)))
        score = max(0.0, 1.0 - max_abs / tolerance_deg)
        dwells.append(
            NeutralEventCandidate(
                candidate_id=f"dwell:{int(frames[start])}-{int(frames[stop])}",
                kind="dwell",
                start_frame_index=int(frames[start]),
                end_frame_index=int(frames[stop]),
                representative_frame_index=int(frames[representative]),
                start_pts_s=float(timestamps[start]),
                end_pts_s=float(timestamps[stop]),
                representative_pts_s=float(timestamps[representative]),
                score=score,
            )
        )
        dwell_sample_ranges.append((start, stop))

    crossings: list[NeutralEventCandidate] = []
    seen_representatives: set[int] = set()
    for index in range(len(signal) - 1):
        if not (
            np.isfinite(signal[index])
            and np.isfinite(signal[index + 1])
            and frames[index + 1] == frames[index] + 1
            and timestamps[index + 1] > timestamps[index]
        ):
            continue
        left, right = float(signal[index]), float(signal[index + 1])
        sign_change = left == 0.0 or right == 0.0 or np.signbit(left) != np.signbit(right)
        if not sign_change or min(abs(left), abs(right)) > crossing_window_deg:
            continue
        if any(start <= index + 1 and stop >= index for start, stop in dwell_sample_ranges):
            continue
        representative = index if abs(left) <= abs(right) else index + 1
        if representative in seen_representatives:
            continue
        seen_representatives.add(representative)
        score = max(0.0, 1.0 - min(abs(left), abs(right)) / crossing_window_deg)
        crossings.append(
            NeutralEventCandidate(
                candidate_id=f"crossing:{int(frames[index])}-{int(frames[index + 1])}",
                kind="crossing",
                start_frame_index=int(frames[index]),
                end_frame_index=int(frames[index + 1]),
                representative_frame_index=int(frames[representative]),
                start_pts_s=float(timestamps[index]),
                end_pts_s=float(timestamps[index + 1]),
                representative_pts_s=float(timestamps[representative]),
                score=score,
            )
        )
    return tuple(sorted((*dwells, *crossings), key=lambda event: event.start_frame_index))


def review_neutral_candidates(
    candidates: tuple[NeutralEventCandidate, ...],
    *,
    accepted_ids: set[str] | frozenset[str] = frozenset(),
    rejected_ids: set[str] | frozenset[str] = frozenset(),
) -> tuple[NeutralEventCandidate, ...]:
    """Apply an explicit human review decision; unspecified proposals stay proposed."""

    accepted = set(accepted_ids)
    rejected = set(rejected_ids)
    if accepted & rejected:
        raise ValueError("a neutral candidate cannot be both accepted and rejected")
    known = {candidate.candidate_id for candidate in candidates}
    unknown = (accepted | rejected) - known
    if unknown:
        raise KeyError(f"unknown neutral candidate identifiers: {sorted(unknown)}")
    output = []
    for candidate in candidates:
        status: ReviewStatus = candidate.review_status
        if candidate.candidate_id in accepted:
            status = "confirmed"
        elif candidate.candidate_id in rejected:
            status = "rejected"
        output.append(replace(candidate, review_status=status))
    return tuple(output)


@dataclass(frozen=True, slots=True)
class MotionCycle:
    """Offline movement segment bounded by evidence, never by an assumed neutral."""

    cycle_id: str
    boundary_mode: str
    start_frame_index: int
    end_frame_index: int
    start_pts_s: float
    end_pts_s: float
    turning_frame_index: int
    turning_pts_s: float
    direction: str
    excursion_deg: float
    observed_fraction: float
    contains_missing: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "cycle_id": self.cycle_id,
            "boundary_mode": self.boundary_mode,
            "start": {"frame_index": self.start_frame_index, "pts_s": self.start_pts_s},
            "end": {"frame_index": self.end_frame_index, "pts_s": self.end_pts_s},
            "turning_point": {
                "frame_index": self.turning_frame_index,
                "pts_s": self.turning_pts_s,
            },
            "direction": self.direction,
            "excursion_deg": self.excursion_deg,
            "observed_fraction": self.observed_fraction,
            "contains_missing": self.contains_missing,
            "missing_samples_were_not_filled": True,
        }


def detect_offline_cycles(
    frame_indices: object,
    timestamps_s: object,
    neutral_angle_deg: object,
    *,
    reviewed_neutral_events: tuple[NeutralEventCandidate, ...] = (),
    minimum_excursion_deg: float = 3.0,
    minimum_duration_s: float = 0.2,
) -> tuple[MotionCycle, ...]:
    """Segment recorded motion using confirmed neutral evidence or reversals.

    Two or more confirmed neutral events bound neutral-to-neutral cycles.  With
    fewer confirmed neutral events, the offline fallback uses local extrema and
    direction reversals.  It never inserts a neutral point that was not observed
    and never bridges a missing-data gap in reversal-based segmentation.
    """

    frames, timestamps, signal = _validated_scalar_signal(
        frame_indices, timestamps_s, neutral_angle_deg
    )
    if minimum_excursion_deg <= 0.0 or minimum_duration_s < 0.0:
        raise ValueError("cycle excursion must be positive and duration non-negative")
    frame_lookup = {int(frame): index for index, frame in enumerate(frames)}
    confirmed = sorted(
        (event for event in reviewed_neutral_events if event.confirmed),
        key=lambda event: event.representative_frame_index,
    )
    for event in confirmed:
        if event.representative_frame_index not in frame_lookup:
            raise ValueError("confirmed neutral event is outside the analyzed timeline")

    cycles: list[MotionCycle] = []
    if len(confirmed) >= 2:
        for left, right in zip(confirmed[:-1], confirmed[1:], strict=True):
            start = frame_lookup[left.representative_frame_index]
            stop = frame_lookup[right.representative_frame_index]
            cycle = _build_cycle(
                frames,
                timestamps,
                signal,
                start,
                stop,
                boundary_mode="confirmed_neutral_to_neutral",
                minimum_excursion_deg=minimum_excursion_deg,
                minimum_duration_s=minimum_duration_s,
                ordinal=len(cycles) + 1,
            )
            if cycle is not None:
                cycles.append(cycle)
        return tuple(cycles)

    finite = np.isfinite(signal)
    extrema: list[int] = []
    for start, stop in _contiguous_true_runs(finite, frames, timestamps):
        values = signal[start : stop + 1]
        if values.size < 3:
            continue
        peaks, _ = find_peaks(values, prominence=minimum_excursion_deg)
        valleys, _ = find_peaks(-values, prominence=minimum_excursion_deg)
        extrema.extend(start + int(index) for index in np.concatenate((peaks, valleys)))
    boundaries = sorted(set(extrema))
    mode_for_frame: dict[int, str] = {index: "reversal" for index in boundaries}
    if len(confirmed) == 1:
        neutral_index = frame_lookup[confirmed[0].representative_frame_index]
        boundaries = sorted(set((*boundaries, neutral_index)))
        mode_for_frame[neutral_index] = "confirmed_neutral"

    for start, stop in zip(boundaries[:-1], boundaries[1:], strict=True):
        if not _interval_is_contiguous_and_observed(start, stop, finite, frames, timestamps):
            continue
        touches_confirmed_neutral = (
            mode_for_frame.get(start) == "confirmed_neutral"
            or mode_for_frame.get(stop) == "confirmed_neutral"
        )
        if touches_confirmed_neutral:
            boundary_mode = "confirmed_neutral_to_reversal"
        else:
            boundary_mode = "direction_reversal_to_reversal"
        cycle = _build_cycle(
            frames,
            timestamps,
            signal,
            start,
            stop,
            boundary_mode=boundary_mode,
            minimum_excursion_deg=minimum_excursion_deg,
            minimum_duration_s=minimum_duration_s,
            ordinal=len(cycles) + 1,
        )
        if cycle is not None:
            cycles.append(cycle)
    return tuple(cycles)


def _build_cycle(
    frames: NDArray[np.int64],
    timestamps: FloatArray,
    signal: FloatArray,
    start: int,
    stop: int,
    *,
    boundary_mode: str,
    minimum_excursion_deg: float,
    minimum_duration_s: float,
    ordinal: int,
) -> MotionCycle | None:
    if stop <= start or timestamps[stop] - timestamps[start] < minimum_duration_s:
        return None
    segment = signal[start : stop + 1]
    finite = np.isfinite(segment)
    if np.count_nonzero(finite) < 2:
        return None
    if boundary_mode == "confirmed_neutral_to_neutral":
        excursion = float(np.max(np.abs(segment[finite])))
    else:
        if not np.isfinite(signal[start]) or not np.isfinite(signal[stop]):
            return None
        excursion = float(abs(signal[stop] - signal[start]))
    if excursion < minimum_excursion_deg:
        return None
    local_finite_indices = np.flatnonzero(finite)
    turning_local = int(local_finite_indices[np.argmax(np.abs(segment[finite]))])
    turning = start + turning_local
    if boundary_mode == "confirmed_neutral_to_neutral":
        direction = "positive_excursion" if signal[turning] >= 0.0 else "negative_excursion"
    else:
        direction = "increasing" if signal[stop] > signal[start] else "decreasing"
    observed_fraction = float(np.count_nonzero(finite) / finite.size)
    return MotionCycle(
        cycle_id=f"cycle:{ordinal}:{int(frames[start])}-{int(frames[stop])}",
        boundary_mode=boundary_mode,
        start_frame_index=int(frames[start]),
        end_frame_index=int(frames[stop]),
        start_pts_s=float(timestamps[start]),
        end_pts_s=float(timestamps[stop]),
        turning_frame_index=int(frames[turning]),
        turning_pts_s=float(timestamps[turning]),
        direction=direction,
        excursion_deg=excursion,
        observed_fraction=observed_fraction,
        contains_missing=not bool(np.all(finite)),
    )


def _validated_signals(
    frame_indices: object,
    timestamps_s: object,
    positions_xy: object,
    holder_orientation_rad: object,
    external_angle_deg: object,
) -> tuple[NDArray[np.int64], FloatArray, FloatArray, FloatArray, FloatArray]:
    frames, timestamps, external = _validated_scalar_signal(
        frame_indices, timestamps_s, external_angle_deg
    )
    positions = np.asarray(positions_xy, dtype=np.float64)
    orientations = np.asarray(holder_orientation_rad, dtype=np.float64)
    if positions.ndim != 3 or positions.shape[0] != frames.size or positions.shape[2] != 2:
        raise ValueError("positions must have shape (time, holder, 2)")
    if orientations.shape != positions.shape[:2]:
        raise ValueError("holder orientations must have shape (time, holder)")
    return frames, timestamps, positions, orientations, external


def _validated_scalar_signal(
    frame_indices: object,
    timestamps_s: object,
    values: object,
) -> tuple[NDArray[np.int64], FloatArray, FloatArray]:
    frames = np.asarray(frame_indices, dtype=np.int64)
    timestamps = np.asarray(timestamps_s, dtype=np.float64)
    signal = np.asarray(values, dtype=np.float64)
    if frames.ndim != 1 or timestamps.ndim != 1 or signal.ndim != 1:
        raise ValueError("frame indices, timestamps, and scalar signal must be vectors")
    if not (frames.shape == timestamps.shape == signal.shape) or frames.size == 0:
        raise ValueError("frame indices, timestamps, and scalar signal must have equal non-zero length")
    if not np.isfinite(timestamps).all():
        raise ValueError("presentation timestamps must be finite")
    if np.any(np.diff(frames) <= 0) or np.any(np.diff(timestamps) <= 0.0):
        raise ValueError("frame indices and presentation timestamps must be strictly increasing")
    return frames, timestamps, signal


def _contiguous_true_runs(
    mask: BoolArray,
    frames: NDArray[np.int64],
    timestamps: FloatArray,
) -> tuple[tuple[int, int], ...]:
    active = np.flatnonzero(mask)
    if active.size == 0:
        return ()
    breaks = np.flatnonzero(
        (np.diff(active) != 1)
        | (np.diff(frames[active]) != 1)
        | (np.diff(timestamps[active]) <= 0.0)
    )
    starts = np.concatenate(([0], breaks + 1))
    stops = np.concatenate((breaks, [active.size - 1]))
    return tuple(
        (int(active[left]), int(active[right]))
        for left, right in zip(starts, stops, strict=True)
    )


def _interval_is_contiguous_and_observed(
    start: int,
    stop: int,
    finite: BoolArray,
    frames: NDArray[np.int64],
    timestamps: FloatArray,
) -> bool:
    return bool(
        np.all(finite[start : stop + 1])
        and np.all(np.diff(frames[start : stop + 1]) == 1)
        and np.all(np.diff(timestamps[start : stop + 1]) > 0.0)
    )


__all__ = [
    "MotionCycle",
    "NeutralEstimate",
    "NeutralEventCandidate",
    "NeutralReferencedOutputs",
    "detect_offline_cycles",
    "estimate_neutral_reference",
    "neutral_reference_outputs",
    "propose_neutral_events",
    "review_neutral_candidates",
]
