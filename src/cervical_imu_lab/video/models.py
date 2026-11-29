"""Immutable scientific models for individually identified rigid holders.

Endpoint coordinates are always explicitly image pixels.  The holder sensing
centre is derived from its observed rear edge and investigator-supplied
physical dimensions; neither image observations nor the derived centre are
claimed to be vertebral positions.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]
IntArray = NDArray[np.int64]
PointXY = tuple[float, float]
DEFAULT_SENSOR_IDS = tuple(f"S{number}" for number in range(1, 9))


def _finite_point(value: Any, *, label: str) -> PointXY:
    point = np.asarray(value, dtype=np.float64)
    if point.shape != (2,) or not np.isfinite(point).all():
        raise ValueError(f"{label} must contain two finite image coordinates")
    return float(point[0]), float(point[1])


def _readonly_array(value: Any, *, dtype: Any, ndim: int, label: str) -> NDArray[Any]:
    array = np.asarray(value, dtype=dtype).copy()
    if array.ndim != ndim:
        raise ValueError(f"{label} must have {ndim} dimensions")
    array.setflags(write=False)
    return array


def _frozen_metadata(value: Mapping[str, Any] | None) -> Mapping[str, Any]:
    if value is None:
        return MappingProxyType({})
    return MappingProxyType({str(key): _freeze_metadata_value(item) for key, item in value.items()})


def _freeze_metadata_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType(
            {str(key): _freeze_metadata_value(item) for key, item in value.items()}
        )
    if isinstance(value, (tuple, list)):
        return tuple(_freeze_metadata_value(item) for item in value)
    if isinstance(value, (set, frozenset)):
        return frozenset(_freeze_metadata_value(item) for item in value)
    if isinstance(value, np.ndarray):
        output = value.copy()
        output.setflags(write=False)
        return output
    return value


@dataclass(frozen=True, slots=True)
class HolderGeometryProfile:
    """Investigator-verified rigid-holder dimensions in millimetres.

    ``center_offset_parallel_mm`` is measured from the midpoint toward the
    annotated *upper* edge endpoint.  ``center_offset_normal_mm`` is measured
    along ``n=(-t_y,t_x)`` for that tangent. With displayed image +X right and
    +Y down, this is clockwise 90 degrees, not anatomical left/right.
    ``facing_sign`` multiplies the normal offset to choose the physical side.

    There is intentionally no default edge height: an invented physical scale
    would make a pixel trajectory incorrectly appear to be a metric measurement.
    """

    name: str
    edge_height_mm: float
    center_offset_parallel_mm: float = 0.0
    center_offset_normal_mm: float = 0.0
    holder_pitch_mm: float | None = None
    facing_sign: int = 1
    sensor_ids: tuple[str, ...] = DEFAULT_SENSOR_IDS
    description: str = ""
    reference_edge_length_px: float | None = None

    def __post_init__(self) -> None:
        if self.reference_edge_length_px is not None and (
            not np.isfinite(self.reference_edge_length_px) or self.reference_edge_length_px <= 1e-9
        ):
            raise ValueError("common reference edge length must be positive finite pixels")
        if not self.name.strip():
            raise ValueError("holder geometry profile name is required")
        if not np.isfinite(self.edge_height_mm) or self.edge_height_mm <= 0.0:
            raise ValueError("verified rear-edge height must be positive finite millimetres")
        if not np.isfinite([self.center_offset_parallel_mm, self.center_offset_normal_mm]).all():
            raise ValueError("sensing-centre offsets must be finite millimetres")
        if self.holder_pitch_mm is not None and (
            not np.isfinite(self.holder_pitch_mm) or self.holder_pitch_mm <= 0.0
        ):
            raise ValueError("optional holder pitch must be positive finite millimetres")
        if self.facing_sign not in {-1, 1}:
            raise ValueError("holder facing sign must be -1 or +1")
        sensor_ids = tuple(str(sensor_id) for sensor_id in self.sensor_ids)
        if not sensor_ids or any(not sensor_id.strip() for sensor_id in sensor_ids):
            raise ValueError("at least one non-empty sensor identifier is required")
        if len(sensor_ids) != len(set(sensor_ids)):
            raise ValueError("holder profile sensor identifiers must be unique")
        object.__setattr__(self, "sensor_ids", sensor_ids)

    def centre_scale_length(self, observed_length):
        """Legacy local scale or one explicitly measured, frozen common scale."""
        return observed_length if self.reference_edge_length_px is None else np.full_like(
            np.asarray(observed_length, dtype=float), self.reference_edge_length_px)


@dataclass(frozen=True, slots=True)
class HolderEdge:
    """Individually identified visible rear-edge endpoints in image pixels."""

    sensor_id: str
    lower_xy: PointXY
    upper_xy: PointXY
    frame_index: int = 0
    visible: bool = True
    confidence: float = 1.0

    def __post_init__(self) -> None:
        if not self.sensor_id.strip():
            raise ValueError("holder edge sensor identifier is required")
        if self.frame_index < 0:
            raise ValueError("holder edge frame index cannot be negative")
        lower = _finite_point(self.lower_xy, label="lower edge endpoint")
        upper = _finite_point(self.upper_xy, label="upper edge endpoint")
        if np.linalg.norm(np.subtract(upper, lower)) <= 1e-9:
            raise ValueError("holder edge endpoints must be distinct")
        if not np.isfinite(self.confidence) or not 0.0 <= self.confidence <= 1.0:
            raise ValueError("holder edge confidence must be between zero and one")
        object.__setattr__(self, "lower_xy", lower)
        object.__setattr__(self, "upper_xy", upper)

    @property
    def length_px(self) -> float:
        return float(np.linalg.norm(np.subtract(self.upper_xy, self.lower_xy)))

    @property
    def midpoint_xy(self) -> PointXY:
        midpoint = (np.asarray(self.lower_xy) + np.asarray(self.upper_xy)) * 0.5
        return float(midpoint[0]), float(midpoint[1])

    @property
    def endpoints_xy(self) -> FloatArray:
        output = np.asarray((self.lower_xy, self.upper_xy), dtype=np.float64)
        output.setflags(write=False)
        return output


@dataclass(frozen=True, slots=True)
class HolderAnnotation:
    """A human-reviewed set of holder identities on one declared video frame."""

    frame_index: int
    edges: tuple[HolderEdge, ...]
    source_video: str = ""
    timestamp_seconds: float | None = None
    notes: str = ""

    def __post_init__(self) -> None:
        if self.frame_index < 0:
            raise ValueError("annotation frame index cannot be negative")
        edges = tuple(self.edges)
        if not edges:
            raise ValueError("annotation must identify at least one holder edge")
        sensor_ids = tuple(edge.sensor_id for edge in edges)
        if len(sensor_ids) != len(set(sensor_ids)):
            raise ValueError("annotation contains duplicate holder identifiers")
        if self.timestamp_seconds is not None and not np.isfinite(self.timestamp_seconds):
            raise ValueError("annotation timestamp must be finite")
        object.__setattr__(self, "edges", edges)

    @property
    def sensor_ids(self) -> tuple[str, ...]:
        return tuple(edge.sensor_id for edge in self.edges)

    def edge(self, sensor_id: str) -> HolderEdge:
        for edge in self.edges:
            if edge.sensor_id == sensor_id:
                return edge
        raise KeyError(f"holder {sensor_id!r} is absent from this annotation")


@dataclass(frozen=True, slots=True)
class HolderPose:
    """Rear-edge pose and derived sensing centre in the observed image plane."""

    sensor_id: str
    frame_index: int
    lower_xy: PointXY
    upper_xy: PointXY
    center_xy: PointXY
    orientation_rad: float
    edge_length_px: float
    scale_mm_per_px: float
    confidence: float = 1.0
    visible: bool = True

    def __post_init__(self) -> None:
        if not self.sensor_id.strip() or self.frame_index < 0:
            raise ValueError("holder pose needs a sensor identifier and valid frame")
        for attribute in ("lower_xy", "upper_xy", "center_xy"):
            object.__setattr__(self, attribute, _finite_point(getattr(self, attribute), label=attribute))
        if not np.isfinite(self.orientation_rad):
            raise ValueError("holder orientation must be finite")
        if not np.isfinite(self.edge_length_px) or self.edge_length_px <= 0.0:
            raise ValueError("holder edge length must be positive finite pixels")
        if not np.isfinite(self.scale_mm_per_px) or self.scale_mm_per_px <= 0.0:
            raise ValueError("holder local scale must be positive finite mm/px")
        if not np.isfinite(self.confidence) or not 0.0 <= self.confidence <= 1.0:
            raise ValueError("holder pose confidence must be between zero and one")


@dataclass(frozen=True, slots=True, eq=False)
class TrackingResult:
    """One backend's explicit observations, quality, and missingness over time.

    Arrays are immutable.  Invalid holders may contain NaN coordinates but are
    never silently interpolated, motion-predicted, or presented as observations.
    """

    backend_id: str
    sensor_ids: tuple[str, ...]
    frame_indices: IntArray
    timestamps_s: FloatArray
    endpoints_xy: FloatArray
    centers_xy: FloatArray
    orientation_rad: FloatArray
    confidence: FloatArray
    valid: BoolArray
    profile: HolderGeometryProfile
    forward_backward_error_px: FloatArray | None = None
    support_point_count: IntArray | None = None
    edge_length_ratio: FloatArray | None = None
    endpoint_observed: BoolArray | None = None
    observation_source: NDArray[np.str_] | None = None
    smoothed_endpoints_xy: FloatArray | None = None
    smoothed_centers_xy: FloatArray | None = None
    smoothed_orientation_rad: FloatArray | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.backend_id.strip():
            raise ValueError("tracking backend identifier is required")
        sensor_ids = tuple(self.sensor_ids)
        if not sensor_ids or len(sensor_ids) != len(set(sensor_ids)):
            raise ValueError("tracking requires unique holder identifiers")
        if not set(sensor_ids).issubset(self.profile.sensor_ids):
            raise ValueError("tracking holders must be declared in their geometry profile")

        indices = _readonly_array(self.frame_indices, dtype=np.int64, ndim=1, label="frame indices")
        timestamps = _readonly_array(self.timestamps_s, dtype=np.float64, ndim=1, label="timestamps")
        endpoint_array = _readonly_array(self.endpoints_xy, dtype=np.float64, ndim=4, label="endpoints")
        centers = _readonly_array(self.centers_xy, dtype=np.float64, ndim=3, label="centres")
        angles = _readonly_array(self.orientation_rad, dtype=np.float64, ndim=2, label="orientation")
        confidence = _readonly_array(self.confidence, dtype=np.float64, ndim=2, label="confidence")
        validity = _readonly_array(self.valid, dtype=np.bool_, ndim=2, label="validity")

        if not len(indices):
            raise ValueError("tracking result must include at least one video frame")
        if np.any(indices < 0) or (len(indices) > 1 and np.any(np.diff(indices) <= 0)):
            raise ValueError("tracking frame indices must be non-negative and strictly increasing")
        if timestamps.shape != indices.shape or not np.isfinite(timestamps).all():
            raise ValueError("tracking timestamps must be finite and match frame indices")
        if len(timestamps) > 1 and np.any(np.diff(timestamps) <= 0):
            raise ValueError(
                "tracking timestamps cannot run backward or repeat; "
                "presentation timestamps must be strictly increasing"
            )

        expected = (len(indices), len(sensor_ids))
        if endpoint_array.shape != (*expected, 2, 2):
            raise ValueError(f"tracking endpoints must have shape {(*expected, 2, 2)}")
        if centers.shape != (*expected, 2):
            raise ValueError(f"tracking centres must have shape {(*expected, 2)}")
        for label, array in (("orientation", angles), ("confidence", confidence), ("validity", validity)):
            if array.shape != expected:
                raise ValueError(f"tracking {label} must have shape {expected}")
        if not np.isfinite(confidence).all() or np.any((confidence < 0.0) | (confidence > 1.0)):
            raise ValueError("tracking confidence must be finite and between zero and one")
        if not np.isfinite(endpoint_array[validity]).all():
            raise ValueError("valid holder endpoint observations must be finite")
        if not np.isfinite(centers[validity]).all() or not np.isfinite(angles[validity]).all():
            raise ValueError("valid holder poses must have finite centres and orientations")
        if np.any(validity):
            edge_vector = endpoint_array[..., 1, :] - endpoint_array[..., 0, :]
            edge_length = np.linalg.norm(edge_vector, axis=2)
            if np.any(edge_length[validity] <= 1e-9):
                raise ValueError("valid tracked holder edge endpoints must be distinct")
            tangent = np.divide(
                edge_vector,
                edge_length[..., None],
                out=np.full_like(edge_vector, np.nan),
                where=edge_length[..., None] > 1e-9,
            )
            left_normal = np.stack((-tangent[..., 1], tangent[..., 0]), axis=2)
            scale_length = self.profile.centre_scale_length(edge_length)[..., None]
            expected_centers = np.mean(endpoint_array, axis=2) + scale_length / (
                self.profile.edge_height_mm
            ) * (
                self.profile.center_offset_parallel_mm * tangent
                + self.profile.facing_sign * self.profile.center_offset_normal_mm * left_normal
            )
            if not np.allclose(centers[validity], expected_centers[validity], rtol=0.0, atol=1e-7):
                raise ValueError("tracked sensing centres must be derived from their declared rigid edges")
            expected_angles = np.arctan2(edge_vector[..., 1], edge_vector[..., 0])
            angle_residual = np.arctan2(
                np.sin(angles - expected_angles),
                np.cos(angles - expected_angles),
            )
            if np.any(np.abs(angle_residual[validity]) > 1e-9):
                raise ValueError("tracked holder orientations must match their declared rear-edge endpoints")

        object.__setattr__(self, "sensor_ids", sensor_ids)
        for attribute, array in (
            ("frame_indices", indices),
            ("timestamps_s", timestamps),
            ("endpoints_xy", endpoint_array),
            ("centers_xy", centers),
            ("orientation_rad", angles),
            ("confidence", confidence),
            ("valid", validity),
        ):
            object.__setattr__(self, attribute, array)
        for attribute, dtype in (
            ("forward_backward_error_px", np.float64),
            ("support_point_count", np.int64),
            ("edge_length_ratio", np.float64),
        ):
            value = getattr(self, attribute)
            if value is None:
                continue
            array = _readonly_array(value, dtype=dtype, ndim=2, label=attribute)
            if array.shape != expected:
                raise ValueError(f"{attribute} must have shape {expected}")
            object.__setattr__(self, attribute, array)
        if self.endpoint_observed is not None:
            endpoint_observed = _readonly_array(
                self.endpoint_observed, dtype=np.bool_, ndim=3, label="endpoint_observed"
            )
            if endpoint_observed.shape != (*expected, 2):
                raise ValueError(f"endpoint_observed must have shape {(*expected, 2)}")
            if np.any(endpoint_observed[~validity]):
                raise ValueError("an invalid holder cannot contain an observed rear-edge endpoint")
            # A rigid holder may remain image-observable from several spatially
            # distributed patch features even when neither exact annotated
            # endpoint is a consensus inlier.  The derived endpoints stay
            # explicitly false here; validity means observed holder pose, not
            # direct optical observation of both geometry-defining endpoints.
            object.__setattr__(self, "endpoint_observed", endpoint_observed)
        if self.observation_source is not None:
            observation_source = _readonly_array(
                self.observation_source,
                dtype=np.str_,
                ndim=2,
                label="observation_source",
            )
            if observation_source.shape != expected:
                raise ValueError(f"observation_source must have shape {expected}")
            stripped = np.char.strip(observation_source)
            if np.any(stripped[validity] == "") or np.any(
                stripped[validity] == "missing"
            ):
                raise ValueError("valid holder frames require an explicit observation source")
            if np.any(stripped[~validity] != "missing"):
                raise ValueError("invalid holder frames must have observation source 'missing'")
            object.__setattr__(self, "observation_source", observation_source)

        smoothed_values = (
            self.smoothed_endpoints_xy,
            self.smoothed_centers_xy,
            self.smoothed_orientation_rad,
        )
        if any(value is None for value in smoothed_values) and not all(
            value is None for value in smoothed_values
        ):
            raise ValueError(
                "temporally smoothed endpoints, centres and orientations must be supplied together"
            )
        if all(value is not None for value in smoothed_values):
            smoothed_endpoints = _readonly_array(
                self.smoothed_endpoints_xy,
                dtype=np.float64,
                ndim=4,
                label="smoothed endpoints",
            )
            smoothed_centers = _readonly_array(
                self.smoothed_centers_xy,
                dtype=np.float64,
                ndim=3,
                label="smoothed centres",
            )
            smoothed_angles = _readonly_array(
                self.smoothed_orientation_rad,
                dtype=np.float64,
                ndim=2,
                label="smoothed orientation",
            )
            if smoothed_endpoints.shape != endpoint_array.shape:
                raise ValueError("smoothed endpoints must match raw endpoint shape")
            if smoothed_centers.shape != centers.shape:
                raise ValueError("smoothed centres must match raw centre shape")
            if smoothed_angles.shape != angles.shape:
                raise ValueError("smoothed orientation must match raw orientation shape")
            if not np.isfinite(smoothed_endpoints[validity]).all():
                raise ValueError("smoothed valid holder endpoints must be finite")
            if not np.isfinite(smoothed_centers[validity]).all() or not np.isfinite(
                smoothed_angles[validity]
            ).all():
                raise ValueError("smoothed valid holder poses must be finite")
            if (
                np.isfinite(smoothed_endpoints[~validity]).any()
                or np.isfinite(smoothed_centers[~validity]).any()
                or np.isfinite(smoothed_angles[~validity]).any()
            ):
                raise ValueError("temporal smoothing must preserve invalid holder frames as missing")

            smooth_vector = smoothed_endpoints[..., 1, :] - smoothed_endpoints[..., 0, :]
            smooth_length = np.linalg.norm(smooth_vector, axis=2)
            if np.any(smooth_length[validity] <= 1e-9):
                raise ValueError("smoothed valid holder edge endpoints must be distinct")
            smooth_tangent = np.divide(
                smooth_vector,
                smooth_length[..., None],
                out=np.full_like(smooth_vector, np.nan),
                where=smooth_length[..., None] > 1e-9,
            )
            smooth_left_normal = np.stack(
                (-smooth_tangent[..., 1], smooth_tangent[..., 0]), axis=2
            )
            scale_length = self.profile.centre_scale_length(smooth_length)[..., None]
            expected_smooth_centers = np.mean(smoothed_endpoints, axis=2) + (
                scale_length / self.profile.edge_height_mm
            ) * (
                self.profile.center_offset_parallel_mm * smooth_tangent
                + self.profile.facing_sign
                * self.profile.center_offset_normal_mm
                * smooth_left_normal
            )
            if not np.allclose(
                smoothed_centers[validity],
                expected_smooth_centers[validity],
                rtol=0.0,
                atol=1e-7,
            ):
                raise ValueError(
                    "smoothed sensing centres must be derived from their smoothed rigid edges"
                )
            expected_smooth_angles = np.arctan2(smooth_vector[..., 1], smooth_vector[..., 0])
            smooth_angle_residual = np.arctan2(
                np.sin(smoothed_angles - expected_smooth_angles),
                np.cos(smoothed_angles - expected_smooth_angles),
            )
            if np.any(np.abs(smooth_angle_residual[validity]) > 1e-9):
                raise ValueError(
                    "smoothed holder orientations must match their smoothed rear-edge endpoints"
                )
            object.__setattr__(self, "smoothed_endpoints_xy", smoothed_endpoints)
            object.__setattr__(self, "smoothed_centers_xy", smoothed_centers)
            object.__setattr__(self, "smoothed_orientation_rad", smoothed_angles)
        object.__setattr__(self, "metadata", _frozen_metadata(self.metadata))

    @property
    def frame_count(self) -> int:
        return len(self.frame_indices)

    @property
    def holder_count(self) -> int:
        return len(self.sensor_ids)

    def sensor_index(self, sensor_id: str) -> int:
        try:
            return self.sensor_ids.index(sensor_id)
        except ValueError as exc:
            raise KeyError(f"holder {sensor_id!r} was not tracked") from exc

    @property
    def has_temporal_smoothing(self) -> bool:
        return self.smoothed_endpoints_xy is not None

    def temporally_smoothed_view(self) -> TrackingResult:
        """Return a derived analysis view without mutating or hiding raw observations."""

        if not self.has_temporal_smoothing:
            raise ValueError("tracking result does not contain a temporal-smoothing representation")
        metadata = dict(self.metadata)
        metadata["selected_representation"] = "temporally_smoothed_derived"
        metadata["raw_observations_preserved_in_source_result"] = True
        derived_source = np.where(
            self.valid,
            "temporally_smoothed_derived",
            "missing",
        )
        return TrackingResult(
            backend_id=self.backend_id,
            sensor_ids=self.sensor_ids,
            frame_indices=self.frame_indices,
            timestamps_s=self.timestamps_s,
            endpoints_xy=self.smoothed_endpoints_xy,
            centers_xy=self.smoothed_centers_xy,
            orientation_rad=self.smoothed_orientation_rad,
            confidence=self.confidence,
            valid=self.valid,
            profile=self.profile,
            forward_backward_error_px=self.forward_backward_error_px,
            support_point_count=self.support_point_count,
            edge_length_ratio=self.edge_length_ratio,
            endpoint_observed=(
                np.zeros_like(self.endpoint_observed, dtype=np.bool_)
                if self.endpoint_observed is not None
                else None
            ),
            observation_source=derived_source,
            metadata=metadata,
        )

    def edges_at(self, sample_index: int, *, include_invalid: bool = False) -> tuple[HolderEdge, ...]:
        edges: list[HolderEdge] = []
        for holder_index, sensor_id in enumerate(self.sensor_ids):
            if not self.valid[sample_index, holder_index]:
                if include_invalid:
                    # Invalid observations cannot be represented as invented edges.
                    continue
                continue
            endpoints = self.endpoints_xy[sample_index, holder_index]
            edges.append(
                HolderEdge(
                    sensor_id=sensor_id,
                    lower_xy=tuple(endpoints[0]),
                    upper_xy=tuple(endpoints[1]),
                    frame_index=int(self.frame_indices[sample_index]),
                    confidence=float(self.confidence[sample_index, holder_index]),
                )
            )
        return tuple(edges)


def splice_tracking_results(
    previous: TrackingResult,
    corrected: TrackingResult,
    *,
    correction_frame_index: int,
    correction_metadata: Mapping[str, Any] | None = None,
) -> TrackingResult:
    """Join a human-corrected retrack without hiding losses or changing identity.

    Every old sample strictly before the manually reviewed correction frame is
    preserved, including invalid samples and NaN visibility gaps.  The corrected
    result replaces that frame and all later samples.  A stale prior suffix after
    the corrected segment is *discarded*: claiming it follows the newly mapped
    identity would silently bridge an unreviewed discontinuity.
    """

    if not isinstance(previous, TrackingResult) or not isinstance(corrected, TrackingResult):
        raise TypeError("segment splicing requires immutable tracking results")
    if previous.backend_id != corrected.backend_id:
        raise ValueError("corrected tracking backend differs from the original trajectory")
    if previous.sensor_ids != corrected.sensor_ids:
        raise ValueError("corrected tracking holder identities/order differ from the original")
    if previous.profile != corrected.profile:
        raise ValueError("corrected holder geometry profile differs from the original trajectory")
    correction = int(correction_frame_index)
    if correction < 0:
        raise ValueError("manual correction frame index cannot be negative")
    if int(corrected.frame_indices[0]) != correction:
        raise ValueError("corrected tracking must begin at its explicitly reviewed correction frame")
    if correction < int(previous.frame_indices[0]):
        raise ValueError("manual correction cannot precede the original observed trajectory")

    existing_indices = previous.frame_indices
    corrected_indices = corrected.frame_indices
    shared, previous_overlap, corrected_overlap = np.intersect1d(
        existing_indices,
        corrected_indices,
        assume_unique=True,
        return_indices=True,
    )
    if shared.size and not np.allclose(
        previous.timestamps_s[previous_overlap],
        corrected.timestamps_s[corrected_overlap],
        rtol=0.0,
        atol=1e-9,
    ):
        raise ValueError("corrected segment presentation timestamps differ from the original video")
    prefix = existing_indices < correction
    preserved = int(np.count_nonzero(prefix))

    def join(name: str) -> np.ndarray:
        old = getattr(previous, name)
        new = getattr(corrected, name)
        return np.concatenate((old[prefix], new), axis=0)

    optional: dict[str, np.ndarray | None] = {}
    for name in (
        "forward_backward_error_px",
        "support_point_count",
        "edge_length_ratio",
        "endpoint_observed",
        "observation_source",
        "smoothed_endpoints_xy",
        "smoothed_centers_xy",
        "smoothed_orientation_rad",
    ):
        old = getattr(previous, name)
        new = getattr(corrected, name)
        if (old is None) != (new is None):
            raise ValueError(f"corrected tracking segment has incompatible {name} observability evidence")
        optional[name] = None if old is None else np.concatenate((old[prefix], new), axis=0)

    metadata = dict(corrected.metadata)
    combined_validity = join("valid")
    combined_endpoint_observation = optional["endpoint_observed"]
    if combined_endpoint_observation is not None:
        endpoint_support = dict(metadata.get("endpoint_observation", {}))
        endpoint_counts = np.sum(combined_endpoint_observation, axis=2)
        fully_observed = combined_validity & (endpoint_counts == 2)
        partially_inferred = combined_validity & (endpoint_counts == 1)
        support_only = combined_validity & (endpoint_counts == 0)
        endpoint_support["fully_observed_edge_frames_per_sensor"] = {
            sensor_id: int(np.count_nonzero(fully_observed[:, holder_index]))
            for holder_index, sensor_id in enumerate(previous.sensor_ids)
        }
        endpoint_support["partially_inferred_edge_frames_per_sensor"] = {
            sensor_id: int(np.count_nonzero(partially_inferred[:, holder_index]))
            for holder_index, sensor_id in enumerate(previous.sensor_ids)
        }
        endpoint_support["support_only_edge_frames_per_sensor"] = {
            sensor_id: int(np.count_nonzero(support_only[:, holder_index]))
            for holder_index, sensor_id in enumerate(previous.sensor_ids)
        }
        metadata["endpoint_observation"] = endpoint_support
    previous_losses = tuple(
        item
        for item in previous.metadata.get("holder_losses", ())
        if int(item.get("frame_index", correction)) < correction
    )
    corrected_losses = tuple(corrected.metadata.get("holder_losses", ()))
    metadata["holder_losses"] = previous_losses + corrected_losses
    retained_splices = tuple(previous.metadata.get("manual_correction_segments", ()))
    replaced_mask = existing_indices >= correction
    discarded_suffix = int(np.count_nonzero(existing_indices > corrected_indices[-1]))
    record: dict[str, Any] = {
        "correction_frame_index": correction,
        "correction_timestamp_s": float(corrected.timestamps_s[0]),
        "preserved_prefix_frame_count": preserved,
        "previous_replaced_frame_count": int(np.count_nonzero(replaced_mask)),
        "corrected_segment_frame_count": corrected.frame_count,
        "discarded_previous_suffix_frame_count": discarded_suffix,
        "manual_review_required": True,
        "hidden_gap_filling_applied": False,
        "identity_reassignment_applied": False,
    }
    if correction_metadata is not None:
        record["investigator_correction"] = dict(correction_metadata)
    metadata["manual_correction_segments"] = retained_splices + (record,)
    metadata["missing_holder_policy"] = (
        "explicit NaN and validity mask preserved across manually corrected tracking segments"
    )
    return TrackingResult(
        backend_id=previous.backend_id,
        sensor_ids=previous.sensor_ids,
        frame_indices=join("frame_indices"),
        timestamps_s=join("timestamps_s"),
        endpoints_xy=join("endpoints_xy"),
        centers_xy=join("centers_xy"),
        orientation_rad=join("orientation_rad"),
        confidence=join("confidence"),
        valid=combined_validity,
        profile=previous.profile,
        forward_backward_error_px=optional["forward_backward_error_px"],
        support_point_count=optional["support_point_count"],
        edge_length_ratio=optional["edge_length_ratio"],
        endpoint_observed=optional["endpoint_observed"],
        observation_source=optional["observation_source"],
        smoothed_endpoints_xy=optional["smoothed_endpoints_xy"],
        smoothed_centers_xy=optional["smoothed_centers_xy"],
        smoothed_orientation_rad=optional["smoothed_orientation_rad"],
        metadata=metadata,
    )


__all__ = [
    "DEFAULT_SENSOR_IDS",
    "HolderAnnotation",
    "HolderEdge",
    "HolderGeometryProfile",
    "HolderPose",
    "PointXY",
    "TrackingResult",
    "splice_tracking_results",
]
