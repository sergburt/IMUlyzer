"""Immutable, typed data structures shared by the headless scientific core.

The models deliberately distinguish measured IMU signals, calibrated orientation,
and model-derived external sensor-curve coordinates.  None of the curve models
represent vertebral anatomy without a separately validated skin-to-bone model.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
from numpy.typing import NDArray

from cervical_imu_lab.calibration_thresholds import CalibrationThresholds

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]


def readonly_float_array(value: Any, *, ndim: int | None = None) -> FloatArray:
    array = np.asarray(value, dtype=np.float64).copy()
    if ndim is not None and array.ndim != ndim:
        raise ValueError(f"expected {ndim} dimensions, got {array.ndim}")
    if not np.isfinite(array).all():
        raise ValueError("array contains non-finite values")
    array.setflags(write=False)
    return array


def readonly_bool_array(value: Any, *, ndim: int | None = None) -> BoolArray:
    array = np.asarray(value, dtype=np.bool_).copy()
    if ndim is not None and array.ndim != ndim:
        raise ValueError(f"expected {ndim} dimensions, got {array.ndim}")
    array.setflags(write=False)
    return array


def frozen_mapping(value: Mapping[str, Any] | None = None) -> Mapping[str, Any]:
    return MappingProxyType(
        {str(key): _freeze_value(item) for key, item in (value or {}).items()}
    )


def _freeze_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType(
            {str(key): _freeze_value(item) for key, item in value.items()}
        )
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_value(item) for item in value)
    if isinstance(value, set):
        return frozenset(_freeze_value(item) for item in value)
    if isinstance(value, np.ndarray):
        array = value.copy()
        array.setflags(write=False)
        return array
    return value


class ChannelKind(StrEnum):
    ACCELEROMETER = "accelerometer"
    GYROSCOPE = "gyroscope"
    EMG = "emg"
    UNKNOWN = "unknown"


class Severity(StrEnum):
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"


@dataclass(frozen=True, slots=True)
class ChannelMetadata:
    label: str
    sensor_id: str
    kind: ChannelKind
    axis: str | None
    sampling_hz: float
    declared_points: int
    start_s: float
    unit: str
    domain_unit: str = "s"

    def __post_init__(self) -> None:
        if not self.label or not self.sensor_id:
            raise ValueError("channel label and sensor_id are required")
        if self.axis is not None and self.axis not in {"X", "Y", "Z"}:
            raise ValueError(f"unsupported axis: {self.axis}")
        if self.sampling_hz <= 0 or self.declared_points <= 0:
            raise ValueError("sampling_hz and declared_points must be positive")


@dataclass(frozen=True, slots=True, eq=False)
class SignalSeries:
    metadata: ChannelMetadata
    time_s: FloatArray
    values: FloatArray
    valid_mask: BoolArray

    def __post_init__(self) -> None:
        time_s = readonly_float_array(self.time_s, ndim=1)
        values = np.asarray(self.values, dtype=np.float64).copy()
        if values.ndim != 1:
            raise ValueError("signal values must be one-dimensional")
        valid = readonly_bool_array(self.valid_mask, ndim=1)
        if len(time_s) != len(values) or len(time_s) != len(valid):
            raise ValueError("time, value, and validity arrays must have equal length")
        if len(time_s) > self.metadata.declared_points:
            raise ValueError("series exceeds metadata-declared sample count")
        if len(time_s) > 1 and np.any(np.diff(time_s) <= 0):
            raise ValueError("signal timestamps must be strictly increasing")
        valid_values = values[valid]
        if not np.isfinite(valid_values).all():
            raise ValueError("valid signal samples must be finite")
        values.setflags(write=False)
        object.__setattr__(self, "time_s", time_s)
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "valid_mask", valid)


@dataclass(frozen=True, slots=True)
class TrialRecording:
    source_path: str
    source_sha256: str
    metadata_lines: tuple[str, ...]
    channels: tuple[SignalSeries, ...]

    def __post_init__(self) -> None:
        if not self.channels:
            raise ValueError("trial contains no channels")
        labels = [series.metadata.label for series in self.channels]
        if len(labels) != len(set(labels)):
            raise ValueError("trial contains duplicate channel labels")

    @property
    def sensor_ids(self) -> tuple[str, ...]:
        ids = {
            series.metadata.sensor_id
            for series in self.channels
            if series.metadata.kind in {ChannelKind.ACCELEROMETER, ChannelKind.GYROSCOPE}
        }
        return tuple(sorted(ids, key=_natural_sensor_key))

    def series(
        self, sensor_id: str, kind: ChannelKind, axis: str | None = None
    ) -> SignalSeries:
        matches = [
            item
            for item in self.channels
            if item.metadata.sensor_id == sensor_id
            and item.metadata.kind == kind
            and item.metadata.axis == axis
        ]
        if len(matches) != 1:
            raise KeyError(f"expected one channel for {sensor_id} {kind.value} {axis}, found {len(matches)}")
        return matches[0]


@dataclass(frozen=True, slots=True)
class SensorCoordinate:
    sensor_number: int
    sensor_id: str
    vertebrae_placement: str
    x_mm: float
    y_mm: float
    description: str = ""

    def __post_init__(self) -> None:
        if self.sensor_number <= 0 or not self.sensor_id:
            raise ValueError("sensor number and identifier are required")
        if not np.isfinite([self.x_mm, self.y_mm]).all():
            raise ValueError("sensor coordinates must be finite")


@dataclass(frozen=True, slots=True)
class SensorGeometry:
    coordinates: tuple[SensorCoordinate, ...]
    base_sensor_id: str
    source_path: str = ""
    source_sha256: str = ""
    units: str = "mm"

    def __post_init__(self) -> None:
        if len(self.coordinates) < 2:
            raise ValueError("at least two sensor coordinates are required")
        ids = [item.sensor_id for item in self.coordinates]
        numbers = [item.sensor_number for item in self.coordinates]
        if len(ids) != len(set(ids)) or len(numbers) != len(set(numbers)):
            raise ValueError("sensor identifiers and numbers must be unique")
        if self.base_sensor_id not in ids:
            raise ValueError("base sensor is absent from geometry")
        if ids.index(self.base_sensor_id) not in {0, len(ids) - 1}:
            raise ValueError("base sensor must be an endpoint of the open curve")
        points = np.asarray([(item.x_mm, item.y_mm) for item in self.coordinates])
        if np.any(np.linalg.norm(np.diff(points, axis=0), axis=1) <= 0):
            raise ValueError("adjacent sensor coordinates must be distinct")
        if self.units != "mm":
            raise ValueError("internal geometry units must be millimetres")

    @property
    def sensor_ids(self) -> tuple[str, ...]:
        return tuple(item.sensor_id for item in self.coordinates)

    def base_to_tip(self) -> tuple[SensorCoordinate, ...]:
        if self.coordinates[0].sensor_id == self.base_sensor_id:
            return self.coordinates
        return tuple(reversed(self.coordinates))


@dataclass(frozen=True, slots=True, eq=False)
class AlignedImuData:
    time_s: FloatArray
    sensor_ids: tuple[str, ...]
    acceleration_m_s2: FloatArray
    angular_velocity_rad_s: FloatArray
    valid_mask: BoolArray
    diagnostics: Mapping[str, Any] = field(default_factory=frozen_mapping)

    def __post_init__(self) -> None:
        time_s = readonly_float_array(self.time_s, ndim=1)
        acceleration = readonly_float_array(self.acceleration_m_s2, ndim=3)
        angular_velocity = readonly_float_array(self.angular_velocity_rad_s, ndim=3)
        valid = readonly_bool_array(self.valid_mask, ndim=2)
        expected = (len(time_s), len(self.sensor_ids), 3)
        if acceleration.shape != expected or angular_velocity.shape != expected:
            raise ValueError(f"IMU arrays must have shape {expected}")
        if valid.shape != expected[:2]:
            raise ValueError(f"validity mask must have shape {expected[:2]}")
        if len(time_s) < 2 or np.any(np.diff(time_s) <= 0):
            raise ValueError("aligned time must be strictly increasing")
        object.__setattr__(self, "time_s", time_s)
        object.__setattr__(self, "acceleration_m_s2", acceleration)
        object.__setattr__(self, "angular_velocity_rad_s", angular_velocity)
        object.__setattr__(self, "valid_mask", valid)
        object.__setattr__(self, "diagnostics", frozen_mapping(self.diagnostics))

    @property
    def sampling_hz(self) -> float:
        return float(1.0 / np.median(np.diff(self.time_s)))


@dataclass(frozen=True, slots=True)
class QCFlag:
    code: str
    severity: Severity
    message: str
    sensor_id: str | None = None
    value: float | None = None
    limit: float | None = None


@dataclass(frozen=True, slots=True)
class QCReport:
    accepted: bool
    flags: tuple[QCFlag, ...]
    metrics: Mapping[str, Any]

    def __post_init__(self) -> None:
        object.__setattr__(self, "metrics", frozen_mapping(self.metrics))


@dataclass(frozen=True, slots=True, eq=False)
class CalibrationResult:
    sensor_ids: tuple[str, ...]
    static_start_index: int
    static_stop_index: int
    gyro_bias_rad_s: FloatArray
    gyro_noise_std_rad_s: FloatArray
    initial_quaternion_wxyz: FloatArray
    tilt_noise_std_rad: FloatArray
    diagnostics: Mapping[str, Any] = field(default_factory=frozen_mapping)

    def __post_init__(self) -> None:
        sensor_count = len(self.sensor_ids)
        gyro_bias = readonly_float_array(self.gyro_bias_rad_s, ndim=2)
        gyro_noise = readonly_float_array(self.gyro_noise_std_rad_s, ndim=2)
        initial_q = readonly_float_array(self.initial_quaternion_wxyz, ndim=2)
        tilt_noise = readonly_float_array(self.tilt_noise_std_rad, ndim=1)
        if gyro_bias.shape != (sensor_count, 3) or gyro_noise.shape != (sensor_count, 3):
            raise ValueError("gyro calibration arrays must be sensor_count x 3")
        if initial_q.shape != (sensor_count, 4) or tilt_noise.shape != (sensor_count,):
            raise ValueError("invalid initial-orientation calibration shape")
        if self.static_start_index < 0 or self.static_stop_index <= self.static_start_index:
            raise ValueError("invalid static calibration interval")
        object.__setattr__(self, "gyro_bias_rad_s", gyro_bias)
        object.__setattr__(self, "gyro_noise_std_rad_s", gyro_noise)
        object.__setattr__(self, "initial_quaternion_wxyz", initial_q)
        object.__setattr__(self, "tilt_noise_std_rad", tilt_noise)
        object.__setattr__(self, "diagnostics", frozen_mapping(self.diagnostics))


@dataclass(frozen=True, slots=True, eq=False)
class SagittalCalibration:
    sensor_ids: tuple[str, ...]
    axes_sensor_frame: FloatArray
    explained_variance: FloatArray
    nominal_axis: str
    diagnostics: Mapping[str, Any] = field(default_factory=frozen_mapping)

    def __post_init__(self) -> None:
        axes = readonly_float_array(self.axes_sensor_frame, ndim=2)
        explained = readonly_float_array(self.explained_variance, ndim=1)
        if axes.shape != (len(self.sensor_ids), 3) or explained.shape != (len(self.sensor_ids),):
            raise ValueError("invalid sagittal-axis calibration shape")
        norms = np.linalg.norm(axes, axis=1)
        if not np.allclose(norms, 1.0, atol=1e-6):
            raise ValueError("sagittal axes must be unit vectors")
        object.__setattr__(self, "axes_sensor_frame", axes)
        object.__setattr__(self, "explained_variance", explained)
        object.__setattr__(self, "diagnostics", frozen_mapping(self.diagnostics))


@dataclass(frozen=True, slots=True, eq=False)
class OrientationEstimate:
    time_s: FloatArray
    sensor_ids: tuple[str, ...]
    quaternion_wxyz: FloatArray
    orientation_std_rad: FloatArray
    method: str
    valid_mask: BoolArray | None = None
    diagnostics: Mapping[str, Any] = field(default_factory=frozen_mapping)

    def __post_init__(self) -> None:
        time_s = readonly_float_array(self.time_s, ndim=1)
        quaternions = readonly_float_array(self.quaternion_wxyz, ndim=3)
        std = readonly_float_array(self.orientation_std_rad, ndim=3)
        expected_q = (len(time_s), len(self.sensor_ids), 4)
        expected_std = (len(time_s), len(self.sensor_ids), 3)
        if quaternions.shape != expected_q or std.shape != expected_std:
            raise ValueError("invalid orientation estimate shape")
        if self.valid_mask is None:
            valid = readonly_bool_array(np.ones(expected_q[:2], dtype=np.bool_), ndim=2)
        else:
            valid = readonly_bool_array(self.valid_mask, ndim=2)
            if valid.shape != expected_q[:2]:
                raise ValueError("orientation validity mask must have shape (time, sensor)")
        norms = np.linalg.norm(quaternions, axis=2)
        if not np.allclose(norms, 1.0, atol=1e-5):
            raise ValueError("orientation quaternions must be normalized")
        object.__setattr__(self, "time_s", time_s)
        object.__setattr__(self, "quaternion_wxyz", quaternions)
        object.__setattr__(self, "orientation_std_rad", std)
        object.__setattr__(self, "valid_mask", valid)
        object.__setattr__(self, "diagnostics", frozen_mapping(self.diagnostics))


@dataclass(frozen=True, slots=True, eq=False)
class CurveEstimate:
    time_s: FloatArray
    sensor_ids: tuple[str, ...]
    points_mm: FloatArray
    tangent_rad: FloatArray
    curvature_rad_per_mm: FloatArray
    position_std_mm: FloatArray
    method: str
    base_sensor_id: str
    assumptions: tuple[str, ...]
    diagnostics: Mapping[str, Any] = field(default_factory=frozen_mapping)

    def __post_init__(self) -> None:
        time_s = readonly_float_array(self.time_s, ndim=1)
        points = readonly_float_array(self.points_mm, ndim=3)
        tangent = readonly_float_array(self.tangent_rad, ndim=2)
        curvature = readonly_float_array(self.curvature_rad_per_mm, ndim=2)
        position_std = readonly_float_array(self.position_std_mm, ndim=3)
        expected_2d = (len(time_s), len(self.sensor_ids))
        if points.shape != (*expected_2d, 2) or position_std.shape != points.shape:
            raise ValueError("curve point arrays must be time x sensor x 2")
        if tangent.shape != expected_2d or curvature.shape != expected_2d:
            raise ValueError("curve tangent arrays must be time x sensor")
        if not self.sensor_ids or self.sensor_ids[0] != self.base_sensor_id:
            raise ValueError("curve sensor order must begin at the base")
        object.__setattr__(self, "time_s", time_s)
        object.__setattr__(self, "points_mm", points)
        object.__setattr__(self, "tangent_rad", tangent)
        object.__setattr__(self, "curvature_rad_per_mm", curvature)
        object.__setattr__(self, "position_std_mm", position_std)
        object.__setattr__(self, "diagnostics", frozen_mapping(self.diagnostics))


@dataclass(frozen=True, slots=True)
class DifferenceMetrics:
    comparison_label: str
    position_rmse_mm: float
    endpoint_distance_rmse_mm: float
    tangent_rmse_deg: float
    curvature_rmse_rad_per_mm: float
    per_sensor_position_rmse_mm: tuple[float, ...]
    interpretation: str = "between-trial difference; not error without independent ground truth"


@dataclass(frozen=True, slots=True, eq=False)
class RepeatabilitySummary:
    trial_count: int
    sensor_ids: tuple[str, ...]
    median_points_mm: FloatArray
    lower_quartile_points_mm: FloatArray
    upper_quartile_points_mm: FloatArray
    pairwise_position_rmse_mm: tuple[float, ...]
    median_pairwise_rmse_mm: float
    interpretation: str = "repeatability around a sample median; the median is not anatomical truth"

    def __post_init__(self) -> None:
        median = readonly_float_array(self.median_points_mm, ndim=3)
        lower = readonly_float_array(self.lower_quartile_points_mm, ndim=3)
        upper = readonly_float_array(self.upper_quartile_points_mm, ndim=3)
        if median.shape != lower.shape or median.shape != upper.shape:
            raise ValueError("repeatability bands must have equal shapes")
        object.__setattr__(self, "median_points_mm", median)
        object.__setattr__(self, "lower_quartile_points_mm", lower)
        object.__setattr__(self, "upper_quartile_points_mm", upper)


@dataclass(frozen=True, slots=True)
class SensitivitySummary:
    """Small, deterministic perturbation study around one fitted trial.

    Values are RMS point displacements in millimetres.  They describe model
    sensitivity to the declared perturbations, not measurement uncertainty or
    clinical error.
    """

    rms_effect_mm: Mapping[str, float]
    perturbations: Mapping[str, Any]
    interpretation: str = (
        "one-at-a-time local sensitivity; not a confidence interval or anatomical error"
    )

    def __post_init__(self) -> None:
        object.__setattr__(self, "rms_effect_mm", frozen_mapping(self.rms_effect_mm))
        object.__setattr__(self, "perturbations", frozen_mapping(self.perturbations))


@dataclass(frozen=True, slots=True)
class AnalysisConfig:
    orientation_method: str = "auto"
    static_window_s: float = 0.5
    reverse_sensor_assignment: bool = False
    nominal_sagittal_axis: str = "Y"
    spline_smoothing: float = 0.2
    robust_huber_deg: float = 3.0
    compute_uncertainty: bool = True
    uncertainty_stride: int = 1
    base_sensor_id: str | None = None
    reference_frame_mode: str = "base_body_relative"
    curve_reference_sample: str = "start"
    static_window_start_s: float | None = None
    static_window_end_s: float | None = None
    calibration_thresholds: CalibrationThresholds = field(default_factory=CalibrationThresholds)
    tau_acc_s: float | None = None
    curve_reference_time_s: float | None = None
    geometry_source_kind: str = "workbook"

    def __post_init__(self) -> None:
        if not isinstance(self.calibration_thresholds, CalibrationThresholds):
            raise ValueError("Analysis requires validated calibration thresholds")
        if not isinstance(self.reverse_sensor_assignment, bool):
            raise ValueError("reverse_sensor_assignment must be boolean")
        if self.orientation_method not in {"auto", "fallback", "vqf", "offline_vqf", "gyro_only"}:
            raise ValueError("unsupported orientation_method")
        if self.tau_acc_s is not None and (not np.isfinite(self.tau_acc_s) or self.tau_acc_s <= 0):
            raise ValueError("tau_acc_s must be finite and positive")
        if self.static_window_s <= 0 or self.spline_smoothing < 0:
            raise ValueError("invalid analysis tuning parameter")
        if self.nominal_sagittal_axis not in {"X", "Y", "Z"}:
            raise ValueError("nominal sagittal axis must be X, Y, or Z")
        if self.robust_huber_deg <= 0 or self.uncertainty_stride <= 0:
            raise ValueError("robust threshold and uncertainty stride must be positive")
        if self.reference_frame_mode not in {
            "base_body_relative",
            "base_translated_gravity_aligned",
        }:
            raise ValueError("unsupported reference_frame_mode")
        if self.curve_reference_sample not in {"start", "end", "mapped_time"}:
            raise ValueError("curve_reference_sample must be start, end or mapped_time")
        if self.curve_reference_sample == "mapped_time" and (
            self.curve_reference_time_s is None or not np.isfinite(self.curve_reference_time_s)
            or self.curve_reference_time_s < 0
        ):
            raise ValueError("mapped geometry requires a finite trial-relative reference time")
        if (self.static_window_start_s is None) != (self.static_window_end_s is None):
            raise ValueError("static window start and end must be supplied together")
        if (
            self.static_window_start_s is not None
            and self.static_window_end_s is not None
            and self.static_window_end_s <= self.static_window_start_s
        ):
            raise ValueError("static window end must be greater than start")


@dataclass(frozen=True, slots=True)
class RunProvenance:
    run_id: str
    schema_version: str
    software_version: str
    source_hashes: Mapping[str, str]
    configuration_hash: str
    calibration_hash: str
    created_utc: str
    environment: Mapping[str, str]
    scientific_scope: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "source_hashes", frozen_mapping(self.source_hashes))
        object.__setattr__(self, "environment", frozen_mapping(self.environment))


@dataclass(frozen=True, slots=True)
class ProjectSpec:
    name: str
    trial_files: tuple[str, ...]
    geometry_file: str
    base_sensor_id: str | None = None
    analysis_config: AnalysisConfig = field(default_factory=AnalysisConfig)
    notes: str = ""
    schema_version: str = "1.0"

    def resolved(self, project_path: str | Path) -> ProjectSpec:
        root = Path(project_path).resolve().parent
        geometry = Path(self.geometry_file)
        trials = tuple(
            str((root / item).resolve()) if not Path(item).is_absolute() else item
            for item in self.trial_files
        )
        geometry_file = str((root / geometry).resolve()) if not geometry.is_absolute() else str(geometry)
        return ProjectSpec(
            name=self.name,
            trial_files=trials,
            geometry_file=geometry_file,
            base_sensor_id=self.base_sensor_id,
            analysis_config=self.analysis_config,
            notes=self.notes,
            schema_version=self.schema_version,
        )


@dataclass(frozen=True, slots=True)
class TrialAnalysis:
    recording: TrialRecording
    geometry: SensorGeometry
    aligned_imu: AlignedImuData
    qc: QCReport
    calibration: CalibrationResult
    sagittal_calibration: SagittalCalibration
    orientation: OrientationEstimate
    discrete_curve: CurveEstimate
    spline_curve: CurveEstimate
    provenance: RunProvenance
    sensitivity: SensitivitySummary | None = None


def _natural_sensor_key(sensor_id: str) -> tuple[str, int, str]:
    prefix = sensor_id.rstrip("0123456789")
    suffix = sensor_id[len(prefix) :]
    return prefix, int(suffix) if suffix else -1, sensor_id
