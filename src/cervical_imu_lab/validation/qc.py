"""Evidence-preserving quality checks; no plausibility-shaping corrections."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cervical_imu_lab.domain import (
    AlignedImuData,
    QCFlag,
    QCReport,
    SensorGeometry,
)
from cervical_imu_lab.domain.models import Severity
from cervical_imu_lab.io.alignment import STANDARD_GRAVITY_M_S2


@dataclass(frozen=True, slots=True)
class QCConfig:
    minimum_duration_s: float = 1.0
    maximum_invalid_fraction: float = 0.01
    minimum_median_acc_norm_g: float = 0.5
    maximum_median_acc_norm_g: float = 1.5


def assess_imu_quality(
    data: AlignedImuData,
    geometry: SensorGeometry | None = None,
    config: QCConfig | None = None,
) -> QCReport:
    config = config or QCConfig()
    flags: list[QCFlag] = []
    duration = float(data.time_s[-1] - data.time_s[0])
    if duration < config.minimum_duration_s:
        flags.append(
            QCFlag(
                "duration_too_short",
                Severity.ERROR,
                "common live interval is shorter than required",
                value=duration,
                limit=config.minimum_duration_s,
            )
        )
    if geometry is not None:
        geometry_ids = set(geometry.sensor_ids)
        data_ids = set(data.sensor_ids)
        if geometry_ids != data_ids:
            flags.append(
                QCFlag(
                    "sensor_geometry_mismatch",
                    Severity.ERROR,
                    f"data sensors {sorted(data_ids)} do not match geometry {sorted(geometry_ids)}",
                )
            )

    invalid_fraction = 1.0 - np.mean(data.valid_mask, axis=0)
    acc_norm_g = np.linalg.norm(data.acceleration_m_s2, axis=2) / STANDARD_GRAVITY_M_S2
    median_acc_norm = np.median(acc_norm_g, axis=0)
    for index, sensor_id in enumerate(data.sensor_ids):
        if invalid_fraction[index] > config.maximum_invalid_fraction:
            flags.append(
                QCFlag(
                    "internal_invalid_samples",
                    Severity.ERROR,
                    "sensor contains invalid samples inside the common live interval",
                    sensor_id=sensor_id,
                    value=float(invalid_fraction[index]),
                    limit=config.maximum_invalid_fraction,
                )
            )
        if not (
            config.minimum_median_acc_norm_g
            <= median_acc_norm[index]
            <= config.maximum_median_acc_norm_g
        ):
            flags.append(
                QCFlag(
                    "implausible_acceleration_norm",
                    Severity.ERROR,
                    "median acceleration magnitude is outside the broad physical QC interval",
                    sensor_id=sensor_id,
                    value=float(median_acc_norm[index]),
                )
            )

    padding_by_sensor = data.diagnostics.get("padding_by_sensor", {})
    for sensor_id, padding in padding_by_sensor.items():
        if padding.get("leading_samples", 0) or padding.get("trailing_samples", 0):
            flags.append(
                QCFlag(
                    "export_padding_removed",
                    Severity.INFO,
                    "leading/trailing complete six-axis zero padding was excluded",
                    sensor_id=sensor_id,
                )
            )

    accepted = not any(flag.severity == Severity.ERROR for flag in flags)
    return QCReport(
        accepted=accepted,
        flags=tuple(flags),
        metrics={
            "duration_s": duration,
            "sampling_hz": data.sampling_hz,
            "sensor_count": len(data.sensor_ids),
            "sample_count": len(data.time_s),
            "invalid_fraction_by_sensor": dict(zip(data.sensor_ids, invalid_fraction.tolist(), strict=True)),
            "median_acc_norm_g_by_sensor": dict(
                zip(data.sensor_ids, median_acc_norm.tolist(), strict=True)
            ),
        },
    )
