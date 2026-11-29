"""Supplementary ICC calculations with an explicit, narrow estimand.

The permanent corpus contains one participant and one unchanged attachment
session.  It therefore cannot estimate participant-level or per-sensor
test-retest ICC.  This module only estimates agreement of the *spatial profile*
across the seven non-anchored sensor locations within each experiment-series
and movement-direction stratum.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.stats import f

from .models import RunResult
from .repeatability_statistics import Movement, TrialEndpointTrajectory, trial_endpoint_trajectories

ICCMetric = Literal[
    "endpoint_local_tangent_change_profile",
    "endpoint_displacement_magnitude_profile",
]

ICC_COEFFICIENT = "ICC(A,1) / ICC(2,1)"
ICC_MODEL = "two-way random-effects"
ICC_TYPE = "single measurement"
ICC_DEFINITION = "absolute agreement"
ICC_CI_METHOD = "95% parametric F interval (McGraw and Wong, 1996)"


@dataclass(frozen=True, slots=True)
class ICCComputation:
    """ANOVA components and interval for one balanced ICC(A,1) matrix."""

    estimate: float
    ci95_lower: float
    ci95_upper: float
    target_mean_square: float
    occasion_mean_square: float
    residual_mean_square: float
    target_count: int
    occasion_count: int


@dataclass(frozen=True, slots=True)
class SpatialProfileICCObservation:
    """One within-series/direction spatial-profile ICC result."""

    series: str
    movement: Movement
    recorded_direction: str
    metric: ICCMetric
    unit: str
    target_sensor_ids: tuple[str, ...]
    target_placements: tuple[str, ...]
    trial_ids: tuple[str, ...]
    values: np.ndarray
    computation: ICCComputation | None
    unavailable_reason: str = ""

    @property
    def estimand(self) -> str:
        quantity = (
            "endpoint local-tangent-change profile"
            if self.metric == "endpoint_local_tangent_change_profile"
            else "endpoint displacement-magnitude profile"
        )
        return (
            f"absolute agreement of one randomly selected repeat trial's {quantity} "
            "across S7/C6 through S1/C0 within this experiment series and direction"
        )


def icc_absolute_agreement_single(
    values: np.ndarray,
    *,
    confidence: float = 0.95,
) -> ICCComputation:
    """Calculate balanced two-way absolute-agreement single-measure ICC.

    Rows are targets and columns are repeated measurement occasions.  The
    estimator is McGraw-Wong ICC(A,1), numerically equivalent to the commonly
    reported Shrout-Fleiss ICC(2,1), with its parametric F confidence interval.
    """

    matrix = np.asarray(values, dtype=float)
    if matrix.ndim != 2:
        raise ValueError("ICC values must be a two-dimensional target-by-occasion matrix")
    target_count, occasion_count = matrix.shape
    if target_count < 2 or occasion_count < 2:
        raise ValueError("ICC requires at least two targets and two measurement occasions")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("ICC values must all be finite")
    if not 0.0 < confidence < 1.0:
        raise ValueError("ICC confidence must lie strictly between zero and one")

    grand_mean = float(np.mean(matrix))
    target_means = np.mean(matrix, axis=1)
    occasion_means = np.mean(matrix, axis=0)
    target_ss = occasion_count * float(np.sum((target_means - grand_mean) ** 2))
    occasion_ss = target_count * float(np.sum((occasion_means - grand_mean) ** 2))
    residuals = matrix - target_means[:, None] - occasion_means[None, :] + grand_mean
    residual_ss = float(np.sum(residuals**2))

    target_ms = target_ss / (target_count - 1)
    occasion_ms = occasion_ss / (occasion_count - 1)
    residual_ms = residual_ss / ((target_count - 1) * (occasion_count - 1))
    denominator = (
        target_ms
        + (occasion_count - 1) * residual_ms
        + occasion_count * (occasion_ms - residual_ms) / target_count
    )
    scale = max(abs(target_ms), abs(occasion_ms), abs(residual_ms), 1.0)
    if abs(denominator) <= np.finfo(float).eps * scale:
        raise ValueError("ICC is undefined because the ANOVA variance denominator is zero")
    estimate = (target_ms - residual_ms) / denominator

    if residual_ms <= np.finfo(float).eps * scale:
        if target_ms > residual_ms and occasion_ms <= np.finfo(float).eps * scale:
            lower = upper = 1.0
        else:
            raise ValueError("ICC confidence interval is undefined for a degenerate residual variance")
    else:
        alpha = 1.0 - confidence
        target_df = target_count - 1
        residual_df = (target_count - 1) * (occasion_count - 1)
        occasion_ratio = occasion_ms / residual_ms
        base = (
            target_count * (1.0 + (occasion_count - 1) * estimate)
            - occasion_count * estimate
        )
        common = occasion_count * estimate * occasion_ratio + base
        numerator_df = residual_df * common**2
        denominator_df = (
            target_df * occasion_count**2 * estimate**2 * occasion_ratio**2 + base**2
        )
        interval_df = numerator_df / denominator_df
        if not np.isfinite(interval_df) or interval_df <= 0.0:
            raise ValueError("ICC confidence interval degrees of freedom are undefined")
        upper_f = f.ppf(1.0 - alpha / 2.0, target_count - 1, interval_df)
        lower_f = f.ppf(1.0 - alpha / 2.0, interval_df, target_count - 1)
        lower = target_count * (target_ms - upper_f * residual_ms) / (
            upper_f
            * (
                occasion_count * occasion_ms
                + (occasion_count * target_count - occasion_count - target_count) * residual_ms
            )
            + target_count * target_ms
        )
        upper = target_count * (lower_f * target_ms - residual_ms) / (
            occasion_count * occasion_ms
            + (occasion_count * target_count - occasion_count - target_count) * residual_ms
            + target_count * lower_f * target_ms
        )

    return ICCComputation(
        estimate=float(estimate),
        ci95_lower=float(lower),
        ci95_upper=float(upper),
        target_mean_square=float(target_ms),
        occasion_mean_square=float(occasion_ms),
        residual_mean_square=float(residual_ms),
        target_count=target_count,
        occasion_count=occasion_count,
    )


def spatial_profile_icc_observations(
    result: RunResult,
) -> tuple[SpatialProfileICCObservation, ...]:
    """Build endpoint spatial-profile ICCs within series/direction strata.

    S8/C7 is removed from both profiles because its displacement is fixed to
    zero by coordinate-frame definition.  Using the same seven targets for the
    angle and displacement panels keeps their estimands directly comparable.
    """

    trajectories = trial_endpoint_trajectories(result)
    groups: dict[
        tuple[str, Movement, tuple[str, ...]],
        list[TrialEndpointTrajectory],
    ] = defaultdict(list)
    for trajectory in trajectories:
        groups[(trajectory.series, trajectory.movement, trajectory.sensor_ids)].append(trajectory)

    anchor_id = str(
        result.diagnostics.get("playback_origin", {}).get(
            "sensor_id",
            trajectories[0].sensor_ids[0] if trajectories else "S8",
        )
    )
    output: list[SpatialProfileICCObservation] = []
    metric_specs: tuple[tuple[ICCMetric, str], ...] = (
        ("endpoint_local_tangent_change_profile", "deg"),
        ("endpoint_displacement_magnitude_profile", "mm"),
    )

    for (series, movement, sensor_ids), group in sorted(groups.items()):
        ordered = sorted(group, key=lambda item: item.trial_id)
        placements = ordered[0].placements
        target_indices = tuple(index for index, sensor_id in enumerate(sensor_ids) if sensor_id != anchor_id)
        if len(target_indices) < 2:
            continue
        target_sensor_ids = tuple(sensor_ids[index] for index in target_indices)
        target_placements = tuple(placements[index] for index in target_indices)
        trial_ids = tuple(item.trial_id for item in ordered)
        direction = ordered[0].recorded_direction

        tangent_columns: list[np.ndarray] = []
        displacement_columns: list[np.ndarray] = []
        for trajectory in ordered:
            if trajectory.sensor_ids != sensor_ids or trajectory.placements != placements:
                raise ValueError("ICC group contains inconsistent sensor metadata")
            raw_tangent = result.arrays.get(
                f"trial_phase_tangent_change_deg::{trajectory.trial_id}"
            )
            if raw_tangent is None:
                raise ValueError(
                    f"{trajectory.trial_id}: endpoint tangent field is required for ICC export"
                )
            tangent = np.asarray(raw_tangent, dtype=float)
            if tangent.ndim != 2 or tangent.shape[1] != len(sensor_ids):
                raise ValueError(
                    f"{trajectory.trial_id}: tangent field does not match ICC sensor targets"
                )
            # Saved phase is E→F, so extension's chronological start is last.
            # End-minus-start is invariant to either initialization convention.
            chronological = tangent[::-1] if movement == "extension" else tangent
            tangent_columns.append(chronological[-1, target_indices] - chronological[0, target_indices])
            displacement_columns.append(
                np.linalg.norm(trajectory.displacement_vectors_mm[target_indices, :2], axis=1)
            )

        matrices: dict[ICCMetric, np.ndarray] = {
            "endpoint_local_tangent_change_profile": np.stack(tangent_columns, axis=1),
            "endpoint_displacement_magnitude_profile": np.stack(
                displacement_columns,
                axis=1,
            ),
        }
        for metric, unit in metric_specs:
            values = matrices[metric]
            try:
                computation = icc_absolute_agreement_single(values)
                reason = ""
            except ValueError as exc:
                computation = None
                reason = f"{series} · {movement} · {metric} · trials {', '.join(trial_ids)}: {exc}"
            output.append(
                SpatialProfileICCObservation(
                    series=series,
                    movement=movement,
                    recorded_direction=direction,
                    metric=metric,
                    unit=unit,
                    target_sensor_ids=target_sensor_ids,
                    target_placements=target_placements,
                    trial_ids=trial_ids,
                    values=values.copy(),
                    computation=computation,
                    unavailable_reason=reason,
                )
            )
    return tuple(output)


__all__ = [
    "ICC_CI_METHOD",
    "ICC_COEFFICIENT",
    "ICC_DEFINITION",
    "ICC_MODEL",
    "ICC_TYPE",
    "ICCComputation",
    "ICCMetric",
    "SpatialProfileICCObservation",
    "icc_absolute_agreement_single",
    "spatial_profile_icc_observations",
]
