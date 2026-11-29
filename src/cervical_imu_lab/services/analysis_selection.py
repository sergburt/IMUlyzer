"""Versioned, source-bound selection without estimator execution or mutation.

The original run remains the provenance authority. A projected run is only a
renderer input; its stored whole-run metrics are never rebranded cohort metrics.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from hashlib import sha256
from types import MappingProxyType
from typing import Any

import numpy as np

from .models import RunResult

ANALYSIS_SPEC_SCHEMA = "cervical_imu_lab.analysis_selection.v1"
ANALYSIS_FILTER_KEY = "analysis_specification"
LEGACY_STATISTICS_POLICY = "legacy_stage14_v1"


def result_semantic_sha256(result: RunResult) -> str:
    # One digest implementation for original publication and analysis sources.
    from .scientific_identity import _result_sha256

    return _result_sha256(result)


@dataclass(frozen=True, slots=True)
class AnalysisSpecification:
    source_run_id: str
    source_sha256: str
    cohort_trial_ids: tuple[str, ...]
    visible_trial_ids: tuple[str, ...]
    time_basis: str = "normalized_phase"
    statistics_policy: str = LEGACY_STATISTICS_POLICY
    scope: str = "declared_cohort"
    schema: str = ANALYSIS_SPEC_SCHEMA
    estimator_branch_ids: tuple[str, ...] = ()
    video_sources_sha256: str = ""
    figure_style: str = ""

    def __post_init__(self) -> None:
        from .analysis_styles import encode
        object.__setattr__(self, "figure_style", encode(self.figure_style))
        object.__setattr__(self, "cohort_trial_ids", tuple(self.cohort_trial_ids))
        object.__setattr__(self, "visible_trial_ids", tuple(self.visible_trial_ids))
        object.__setattr__(self, "estimator_branch_ids", tuple(self.estimator_branch_ids))
        if len(set(self.estimator_branch_ids)) != len(self.estimator_branch_ids):
            raise ValueError("estimator branch IDs must be unique")
        if self.schema != ANALYSIS_SPEC_SCHEMA:
            raise ValueError("unsupported analysis specification schema")
        if not isinstance(self.video_sources_sha256, str) or (
            self.video_sources_sha256 and (len(self.video_sources_sha256) != 64
            or any(c not in '0123456789abcdef' for c in self.video_sources_sha256))
        ):
            raise ValueError("invalid Video source identity")
        if not self.source_run_id or len(self.source_sha256) != 64:
            raise ValueError("analysis specification requires an exact source identity")
        if not self.cohort_trial_ids or len(set(self.cohort_trial_ids)) != len(self.cohort_trial_ids):
            raise ValueError("analysis cohort must be nonempty and contain unique trial IDs")
        if len(set(self.visible_trial_ids)) != len(self.visible_trial_ids):
            raise ValueError("visible trial IDs must be unique")
        if not set(self.visible_trial_ids).issubset(self.cohort_trial_ids):
            raise ValueError("visible traces must belong to the analysis cohort")
        if self.time_basis not in {"normalized_phase", "native_trial_time"}:
            raise ValueError("unsupported analysis time basis; DTW is unavailable")
        if self.statistics_policy not in {LEGACY_STATISTICS_POLICY, "legacy_ui_v1"}:
            raise ValueError("unsupported analysis statistics policy")
        if self.scope not in {"declared_cohort", "legacy_full_result", "legacy_filtered_traces"}:
            raise ValueError("unsupported analysis scope")

    def canonical_payload(self) -> dict[str, Any]:
        payload = {
            "schema": self.schema,
            "source_run_id": self.source_run_id,
            "source_sha256": self.source_sha256,
            "cohort_trial_ids": list(self.cohort_trial_ids),
            "visible_trial_ids": list(self.visible_trial_ids),
            "time_basis": self.time_basis,
            "statistics_policy": self.statistics_policy,
            "scope": self.scope,
        }
        if self.estimator_branch_ids:
            payload["estimator_branch_ids"] = list(self.estimator_branch_ids)
        if self.video_sources_sha256:
            payload["video_sources_sha256"] = self.video_sources_sha256
        if self.figure_style:
            payload["figure_style"] = self.figure_style
        return payload

    @property
    def sha256(self) -> str:
        return sha256(self.to_filters()[ANALYSIS_FILTER_KEY].encode("utf-8")).hexdigest()

    def to_filters(self) -> dict[str, str]:
        return {
            ANALYSIS_FILTER_KEY: json.dumps(
                self.canonical_payload(),
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
            )
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> AnalysisSpecification:
        expected = {
            "schema",
            "source_run_id",
            "source_sha256",
            "cohort_trial_ids",
            "visible_trial_ids",
            "time_basis",
            "statistics_policy",
            "scope",
        }
        optional = {"estimator_branch_ids", "video_sources_sha256", "figure_style"}
        if not expected.issubset(payload) or set(payload) - expected - optional:
            raise ValueError("analysis specification fields are missing or unsupported")
        for key in expected - {"cohort_trial_ids", "visible_trial_ids"}:
            if not isinstance(payload[key], str):
                raise ValueError(f"analysis {key} must be text")
        for key in ("cohort_trial_ids", "visible_trial_ids"):
            if not isinstance(payload[key], (list, tuple)) or any(
                not isinstance(item, str) or not item for item in payload[key]
            ):
                raise ValueError(f"analysis {key} must contain trial IDs")
        branches = payload.get("estimator_branch_ids", ())
        if not isinstance(branches, (tuple, list)) or any(
            not isinstance(item, str) or not item for item in branches
        ):
            raise ValueError("analysis estimator branches must contain IDs")
        return cls(**dict(payload))

    @classmethod
    def from_filters(cls, filters: Mapping[str, str]) -> AnalysisSpecification | None:
        from .direction_sign import LEGACY, POLICY, POLICY_KEY

        if POLICY_KEY in filters:
            if filters[POLICY_KEY] not in {LEGACY, POLICY}:
                raise ValueError("unsupported endpoint direction policy")
            filters = {k: v for k, v in filters.items() if k != POLICY_KEY}
        if not filters:
            return None
        allowed = {ANALYSIS_FILTER_KEY, "paired_video_boxplots_v1"}
        if ANALYSIS_FILTER_KEY not in filters or set(filters) - allowed:
            raise ValueError("unsupported figure filters; use a bound analysis specification")
        try:
            payload = json.loads(filters[ANALYSIS_FILTER_KEY])
        except (ValueError, TypeError) as exc:
            raise ValueError("invalid analysis specification JSON") from exc
        if not isinstance(payload, Mapping):
            raise ValueError("analysis specification JSON must be an object")
        return cls.from_dict(payload)

    def validate_source(self, result: RunResult) -> None:
        if self.source_run_id != result.run_id or self.source_sha256 != result_semantic_sha256(result):
            raise ValueError("analysis specification belongs to a different or changed source")
        if not set(self.cohort_trial_ids).issubset(result.trial_series):
            raise ValueError("analysis cohort includes unavailable source trials")
        if self.estimator_branch_ids:
            from .estimator_branches import iter_estimator_branches

            if not set(self.estimator_branch_ids).issubset(iter_estimator_branches(result)):
                raise ValueError("analysis includes unavailable estimator branches")


def make_analysis_specification(
    result: RunResult,
    *,
    cohort_trial_ids: Sequence[str] | None = None,
    visible_trial_ids: Sequence[str] | None = None,
    time_basis: str = "normalized_phase",
    statistics_policy: str = LEGACY_STATISTICS_POLICY,
    scope: str = "declared_cohort",
    estimator_branch_ids: Sequence[str] = (),
) -> AnalysisSpecification:
    cohort = tuple(result.trial_series) if cohort_trial_ids is None else tuple(cohort_trial_ids)
    specification = AnalysisSpecification(
        result.run_id,
        result_semantic_sha256(result),
        cohort,
        cohort if visible_trial_ids is None else tuple(visible_trial_ids),
        time_basis,
        statistics_policy,
        scope,
        estimator_branch_ids=tuple(estimator_branch_ids),
    )
    if not set(specification.cohort_trial_ids).issubset(result.trial_series):
        raise ValueError("analysis cohort includes unavailable source trials")
    return specification


def analysis_specification_from_filters(filters: Mapping[str, str]) -> AnalysisSpecification | None:
    return AnalysisSpecification.from_filters(filters)


def project_result(result: RunResult, specification: AnalysisSpecification) -> RunResult:
    """Subset all trial-keyed renderer inputs; preserve original arrays/identity.

    Visible traces never alter peer membership. Whole-run scalar metrics and
    primary playback arrays remain historical source data, not cohort estimates.
    """
    specification.validate_source(result)
    return _project_validated_result(result, specification)


def _project_validated_result(result: RunResult, specification: AnalysisSpecification) -> RunResult:
    """Internal projection after validation in the same synchronous operation."""
    from .immutable_result import is_sealed_result, seal_result

    if (is_sealed_result(result)
            and tuple(specification.cohort_trial_ids) == tuple(result.trial_series)):
        return result
    retained = set(specification.cohort_trial_ids)
    known = set(result.trial_series)

    def scoped(value: Any) -> Any:
        if isinstance(value, Mapping):
            return MappingProxyType(
                {
                    key: scoped(item)
                    for key, item in value.items()
                    if not (key in known and key not in retained)
                    and not (
                        isinstance(key, str) and "::" in key and key.rsplit("::", 1)[1] in known - retained
                    )
                }
            )
        return value

    arrays = dict(scoped(result.arrays))
    pairwise_key = "pairwise_repeatability_rms_deg"
    if pairwise_key in arrays:
        pairwise = np.asarray(arrays[pairwise_key])
        original_ids = tuple(result.trial_series)
        if pairwise.shape != (len(original_ids), len(original_ids)):
            raise ValueError("stored pairwise matrix does not match the source trial order")
        indices = [original_ids.index(name) for name in specification.cohort_trial_ids]
        selected_pairwise = pairwise[np.ix_(indices, indices)].copy()
        selected_pairwise.setflags(write=False)
        arrays[pairwise_key] = selected_pairwise
    projected = replace(
        result,
        trial_series=MappingProxyType(
            {name: result.trial_series[name] for name in specification.cohort_trial_ids}
        ),
        diagnostics=scoped(result.diagnostics),
        arrays=MappingProxyType(arrays),
    )
    return seal_result(projected, trusted_source=result) if is_sealed_result(result) else projected
