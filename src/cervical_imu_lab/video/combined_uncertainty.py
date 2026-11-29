"""Joint, auditable uncertainty propagation for Stage K7.

Continuous measurement uncertainties are propagated by deterministic Monte
Carlo draws.  Discrete synchronization, facing, and model-form alternatives
remain separate scenario results unless the investigator explicitly declares
defensible probabilities.  The engine therefore cannot silently turn an
unknown systematic effect into a narrow probability interval.
"""

from __future__ import annotations

import itertools
import json
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray


class UncertaintyComponentKind(StrEnum):
    ANNOTATION = "endpoint_annotation"
    INTER_RATER = "inter_rater"
    HOLDER_DIMENSION = "holder_dimension"
    SENSOR_CENTER_OFFSET = "sensor_center_offset"
    VIDEO_SCALE = "video_scale"
    SYNCHRONIZATION = "synchronization"
    NEUTRAL_REFERENCE = "neutral_reference"
    TRACKER_VARIABILITY = "tracker_variability"
    MODEL_FORM = "model_form"
    OUT_OF_PLANE = "out_of_plane"
    UNKNOWN_SYSTEMATIC = "unknown_systematic"


class SamplingDistribution(StrEnum):
    NORMAL = "normal"
    RECTANGULAR = "rectangular"


class ResultQuantityClass(StrEnum):
    MEASUREMENT_UNCERTAINTY = "measurement_uncertainty"
    BETWEEN_TRIAL_REPEATABILITY = "between_trial_repeatability_disagreement"
    BACKEND_DISAGREEMENT = "backend_disagreement"
    CROSS_MODAL_DISAGREEMENT = "imu_video_cross_modal_disagreement"
    MODEL_DEPENDENCE = "model_dependence"
    UNKNOWN_SYSTEMATIC = "unknown_systematic_error"


def _canonical_hash(payload: Mapping[str, Any]) -> str:
    data = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(data.encode("utf-8")).hexdigest()


def _freeze_mapping(value: Mapping[str, Any]) -> Mapping[str, Any]:
    return MappingProxyType({str(key): item for key, item in value.items()})


def _freeze_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({str(key): _freeze_json(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_json(item) for item in value)
    return value


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_jsonable(item) for item in value]
    if isinstance(value, StrEnum):
        return value.value
    return value


@dataclass(frozen=True, slots=True)
class ContinuousUncertaintySource:
    name: str
    parameter: str
    kind: UncertaintyComponentKind
    standard_uncertainty: float
    units: str
    distribution: SamplingDistribution = SamplingDistribution.NORMAL
    correlation_group: str | None = None
    evidence: str = ""
    evidence_sha256: str = ""

    def __post_init__(self) -> None:
        if not self.name.strip() or not self.parameter.strip() or not self.units.strip():
            raise ValueError("continuous uncertainty source requires name, parameter and units")
        if not np.isfinite(self.standard_uncertainty) or self.standard_uncertainty < 0.0:
            raise ValueError("standard uncertainty must be finite and non-negative")
        if not self.evidence.strip() or len(self.evidence_sha256) != 64:
            raise ValueError("uncertainty source requires a description and evidence SHA-256")
        try:
            int(self.evidence_sha256, 16)
        except ValueError as exc:
            raise ValueError("uncertainty evidence SHA-256 must be hexadecimal") from exc
        object.__setattr__(self, "kind", UncertaintyComponentKind(self.kind))
        object.__setattr__(self, "distribution", SamplingDistribution(self.distribution))
        object.__setattr__(self, "evidence_sha256", self.evidence_sha256.lower())


@dataclass(frozen=True, slots=True)
class DiscreteAlternative:
    alternative_id: str
    parameter_values: Mapping[str, float]
    probability: float | None = None
    evidence: str = ""

    def __post_init__(self) -> None:
        if not self.alternative_id.strip() or not self.parameter_values:
            raise ValueError("discrete uncertainty alternative requires an id and values")
        if not self.evidence.strip():
            raise ValueError("discrete uncertainty alternative requires its scientific basis")
        values = {str(key): float(value) for key, value in self.parameter_values.items()}
        if not np.isfinite(tuple(values.values())).all():
            raise ValueError("discrete uncertainty values must be finite")
        if self.probability is not None and (
            not np.isfinite(self.probability) or not 0.0 <= self.probability <= 1.0
        ):
            raise ValueError("discrete alternative probability must be between zero and one")
        object.__setattr__(self, "parameter_values", _freeze_mapping(values))


@dataclass(frozen=True, slots=True)
class DiscreteScenarioSet:
    name: str
    kind: UncertaintyComponentKind
    alternatives: tuple[DiscreteAlternative, ...]
    evidence_sha256: str
    probability_basis_sha256: str | None = None

    def __post_init__(self) -> None:
        alternatives = tuple(self.alternatives)
        if not self.name.strip() or len(alternatives) < 2:
            raise ValueError("a scenario set requires a name and at least two alternatives")
        evidence_sha = str(self.evidence_sha256).strip().lower()
        if len(evidence_sha) != 64:
            raise ValueError("scenario set requires an upstream evidence SHA-256")
        try:
            int(evidence_sha, 16)
        except ValueError as exc:
            raise ValueError("scenario-set evidence SHA-256 must be hexadecimal") from exc
        ids = tuple(item.alternative_id for item in alternatives)
        if len(ids) != len(set(ids)):
            raise ValueError("scenario alternative identifiers must be unique")
        declared = [item.probability for item in alternatives]
        if any(value is not None for value in declared):
            if not all(value is not None for value in declared) or not np.isclose(
                sum(float(value) for value in declared), 1.0, atol=1e-9
            ):
                raise ValueError("scenario probabilities must be all omitted or sum to one")
        basis = self.probability_basis_sha256
        if all(value is not None for value in declared):
            if basis is None or len(basis) != 64:
                raise ValueError("probabilistic scenarios require a locked probability-basis SHA-256")
        if basis is not None:
            try:
                int(basis, 16)
            except ValueError as exc:
                raise ValueError("probability-basis SHA-256 must be hexadecimal") from exc
        object.__setattr__(self, "kind", UncertaintyComponentKind(self.kind))
        object.__setattr__(self, "alternatives", alternatives)
        object.__setattr__(self, "evidence_sha256", evidence_sha)
        object.__setattr__(
            self,
            "probability_basis_sha256",
            None if basis is None else basis.lower(),
        )

    @property
    def probabilistic(self) -> bool:
        return all(item.probability is not None for item in self.alternatives)


@dataclass(frozen=True, slots=True)
class JointUncertaintyPlan:
    protocol_sha256: str
    configuration_sha256: str
    nominal_parameters: Mapping[str, float]
    continuous_sources: tuple[ContinuousUncertaintySource, ...]
    scenario_sets: tuple[DiscreteScenarioSet, ...] = ()
    quantity_classes: Mapping[str, ResultQuantityClass] = field(default_factory=dict)
    upstream_artifact_sha256: Mapping[str, str] = field(default_factory=dict)
    protocol_id: str = "stage-k7"

    def __post_init__(self) -> None:
        for digest in (self.protocol_sha256, self.configuration_sha256):
            if len(digest) != 64:
                raise ValueError("joint uncertainty plan requires protocol/configuration SHA-256")
            try:
                int(digest, 16)
            except ValueError as exc:
                raise ValueError("joint uncertainty plan hashes must be hexadecimal") from exc
        nominal = {str(key): float(value) for key, value in self.nominal_parameters.items()}
        if not nominal or not np.isfinite(tuple(nominal.values())).all():
            raise ValueError("joint uncertainty plan requires finite nominal parameters")
        sources = tuple(self.continuous_sources)
        scenarios = tuple(self.scenario_sets)
        names = tuple(source.name for source in sources)
        if len(names) != len(set(names)):
            raise ValueError("continuous uncertainty source names must be unique")
        missing = [source.parameter for source in sources if source.parameter not in nominal]
        if missing:
            raise ValueError(f"uncertainty source parameter is absent from nominal values: {missing[0]}")
        for scenario_set in scenarios:
            for alternative in scenario_set.alternatives:
                unknown = set(alternative.parameter_values) - set(nominal)
                if unknown:
                    raise ValueError(
                        "scenario alternative changes an undeclared nominal parameter: "
                        f"{sorted(unknown)[0]}"
                    )
        quantity_classes = {
            str(name): ResultQuantityClass(value) for name, value in self.quantity_classes.items()
        }
        if not quantity_classes:
            raise ValueError("joint uncertainty plan must classify every intended output quantity")
        upstream = {
            str(name): str(value).strip().lower()
            for name, value in self.upstream_artifact_sha256.items()
        }
        for name, digest in upstream.items():
            if len(digest) != 64:
                raise ValueError(f"upstream uncertainty artifact {name!r} lacks a SHA-256")
            try:
                int(digest, 16)
            except ValueError as exc:
                raise ValueError(
                    f"upstream uncertainty artifact {name!r} SHA-256 is not hexadecimal"
                ) from exc
        object.__setattr__(self, "protocol_sha256", self.protocol_sha256.lower())
        object.__setattr__(self, "configuration_sha256", self.configuration_sha256.lower())
        object.__setattr__(self, "nominal_parameters", _freeze_mapping(nominal))
        object.__setattr__(self, "continuous_sources", sources)
        object.__setattr__(self, "scenario_sets", scenarios)
        object.__setattr__(self, "quantity_classes", _freeze_mapping(quantity_classes))
        object.__setattr__(self, "upstream_artifact_sha256", _freeze_mapping(upstream))

    @property
    def plan_sha256(self) -> str:
        payload = {
            "schema": "cervical_imu_lab.joint_uncertainty_plan.v1",
            "protocol_id": self.protocol_id,
            "protocol_sha256": self.protocol_sha256,
            "configuration_sha256": self.configuration_sha256,
            "nominal_parameters": dict(self.nominal_parameters),
            "continuous_sources": [asdict(source) for source in self.continuous_sources],
            "scenario_sets": [
                {
                    "name": item.name,
                    "kind": item.kind.value,
                    "alternatives": [
                        {
                            "alternative_id": alternative.alternative_id,
                            "parameter_values": dict(alternative.parameter_values),
                            "probability": alternative.probability,
                            "evidence": alternative.evidence,
                        }
                        for alternative in item.alternatives
                    ],
                    "evidence_sha256": item.evidence_sha256,
                    "probability_basis_sha256": item.probability_basis_sha256,
                }
                for item in self.scenario_sets
            ],
            "quantity_classes": {
                key: value.value for key, value in self.quantity_classes.items()
            },
            "upstream_artifact_sha256": dict(self.upstream_artifact_sha256),
        }
        return _canonical_hash(payload)


_REQUIRED_K7_KINDS = frozenset(
    {
        UncertaintyComponentKind.ANNOTATION,
        UncertaintyComponentKind.INTER_RATER,
        UncertaintyComponentKind.HOLDER_DIMENSION,
        UncertaintyComponentKind.SENSOR_CENTER_OFFSET,
        UncertaintyComponentKind.VIDEO_SCALE,
        UncertaintyComponentKind.SYNCHRONIZATION,
        UncertaintyComponentKind.NEUTRAL_REFERENCE,
        UncertaintyComponentKind.TRACKER_VARIABILITY,
    }
)

_REQUIRED_K7_UPSTREAM_ARTIFACTS = frozenset(
    {
        "annotation_campaign",
        "tracker_metrics",
        "geometry_validation",
        "synchronization_validation",
        "batch_validation",
        "provenance_bundle",
    }
)

_K7_KIND_UPSTREAM_ROLE: Mapping[UncertaintyComponentKind, str] = MappingProxyType(
    {
        UncertaintyComponentKind.ANNOTATION: "annotation_campaign",
        UncertaintyComponentKind.INTER_RATER: "tracker_metrics",
        UncertaintyComponentKind.HOLDER_DIMENSION: "geometry_validation",
        UncertaintyComponentKind.SENSOR_CENTER_OFFSET: "geometry_validation",
        UncertaintyComponentKind.VIDEO_SCALE: "geometry_validation",
        UncertaintyComponentKind.SYNCHRONIZATION: "synchronization_validation",
        UncertaintyComponentKind.NEUTRAL_REFERENCE: "provenance_bundle",
        UncertaintyComponentKind.TRACKER_VARIABILITY: "tracker_metrics",
        UncertaintyComponentKind.MODEL_FORM: "geometry_validation",
        UncertaintyComponentKind.OUT_OF_PLANE: "geometry_validation",
    }
)


def stage_k7_completeness(plan: JointUncertaintyPlan) -> dict[str, Any]:
    present = {source.kind for source in plan.continuous_sources} | {
        item.kind for item in plan.scenario_sets
    }
    missing = sorted(kind.value for kind in _REQUIRED_K7_KINDS - present)
    model_form_present = bool(
        present
        & {
            UncertaintyComponentKind.MODEL_FORM,
            UncertaintyComponentKind.OUT_OF_PLANE,
        }
    )
    if not model_form_present:
        missing.append("model_form_or_out_of_plane")
    upstream = dict(plan.upstream_artifact_sha256)
    missing.extend(
        f"upstream_artifact:{name}"
        for name in sorted(_REQUIRED_K7_UPSTREAM_ARTIFACTS - set(upstream))
    )
    mismatched_component_evidence = sorted(
        source.name
        for source in plan.continuous_sources
        if (role := _K7_KIND_UPSTREAM_ROLE.get(source.kind)) is not None
        and upstream.get(role) != source.evidence_sha256
    )
    mismatched_component_evidence.extend(
        scenario.name
        for scenario in plan.scenario_sets
        if (role := _K7_KIND_UPSTREAM_ROLE.get(scenario.kind)) is not None
        and upstream.get(role) != scenario.evidence_sha256
    )
    invalid_sources = sorted(
        source.name
        for source in plan.continuous_sources
        if source.standard_uncertainty <= 0.0
        or not source.evidence.strip()
        or len(source.evidence_sha256) != 64
    )
    invalid_scenarios = sorted(
        scenario.name
        for scenario in plan.scenario_sets
        if any(not alternative.evidence.strip() for alternative in scenario.alternatives)
        or (scenario.probabilistic and scenario.probability_basis_sha256 is None)
    )
    if invalid_sources:
        missing.extend(f"invalid_or_zero_source:{name}" for name in invalid_sources)
    if invalid_scenarios:
        missing.extend(f"unbound_scenario:{name}" for name in invalid_scenarios)
    if mismatched_component_evidence:
        missing.extend(
            f"upstream_evidence_mismatch:{name}" for name in mismatched_component_evidence
        )
    return {
        "complete": not missing,
        "missing_component_kinds": missing,
        "present_component_kinds": sorted(kind.value for kind in present),
        "unknown_systematic_error_remains_possible": True,
        "upstream_artifact_sha256": upstream,
        "protocol_sha256": plan.protocol_sha256,
        "configuration_sha256": plan.configuration_sha256,
    }


@dataclass(frozen=True, slots=True)
class QuantitySummary:
    count: int
    mean: float
    standard_deviation: float
    median: float
    lower_95: float
    upper_95: float
    minimum: float
    maximum: float


@dataclass(frozen=True, slots=True)
class ScenarioUncertaintyResult:
    scenario_id: str
    alternative_ids: tuple[str, ...]
    probability: float | None
    quantities: Mapping[str, QuantitySummary]
    convergence: Mapping[str, float]

    def __post_init__(self) -> None:
        object.__setattr__(self, "alternative_ids", tuple(self.alternative_ids))
        object.__setattr__(self, "quantities", _freeze_mapping(self.quantities))
        object.__setattr__(self, "convergence", _freeze_mapping(self.convergence))


@dataclass(frozen=True, slots=True)
class JointUncertaintyReport:
    plan_sha256: str
    sample_count_per_scenario: int
    random_seed: int
    scenarios: tuple[ScenarioUncertaintyResult, ...]
    scenario_envelopes: Mapping[str, Mapping[str, float]]
    weighted_mixture: Mapping[str, QuantitySummary] | None
    one_at_a_time_standard_uncertainty: Mapping[str, Mapping[str, float]]
    quantity_classes: Mapping[str, ResultQuantityClass]
    stage_k7_completeness: Mapping[str, Any]
    scientific_scope: Mapping[str, Any]

    def __post_init__(self) -> None:
        object.__setattr__(self, "scenarios", tuple(self.scenarios))
        object.__setattr__(self, "scenario_envelopes", _freeze_json(self.scenario_envelopes))
        object.__setattr__(
            self,
            "weighted_mixture",
            None if self.weighted_mixture is None else _freeze_mapping(self.weighted_mixture),
        )
        object.__setattr__(
            self,
            "one_at_a_time_standard_uncertainty",
            _freeze_json(self.one_at_a_time_standard_uncertainty),
        )
        object.__setattr__(self, "quantity_classes", _freeze_mapping(self.quantity_classes))
        object.__setattr__(
            self,
            "stage_k7_completeness",
            _freeze_json(self.stage_k7_completeness),
        )
        object.__setattr__(self, "scientific_scope", _freeze_json(self.scientific_scope))

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "schema": "cervical_imu_lab.joint_uncertainty_report.v1",
            "plan_sha256": self.plan_sha256,
            "protocol_sha256": self.stage_k7_completeness.get("protocol_sha256"),
            "configuration_sha256": self.stage_k7_completeness.get(
                "configuration_sha256"
            ),
            "upstream_artifact_sha256": _jsonable(
                self.stage_k7_completeness.get("upstream_artifact_sha256", {})
            ),
            "sample_count_per_scenario": self.sample_count_per_scenario,
            "random_seed": self.random_seed,
            "scenarios": [
                {
                    "scenario_id": scenario.scenario_id,
                    "alternative_ids": list(scenario.alternative_ids),
                    "probability": scenario.probability,
                    "quantities": {
                        name: asdict(summary) for name, summary in scenario.quantities.items()
                    },
                    "convergence": dict(scenario.convergence),
                }
                for scenario in self.scenarios
            ],
            "scenario_envelopes": {
                name: _jsonable(values) for name, values in self.scenario_envelopes.items()
            },
            "weighted_mixture": (
                None
                if self.weighted_mixture is None
                else {name: asdict(summary) for name, summary in self.weighted_mixture.items()}
            ),
            "one_at_a_time_standard_uncertainty": {
                name: dict(values)
                for name, values in self.one_at_a_time_standard_uncertainty.items()
            },
            "quantity_classes": {
                name: value.value for name, value in self.quantity_classes.items()
            },
            "stage_k7_completeness": _jsonable(self.stage_k7_completeness),
            "complete": self.stage_k7_completeness.get("complete") is True,
            "scientific_scope": _jsonable(self.scientific_scope),
        }
        payload["report_sha256"] = _canonical_hash(payload)
        return payload

    @property
    def report_sha256(self) -> str:
        return str(self.to_dict()["report_sha256"])


def _summary(values: ArrayLike) -> QuantitySummary:
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    array = array[np.isfinite(array)]
    if array.size < 2:
        raise ValueError("uncertainty evaluator must return at least two finite values")
    return QuantitySummary(
        count=int(array.size),
        mean=float(np.mean(array)),
        standard_deviation=float(np.std(array, ddof=1)),
        median=float(np.median(array)),
        lower_95=float(np.quantile(array, 0.025)),
        upper_95=float(np.quantile(array, 0.975)),
        minimum=float(np.min(array)),
        maximum=float(np.max(array)),
    )


def _draw_continuous(
    plan: JointUncertaintyPlan,
    *,
    samples: int,
    rng: np.random.Generator,
    active_source: str | None = None,
) -> dict[str, NDArray[np.float64]]:
    parameters = {
        name: np.full(samples, value, dtype=np.float64)
        for name, value in plan.nominal_parameters.items()
    }
    shared_normal: dict[str, NDArray[np.float64]] = {}
    shared_uniform: dict[str, NDArray[np.float64]] = {}
    for source in plan.continuous_sources:
        if active_source is not None and source.name != active_source:
            continue
        group = source.correlation_group or f"__independent__{source.name}"
        if source.distribution is SamplingDistribution.NORMAL:
            standardized = shared_normal.setdefault(group, rng.normal(size=samples))
            perturbation = standardized * source.standard_uncertainty
        else:
            standardized = shared_uniform.setdefault(group, rng.uniform(-1.0, 1.0, size=samples))
            perturbation = standardized * np.sqrt(3.0) * source.standard_uncertainty
        parameters[source.parameter] = parameters[source.parameter] + perturbation
    return parameters


def _scenario_combinations(
    plan: JointUncertaintyPlan,
) -> tuple[tuple[DiscreteAlternative, ...], ...]:
    if not plan.scenario_sets:
        return ((),)
    count = int(np.prod([len(item.alternatives) for item in plan.scenario_sets]))
    if count > 256:
        raise ValueError("uncertainty scenario cross-product exceeds the auditable limit of 256")
    return tuple(itertools.product(*(item.alternatives for item in plan.scenario_sets)))


def _evaluate(
    evaluator: Callable[[Mapping[str, NDArray[np.float64]]], Mapping[str, ArrayLike]],
    parameters: Mapping[str, NDArray[np.float64]],
    *,
    samples: int,
) -> dict[str, NDArray[np.float64]]:
    output = {
        str(name): np.asarray(values, dtype=np.float64).reshape(-1)
        for name, values in evaluator(parameters).items()
    }
    if not output:
        raise ValueError("uncertainty evaluator returned no quantities")
    for name, values in output.items():
        if values.size not in {1, samples}:
            raise ValueError(f"uncertainty quantity {name!r} must return one value per draw")
        if values.size == 1:
            output[name] = np.full(samples, float(values[0]), dtype=np.float64)
        if np.count_nonzero(np.isfinite(output[name])) < max(20, int(samples * 0.9)):
            raise ValueError(f"uncertainty quantity {name!r} has insufficient finite draws")
    return output


def propagate_joint_uncertainty(
    plan: JointUncertaintyPlan,
    evaluator: Callable[[Mapping[str, NDArray[np.float64]]], Mapping[str, ArrayLike]],
    *,
    samples: int = 5_000,
    seed: int = 0,
) -> JointUncertaintyReport:
    """Propagate a locked plan while keeping non-probabilistic scenarios separate."""

    if samples < 200:
        raise ValueError("joint uncertainty propagation requires at least 200 draws")
    combinations = _scenario_combinations(plan)
    scenario_results: list[ScenarioUncertaintyResult] = []
    scenario_arrays: list[tuple[float | None, dict[str, NDArray[np.float64]]]] = []
    for index, alternatives in enumerate(combinations):
        rng = np.random.default_rng(np.random.SeedSequence([seed, index]))
        parameters = _draw_continuous(plan, samples=samples, rng=rng)
        probability: float | None = 1.0
        for alternative in alternatives:
            for parameter, value in alternative.parameter_values.items():
                parameters[parameter] = np.full(samples, value, dtype=np.float64)
            if alternative.probability is None:
                probability = None
            elif probability is not None:
                probability *= alternative.probability
        outputs = _evaluate(evaluator, parameters, samples=samples)
        convergence = {}
        for name, values in outputs.items():
            midpoint = values.size // 2
            first = np.quantile(values[:midpoint][np.isfinite(values[:midpoint])], (0.025, 0.975))
            second = np.quantile(values[midpoint:][np.isfinite(values[midpoint:])], (0.025, 0.975))
            convergence[name] = float(np.max(np.abs(first - second)))
        ids = tuple(item.alternative_id for item in alternatives)
        scenario_id = "nominal-continuous" if not ids else "__".join(ids)
        scenario_results.append(
            ScenarioUncertaintyResult(
                scenario_id=scenario_id,
                alternative_ids=ids,
                probability=probability,
                quantities={name: _summary(values) for name, values in outputs.items()},
                convergence=convergence,
            )
        )
        scenario_arrays.append((probability, outputs))

    names = tuple(scenario_arrays[0][1])
    if any(tuple(outputs) != names for _, outputs in scenario_arrays):
        raise ValueError("uncertainty evaluator returned inconsistent quantities across scenarios")
    missing_classes = set(names) - set(plan.quantity_classes)
    extra_classes = set(plan.quantity_classes) - set(names)
    if missing_classes or extra_classes:
        details = []
        if missing_classes:
            details.append(f"unclassified outputs: {', '.join(sorted(missing_classes))}")
        if extra_classes:
            details.append(f"declared but absent outputs: {', '.join(sorted(extra_classes))}")
        raise ValueError("uncertainty quantity classification mismatch; " + "; ".join(details))
    envelopes = {
        name: {
            "minimum_scenario_lower_95": min(
                result.quantities[name].lower_95 for result in scenario_results
            ),
            "maximum_scenario_upper_95": max(
                result.quantities[name].upper_95 for result in scenario_results
            ),
            "minimum_scenario_median": min(
                result.quantities[name].median for result in scenario_results
            ),
            "maximum_scenario_median": max(
                result.quantities[name].median for result in scenario_results
            ),
        }
        for name in names
    }

    probabilistic = all(probability is not None for probability, _ in scenario_arrays)
    mixture = None
    if probabilistic:
        mixture = {}
        rng = np.random.default_rng(np.random.SeedSequence([seed, 9_999]))
        probabilities = np.asarray(
            [float(probability) for probability, _ in scenario_arrays], dtype=np.float64
        )
        probabilities /= np.sum(probabilities)
        selections = rng.choice(len(scenario_arrays), size=samples, p=probabilities)
        for name in names:
            values = np.empty(samples, dtype=np.float64)
            for scenario_index, (_, outputs) in enumerate(scenario_arrays):
                mask = selections == scenario_index
                if np.any(mask):
                    source = outputs[name]
                    values[mask] = rng.choice(source[np.isfinite(source)], size=int(np.sum(mask)))
            mixture[name] = _summary(values)

    one_at_a_time: dict[str, dict[str, float]] = {}
    for index, source in enumerate(plan.continuous_sources):
        rng = np.random.default_rng(np.random.SeedSequence([seed, 20_000 + index]))
        parameters = _draw_continuous(
            plan,
            samples=samples,
            rng=rng,
            active_source=source.name,
        )
        output = _evaluate(evaluator, parameters, samples=samples)
        one_at_a_time[source.name] = {
            name: float(np.nanstd(values, ddof=1)) for name, values in output.items()
        }

    quantity_classes = {name: plan.quantity_classes[name] for name in names}

    return JointUncertaintyReport(
        plan_sha256=plan.plan_sha256,
        sample_count_per_scenario=samples,
        random_seed=seed,
        scenarios=tuple(scenario_results),
        scenario_envelopes=envelopes,
        weighted_mixture=mixture,
        one_at_a_time_standard_uncertainty=one_at_a_time,
        quantity_classes=quantity_classes,
        stage_k7_completeness=stage_k7_completeness(plan),
        scientific_scope={
            "manual_reference_is_uncertain": True,
            "measurement_uncertainty_is_not_repeatability": True,
            "backend_disagreement_is_not_accuracy": True,
            "cross_modal_disagreement_is_not_accuracy": True,
            "unknown_systematic_error_not_eliminated": True,
            "non_probabilistic_model_alternatives_pooled": False,
            "phase_samples_are_not_independent_replicates": True,
            "two_dimensional_primary_workflow": True,
            "component_kinds": sorted(
                {
                    source.kind.value for source in plan.continuous_sources
                }
                | {scenario.kind.value for scenario in plan.scenario_sets}
            ),
            "probability_basis_sha256": sorted(
                {
                    scenario.probability_basis_sha256
                    for scenario in plan.scenario_sets
                    if scenario.probability_basis_sha256 is not None
                }
            ),
        },
    )


def holder_measurement_evaluator(
    parameters: Mapping[str, NDArray[np.float64]],
) -> Mapping[str, NDArray[np.float64]]:
    """Reference evaluator for one holder edge and its sensing-centre offset.

    Expected parameter names are documented by the calculations below.  It is
    intentionally vectorized so it can also be wrapped by trial-specific
    evaluators that add displacement or IMU/video disagreement quantities.
    """

    lower = np.column_stack((parameters["lower_x_px"], parameters["lower_y_px"]))
    upper = np.column_stack((parameters["upper_x_px"], parameters["upper_y_px"]))
    vector = upper - lower
    length = np.linalg.norm(vector, axis=1)
    tangent = np.divide(
        vector,
        length[:, None],
        out=np.full_like(vector, np.nan),
        where=length[:, None] > 1e-12,
    )
    normal = np.column_stack((-tangent[:, 1], tangent[:, 0]))
    midpoint = (lower + upper) / 2.0
    edge_height = parameters["edge_height_mm"]
    facing = parameters["facing_sign"]
    offset_px = length[:, None] / edge_height[:, None] * (
        parameters["offset_parallel_mm"][:, None] * tangent
        + facing[:, None] * parameters["offset_normal_mm"][:, None] * normal
    )
    center_px = midpoint + offset_px
    scale = parameters["video_scale_mm_per_px"]
    angle_deg = np.rad2deg(np.arctan2(vector[:, 1], vector[:, 0]))
    neutral_relative = (
        angle_deg - parameters["neutral_angle_deg"] + 180.0
    ) % 360.0 - 180.0
    valid = (length > 1e-12) & (edge_height > 0.0) & (scale > 0.0)
    output = {
        "holder_angle_deg": angle_deg,
        "neutral_relative_holder_angle_deg": neutral_relative,
        "sensor_center_x_mm": center_px[:, 0] * scale,
        "sensor_center_y_mm": center_px[:, 1] * scale,
        "synchronized_video_time_s": (
            parameters["observation_time_s"] + parameters["synchronization_offset_s"]
        ),
    }
    for values in output.values():
        values[~valid] = np.nan
    return output


def export_joint_uncertainty_report(
    report: JointUncertaintyReport,
    path: str | Path,
) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(report.to_dict(), indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    return target


__all__ = [
    "ContinuousUncertaintySource",
    "DiscreteAlternative",
    "DiscreteScenarioSet",
    "JointUncertaintyPlan",
    "JointUncertaintyReport",
    "QuantitySummary",
    "ResultQuantityClass",
    "SamplingDistribution",
    "ScenarioUncertaintyResult",
    "UncertaintyComponentKind",
    "export_joint_uncertainty_report",
    "holder_measurement_evaluator",
    "propagate_joint_uncertainty",
    "stage_k7_completeness",
]
