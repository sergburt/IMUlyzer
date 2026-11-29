"""Persisted, trial-scoped calibration *requests*, never a replacement for core gates.

The UI clock is trial-relative; the existing numerical adapter accepts synchronized
native timestamps. Conversion happens only at the request boundary. This module
does not search windows, inspect quietness, run models, or modify stored results.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from typing import Any

from cervical_imu_lab.calibration_thresholds import CalibrationThresholds
from cervical_imu_lab.persistence.hashing import canonicalize

SCHEMA_VERSION = 1
TIME_BASES = {"trial_relative", "synchronized_native"}
REQUEST_MODES = {"not_requested", "reviewed_window", "rejected", "invalid", "find_candidates"}


def _digest(value: str, name: str) -> None:
    if len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
        raise ValueError(f"{name} must be an exact lowercase SHA-256 digest")


def configuration_sha256(configuration: Mapping[str, Any]) -> str:
    """Hash the full relevant numerical configuration, not presentation settings."""
    return sha256(
        json.dumps(canonicalize(configuration), sort_keys=True,
                   separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def _pair(value: Sequence[float], name: str) -> tuple[float, float]:
    if isinstance(value, (str, bytes)) or len(value) != 2:
        raise ValueError(f"{name} requires exactly two bounds")
    try:
        pair = (float(value[0]), float(value[1]))
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} requires numeric bounds") from error
    if not all(math.isfinite(item) for item in pair):
        raise ValueError(f"{name} requires finite bounds")
    return pair


@dataclass(frozen=True)
class CalibrationScope:
    session_id: str
    trial_id: str
    source_sha256: str

    def __post_init__(self) -> None:
        if not self.session_id or not self.trial_id:
            raise ValueError("Calibration requires an explicit session and trial")
        _digest(self.source_sha256, "source_sha256")


@dataclass(frozen=True)
class CalibrationAcceptance:
    """A reference to matching core evidence, not a manual review assertion."""

    result_id: str
    result_sha256: str
    request_sha256: str
    config_sha256: str
    core_status: str
    binding_origin: str = "scoped_core_request_v1"
    legacy_completion_fingerprint: str | None = None

    def __post_init__(self) -> None:
        if not self.result_id or not self.core_status.startswith("accepted_"):
            raise ValueError("Calibration acceptance requires identified, accepted core evidence")
        for name in ("result_sha256", "request_sha256", "config_sha256"):
            _digest(getattr(self, name), name)
        if self.binding_origin not in {"scoped_core_request_v1", "legacy_exact_source_request_v1"}:
            raise ValueError("Unsupported calibration acceptance origin")
        if self.binding_origin == "legacy_exact_source_request_v1":
            _digest(self.legacy_completion_fingerprint or "", "legacy_completion_fingerprint")
        elif self.legacy_completion_fingerprint is not None:
            raise ValueError("Scoped core acceptance cannot contain a legacy review fingerprint")


@dataclass(frozen=True)
class CalibrationReview:
    scope: CalibrationScope
    window_s: tuple[float, float] = (0.0, 0.5)
    request: str = "not_requested"
    time_basis: str = "trial_relative"
    config_sha256: str | None = None
    native_time_origin_s: float | None = None
    acceptance: CalibrationAcceptance | None = None
    thresholds: CalibrationThresholds | None = None

    def __post_init__(self) -> None:
        if self.thresholds is not None and not isinstance(self.thresholds, CalibrationThresholds):
            raise ValueError("Calibration thresholds must be validated limits")
        object.__setattr__(self, "window_s", _pair(self.window_s, "window_s"))
        if self.request not in REQUEST_MODES or self.time_basis not in TIME_BASES:
            raise ValueError("Unsupported calibration request mode or time basis")
        if self.config_sha256 is not None:
            _digest(self.config_sha256, "config_sha256")
        if self.native_time_origin_s is not None and not math.isfinite(self.native_time_origin_s):
            raise ValueError("Native time origin must be finite")
        if self.acceptance is not None:
            if (
                self.acceptance.request_sha256 != self.request_sha256()
                or self.acceptance.config_sha256 != self.config_sha256
                or self.request in {"invalid", "rejected"}
            ):
                raise ValueError("Calibration acceptance does not match the current request")

    def request_sha256(self) -> str:
        return configuration_sha256(
            {
                "scope": asdict(self.scope),
                "window_s": self.window_s,
                "request": self.request,
                "time_basis": self.time_basis,
                "native_time_origin_s": self.native_time_origin_s,
                "config_sha256": self.config_sha256,
                **({"thresholds": self.thresholds.to_dict()} if self.thresholds is not None else {}),
            }
        )

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        if self.thresholds is None:
            value.pop("thresholds")  # Preserve legacy request/evidence hashes.
        value["window_s"] = list(self.window_s)
        value["schema_version"] = SCHEMA_VERSION
        return value

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> CalibrationReview:
        if value.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("Unsupported calibration review schema")
        data = dict(value)
        data.pop("schema_version")
        data["scope"] = CalibrationScope(**data["scope"])
        if data.get("thresholds") is not None:
            data["thresholds"] = CalibrationThresholds(**data["thresholds"])
        if data.get("acceptance") is not None:
            data["acceptance"] = CalibrationAcceptance(**data["acceptance"])
        return cls(**data)


def edit_review(
    review: CalibrationReview,
    *,
    window_s: Sequence[float] | None = None,
    request: str | None = None,
    config_sha256: str | None = None,
    native_time_origin_s: float | None = None,
) -> CalibrationReview:
    """An explicit edit invalidates acceptance; historical review objects are unchanged.

    Reversed/negative finite draft windows are retained as ``invalid`` so an old
    accepted window cannot silently remain active. Nonfinite UI inputs are refused.
    """
    window = review.window_s if window_s is None else _pair(window_s, "window_s")
    mode = request if request is not None else review.request
    if window[1] <= window[0] or (review.time_basis == "trial_relative" and window[0] < 0):
        mode = "invalid"
    return replace(
        review,
        window_s=window,
        request=mode,
        acceptance=None,
        config_sha256=config_sha256 if config_sha256 is not None else review.config_sha256,
        native_time_origin_s=(
            native_time_origin_s if native_time_origin_s is not None else review.native_time_origin_s
        ),
    )


def reject_review(review: CalibrationReview) -> CalibrationReview:
    return replace(review, request="rejected", acceptance=None)


def native_window(review: CalibrationReview, *, native_bounds_s: Sequence[float]) -> tuple[float, float]:
    bounds = _pair(native_bounds_s, "native_bounds_s")
    if bounds[1] <= bounds[0]:
        raise ValueError("Synchronized data has no positive duration")
    start, stop = review.window_s
    if review.time_basis == "trial_relative":
        if review.native_time_origin_s is None:
            raise ValueError("Trial-relative calibration requires the exact native time origin")
        if not math.isclose(review.native_time_origin_s, bounds[0], rel_tol=0, abs_tol=1e-9):
            raise ValueError("Calibration time origin does not match synchronized data")
        start += review.native_time_origin_s
        stop += review.native_time_origin_s
    if stop <= start or start < bounds[0] - 1e-9 or stop > bounds[1] + 1e-9:
        raise ValueError("Reviewed calibration window is outside synchronized data or reversed")
    return start, stop


def core_context(
    review: CalibrationReview | None,
    *,
    active_scope: CalibrationScope,
    native_bounds_s: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Return ONE active-trial request in the existing core adapter format.

    A foreign or absent review produces no override. The core retains its existing
    defaults for every other included trial. Bounds validation is not quietness,
    padding, sensor availability, or numerical acceptance validation.
    """
    if review is None or review.scope != active_scope:
        return {"request": "not_requested"}
    context: dict[str, Any] = {
        "request": review.request,
        "window_s": list(review.window_s),
        "review_schema_version": SCHEMA_VERSION,
        "scope": asdict(review.scope),
        "review_request_sha256": review.request_sha256(),
        "review_time_basis": review.time_basis,
        "config_sha256": review.config_sha256,
    }
    if review.thresholds is not None:
        context["thresholds"] = review.thresholds.to_dict()
    if review.request == "reviewed_window":
        if native_bounds_s is None:
            raise ValueError("Synchronized time bounds are required for a reviewed window")
        context["window_s"] = list(native_window(review, native_bounds_s=native_bounds_s))
        context["time_basis"] = "synchronized_native"
    return context


def bind_core_acceptance(
    review: CalibrationReview,
    *,
    result_scope: CalibrationScope,
    result_id: str,
    result_sha256: str,
    config_sha256: str,
    request_sha256: str,
    core_status: str,
) -> CalibrationReview:
    """Bind only evidence from an exact matching completed core request.

    Callers obtain these identities from immutable RunResult provenance, never
    from current widget values or an accepted-looking status label.
    """
    if result_scope != review.scope or config_sha256 != review.config_sha256:
        raise ValueError("Core evidence source/configuration does not match this calibration review")
    if request_sha256 != review.request_sha256():
        raise ValueError("Core evidence belongs to another calibration request")
    acceptance = CalibrationAcceptance(result_id, result_sha256, request_sha256, config_sha256, core_status)
    return replace(review, acceptance=acceptance)


def calibration_evidence_for_trial(result: Any, trial_id: str) -> tuple[Mapping, str, Mapping]:
    """Read actual per-trial core evidence; never infer success from inclusion.

    Old results and previews can only certify their active trial. New committed
    results carry a separate calibration outcome for every computed trial.
    """
    from cervical_imu_lab.services.models import RunMode

    outcomes = result.diagnostics.get("calibration_by_trial", {})
    contexts = result.context.get("calibration_by_trial", {})
    if (
        getattr(result, "mode", None) == RunMode.COMMITTED
        and isinstance(outcomes, Mapping) and trial_id in outcomes
    ):
        outcome = outcomes[trial_id]
        context = contexts.get(trial_id) if isinstance(contexts, Mapping) else None
        if isinstance(outcome, Mapping) and isinstance(context, Mapping):
            diagnostics = outcome.get("diagnostics", {})
            if isinstance(diagnostics, Mapping):
                return context, str(outcome.get("status", "")), diagnostics
        return {}, "", {}
    if result.diagnostics.get("active_trial") == trial_id:
        return (
            result.context.get("calibration", {}),
            str(result.diagnostics.get("calibration_status", "")),
            result.diagnostics.get("calibration", {}),
        )
    return {}, "", {}


def acceptance_matches_result(
    review: CalibrationReview, result: Any, *, result_sha256: str | None = None,
) -> bool:
    """Verify immutable evidence under its explicit, persisted provenance policy.

    A legacy binding records a local equivalence proof, not a scoped request hash
    claimed to have been produced by the old core. Its original context is intact.
    """
    from cervical_imu_lab.services.run_result_bundle import run_result_semantic_sha256

    acceptance = review.acceptance
    if acceptance is None:
        return False
    context, status, _ = calibration_evidence_for_trial(result, review.scope.trial_id)
    common = (
        str(result.run_id) == acceptance.result_id
        and (result_sha256 or run_result_semantic_sha256(result)) == acceptance.result_sha256
        and acceptance.request_sha256 == review.request_sha256()
        and acceptance.config_sha256 == review.config_sha256
        and result.source_hashes.get(review.scope.trial_id) == review.scope.source_sha256
        and status == acceptance.core_status
    )
    if acceptance.binding_origin == "legacy_exact_source_request_v1":
        context = result.context.get("calibration", {})
        return common and (
            result.diagnostics.get("active_trial") == review.scope.trial_id
            and result.diagnostics.get("calibration_status") == acceptance.core_status
            and review.thresholds is None
            and review.time_basis == "synchronized_native"
            and "scope" not in context
            and "review_request_sha256" not in context
            and context.get("request") == review.request
            and tuple(context.get("window_s", ())) == review.window_s
            and configuration_sha256(result.parameters) == review.config_sha256
        )
    return common and (
        context.get("scope") == asdict(review.scope)
        and context.get("review_request_sha256") == acceptance.request_sha256
        and context.get("config_sha256") == acceptance.config_sha256
    )


def bind_legacy_acceptance(
    review: CalibrationReview, result: Any, *, completed_fingerprint: str, verified_fingerprint: str,
) -> CalibrationReview:
    """Reference old core evidence only after caller verifies the old completed fact.

    The caller must also reverify current file bytes/raw input and the full current
    configuration before invoking this migration-only function.
    """
    from cervical_imu_lab.services.run_result_bundle import run_result_semantic_sha256

    _digest(completed_fingerprint, "completed_fingerprint")
    if completed_fingerprint != verified_fingerprint:
        raise ValueError("Legacy calibration completed review is not equivalent")
    acceptance = CalibrationAcceptance(
        result_id=str(result.run_id), result_sha256=run_result_semantic_sha256(result),
        request_sha256=review.request_sha256(), config_sha256=review.config_sha256 or "",
        core_status=str(result.diagnostics.get("calibration_status", "")),
        binding_origin="legacy_exact_source_request_v1",
        legacy_completion_fingerprint=completed_fingerprint,
    )
    bound = replace(review, acceptance=acceptance)
    if not acceptance_matches_result(bound, result):
        raise ValueError("Legacy core evidence does not match the exact native request/source/configuration")
    return bound


class CalibrationReviewStore:
    """Exact-key persistence; old source revisions remain historical, never fallback."""

    def __init__(self) -> None:
        self._reviews: dict[CalibrationScope, CalibrationReview] = {}
        self.legacy_unbound: list[dict[str, Any]] = []

    def get(self, scope: CalibrationScope) -> CalibrationReview | None:
        return self._reviews.get(scope)

    def set(self, review: CalibrationReview) -> None:
        self._reviews[review.scope] = review

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "reviews": [review.to_dict() for review in self._reviews.values()],
            "legacy_unbound": json.loads(json.dumps(self.legacy_unbound, allow_nan=False)),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> CalibrationReviewStore:
        if value.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("Unsupported calibration review store schema")
        store = cls()
        for item in value.get("reviews", []):
            review = CalibrationReview.from_dict(item)
            if store.get(review.scope) is not None:
                raise ValueError("Duplicate calibration review scope")
            store.set(review)
        store.legacy_unbound = json.loads(json.dumps(value.get("legacy_unbound", []), allow_nan=False))
        return store

    def migrate_legacy(
        self,
        context: Mapping[str, Any],
        *,
        proven_scope: CalibrationScope | None,
        config_sha256: str | None = None,
    ) -> CalibrationReview | None:
        """Migrate only with caller-proven unique historical source/trial identity.

        Legacy adapter window values were native timestamps, despite UI labels.
        A legacy status badge is not acceptance evidence. Ambiguous records are
        retained but never applied. No existing exact-key review is overwritten.
        """
        historical = json.loads(json.dumps(canonicalize(context), allow_nan=False))
        embedded_scope = context.get("scope")
        if embedded_scope is not None:
            try:
                identity = CalibrationScope(**embedded_scope)
            except (TypeError, ValueError):
                identity = None
            if identity != proven_scope:
                proven_scope = None
        if proven_scope is None or self.get(proven_scope) is not None:
            self.legacy_unbound.append(
                {
                    "context": historical,
                    "unavailable_reason": (
                        "Legacy trial/source identity is ambiguous or a review already exists; "
                        "explicit review is required."
                    ),
                }
            )
            return None
        try:
            review = CalibrationReview(
                scope=proven_scope,
                window_s=context.get("window_s", (0.0, 0.5)),
                request=str(context.get("request", "not_requested")),
                time_basis="synchronized_native",
                config_sha256=config_sha256,
            )
            review = edit_review(review)
        except (TypeError, ValueError):
            self.legacy_unbound.append(
                {
                    "context": historical,
                    "unavailable_reason": (
                        "Legacy calibration context is invalid; explicit review is required."
                    ),
                }
            )
            return None
        self.set(review)
        return review
