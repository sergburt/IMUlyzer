"""Deterministic, cancellable orchestration for offline IMU comparisons.

Estimator implementations plug in through :class:`ComparisonExecutionAdapter`.
The runner owns ordering, readiness, attempt preservation, cache discipline, and
failure/missingness semantics; it never substitutes one branch for another.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from hashlib import sha256
from threading import Event, Lock
from time import perf_counter
from types import MappingProxyType
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from .comparison_specs import (
    AlgorithmConfiguration,
    ComparisonManifest,
    EvidenceInventory,
    canonical_sha256,
    preflight_manifest,
)

ProgressCallback = Callable[[float, str], None]


class AttemptStatus(StrEnum):
    COMPLETED = "completed"
    CACHED = "cached"
    MISSING = "missing"
    FAILED = "failed"
    CANCELLED = "cancelled"
    NOT_ATTEMPTED_CANCELLED = "not_attempted_cancelled"


class RunState(StrEnum):
    COMPLETE = "complete"
    COMPLETE_WITH_FAILURES = "complete_with_failures_or_missingness"
    CANCELLED = "cancelled"


class ComparisonMissingData(RuntimeError):
    """Adapter signal that required observations are unavailable, not failed."""


class ComparisonCancelled(RuntimeError):
    """Adapter signal that it observed the cancellation event."""


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("comparison metadata must use null, not NaN or infinity")
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"comparison metadata contains unsupported {type(value).__name__}")


class _FrozenMetadata(dict):
    """Owned JSON-compatible subtree; ordinary callers cannot mutate it."""

    def _immutable(self, *_args, **_kwargs):
        raise TypeError("comparison metadata is immutable")

    __setitem__ = __delitem__ = clear = pop = popitem = setdefault = update = __ior__ = _immutable


def freeze_shared_metadata(value: Any) -> Any:
    """Copy/validate once, then share only subtrees frozen by this function.

    Tuples and dict subclasses preserve the existing canonical JSON contract.
    Caller-owned dicts, lists and mapping proxies are never trusted aliases.
    """
    if type(value) is _FrozenMetadata:
        return value
    if isinstance(value, np.generic):
        return freeze_shared_metadata(value.item())
    if isinstance(value, Mapping):
        return _FrozenMetadata({str(key): freeze_shared_metadata(item) for key, item in value.items()})
    if isinstance(value, (tuple, list)):
        return tuple(freeze_shared_metadata(item) for item in value)
    return _jsonable(value)


def _freeze_metadata(value: Mapping[str, Any]) -> Mapping[str, Any]:
    return freeze_shared_metadata(value)


class _ImmutableResultArray(np.ndarray):
    """Prevent descriptor edits as well as data writes on published results."""

    def __setattr__(self, name, value):
        if name in {"shape", "dtype", "strides", "data"}:
            raise TypeError("comparison result array descriptors are immutable")
        super().__setattr__(name, value)

    def resize(self, *_args, **_kwargs):
        raise TypeError("comparison result arrays cannot be resized")


def _readonly_arrays(values: Mapping[str, NDArray[Any]]) -> Mapping[str, NDArray[Any]]:
    output: dict[str, NDArray[Any]] = {}
    for name, value in values.items():
        clean_name = str(name).strip()
        if not clean_name or clean_name in output:
            raise ValueError("comparison array names must be non-empty and unique")
        array = np.asarray(value)
        if array.dtype.hasobject:
            raise TypeError("comparison outputs never permit object/pickle arrays")
        # Bytes-backed storage cannot be made writable again with setflags().
        # This ownership boundary makes the memoized scientific digest safe.
        array = (np.frombuffer(array.tobytes(order="C"), dtype=array.dtype)
                 .reshape(array.shape).view(_ImmutableResultArray))
        output[clean_name] = array
    return MappingProxyType(output)


def _array_descriptor(array: NDArray[Any]) -> dict[str, Any]:
    contiguous = np.ascontiguousarray(array)
    return {
        "dtype": contiguous.dtype.str,
        "shape": list(contiguous.shape),
        "bytes_sha256": sha256(contiguous.tobytes(order="C")).hexdigest(),
        "nbytes": int(contiguous.nbytes),
    }


@dataclass(frozen=True, slots=True, eq=False)
class AttemptOutput:
    arrays: Mapping[str, NDArray[Any]]
    metadata: Mapping[str, Any] = field(default_factory=dict)
    valid_observation_count: int = 0
    missing_observation_count: int = 0
    _output_digest: str | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.valid_observation_count < 0 or self.missing_observation_count < 0:
            raise ValueError("observation counts cannot be negative")
        object.__setattr__(self, "arrays", _readonly_arrays(self.arrays))
        object.__setattr__(self, "metadata", _freeze_metadata(self.metadata))

    @property
    def nbytes(self) -> int:
        return sum(int(item.nbytes) for item in self.arrays.values())

    @property
    def output_sha256(self) -> str:
        if self._output_digest is not None:
            return self._output_digest
        digest = canonical_sha256(
            {
                "metadata": dict(self.metadata),
                "valid_observation_count": self.valid_observation_count,
                "missing_observation_count": self.missing_observation_count,
                "arrays": {
                    name: _array_descriptor(array) for name, array in sorted(self.arrays.items())
                },
            }
        )
        object.__setattr__(self, "_output_digest", digest)
        return digest


@dataclass(frozen=True, slots=True)
class ComparisonAttempt:
    ordinal: int
    total: int
    trial_id: str
    role: str
    configuration: AlgorithmConfiguration
    manifest_sha256: str

    def __post_init__(self) -> None:
        if self.ordinal < 0 or self.total <= 0 or self.ordinal >= self.total:
            raise ValueError("comparison attempt ordinal is outside its declared total")
        if self.role not in {"reference", "comparator"}:
            raise ValueError("comparison attempt role must be reference or comparator")
        if not self.trial_id.strip():
            raise ValueError("comparison attempt trial identifier is required")

    @property
    def attempt_sha256(self) -> str:
        return canonical_sha256(
            {
                "manifest_sha256": self.manifest_sha256,
                "trial_id": self.trial_id,
                "role": self.role,
                "configuration_sha256": self.configuration.configuration_sha256,
            }
        )

    @property
    def attempt_id(self) -> str:
        return f"IMUATT-{self.attempt_sha256[:20]}"


@dataclass(frozen=True, slots=True, eq=False)
class AttemptRecord:
    attempt: ComparisonAttempt
    status: AttemptStatus
    runtime_seconds: float
    output: AttemptOutput | None = None
    message: str = ""
    exception_type: str = ""

    def __post_init__(self) -> None:
        if not math.isfinite(self.runtime_seconds) or self.runtime_seconds < 0.0:
            raise ValueError("attempt runtime must be finite and non-negative")
        has_output = self.output is not None
        if self.status in {AttemptStatus.COMPLETED, AttemptStatus.CACHED} and not has_output:
            raise ValueError("completed/cached attempts require an output")
        if self.status not in {AttemptStatus.COMPLETED, AttemptStatus.CACHED} and has_output:
            raise ValueError("failed, missing, or cancelled attempts cannot carry output")


@dataclass(frozen=True, slots=True, eq=False)
class ComparisonRunResult:
    manifest: ComparisonManifest
    state: RunState
    records: tuple[AttemptRecord, ...]
    runtime_seconds: float
    _scientific_digest: str | None = field(default=None, init=False, repr=False, compare=False)
    _execution_digest: str | None = field(default=None, init=False, repr=False, compare=False)
    _bundle_source: tuple[str, str] | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        records = tuple(self.records)
        expected = build_attempts(self.manifest)
        if len(records) != len(expected):
            raise ValueError("comparison result must preserve every planned attempt")
        if any(record.attempt != attempt for record, attempt in zip(records, expected, strict=True)):
            raise ValueError("comparison result attempt order differs from its locked manifest")
        if not math.isfinite(self.runtime_seconds) or self.runtime_seconds < 0.0:
            raise ValueError("comparison run runtime must be finite and non-negative")
        if any(
            item.status in {AttemptStatus.CANCELLED, AttemptStatus.NOT_ATTEMPTED_CANCELLED}
            for item in records
        ):
            derived_state = RunState.CANCELLED
        elif any(item.status in {AttemptStatus.FAILED, AttemptStatus.MISSING} for item in records):
            derived_state = RunState.COMPLETE_WITH_FAILURES
        else:
            derived_state = RunState.COMPLETE
        if self.state is not derived_state:
            raise ValueError(
                f"comparison run state {self.state.value} contradicts attempt states "
                f"({derived_state.value})"
            )
        object.__setattr__(self, "records", records)

    @property
    def completed_count(self) -> int:
        return sum(
            item.status in {AttemptStatus.COMPLETED, AttemptStatus.CACHED} for item in self.records
        )

    @property
    def failed_count(self) -> int:
        return sum(item.status is AttemptStatus.FAILED for item in self.records)

    @property
    def missing_count(self) -> int:
        return sum(item.status is AttemptStatus.MISSING for item in self.records)


def comparison_result_identity_sha256(result: ComparisonRunResult) -> str:
    """Return the stable numerical/evidence identity, excluding execution timing.

    Completed and cache-reused attempts are scientifically equivalent when their
    locked attempt and output identities match. Runtime remains integrity-bound
    in the exported execution receipt, but it cannot change this result identity.
    """

    if result._scientific_digest is not None:
        return result._scientific_digest
    records: list[dict[str, Any]] = []
    for record in result.records:
        available = record.status in {AttemptStatus.COMPLETED, AttemptStatus.CACHED}
        records.append(
            {
                "attempt_sha256": record.attempt.attempt_sha256,
                "state": "available" if available else record.status.value,
                "message": "" if available else record.message,
                "exception_type": "" if available else record.exception_type,
                "output_sha256": None if record.output is None else record.output.output_sha256,
            }
        )
    digest = canonical_sha256(
        {
            "schema": "cervical_imu_lab.imu_comparison_result_identity.v1",
            "manifest_sha256": result.manifest.manifest_sha256,
            "run_state": result.state.value,
            "records": records,
        }
    )
    object.__setattr__(result, "_scientific_digest", digest)
    return digest


class ComparisonExecutionAdapter(Protocol):
    """Estimator/reconstruction integration seam used by the offline runner."""

    def execute(
        self,
        attempt: ComparisonAttempt,
        cancel_event: Event,
        progress: ProgressCallback,
    ) -> AttemptOutput: ...


class BoundedAttemptCache:
    """Thread-safe in-memory LRU cache bounded by entry count and array bytes."""

    def __init__(self, *, max_entries: int = 64, max_bytes: int = 512 * 1024**2) -> None:
        if max_entries <= 0 or max_bytes <= 0:
            raise ValueError("cache bounds must be positive")
        self.max_entries = int(max_entries)
        self.max_bytes = int(max_bytes)
        self._entries: OrderedDict[str, AttemptOutput] = OrderedDict()
        self._bytes = 0
        self._lock = Lock()

    @property
    def size(self) -> int:
        with self._lock:
            return len(self._entries)

    @property
    def nbytes(self) -> int:
        with self._lock:
            return self._bytes

    def get(self, attempt_sha256: str) -> AttemptOutput | None:
        with self._lock:
            value = self._entries.pop(attempt_sha256, None)
            if value is None:
                return None
            self._entries[attempt_sha256] = value
            return value

    def put(self, attempt_sha256: str, output: AttemptOutput) -> bool:
        if output.nbytes > self.max_bytes:
            return False
        with self._lock:
            previous = self._entries.pop(attempt_sha256, None)
            if previous is not None:
                self._bytes -= previous.nbytes
            self._entries[attempt_sha256] = output
            self._bytes += output.nbytes
            while len(self._entries) > self.max_entries or self._bytes > self.max_bytes:
                _, removed = self._entries.popitem(last=False)
                self._bytes -= removed.nbytes
        return True


def build_attempts(manifest: ComparisonManifest) -> tuple[ComparisonAttempt, ...]:
    configurations = (("reference", manifest.reference),) + tuple(
        ("comparator", item) for item in manifest.comparators
    )
    total = len(manifest.scope.trial_ids) * len(configurations)
    # This identity includes the full frozen Processing/video evidence. Hashing
    # it in the inner loop reparsed/serialized that evidence once per attempt.
    manifest_sha256 = manifest.manifest_sha256
    attempts: list[ComparisonAttempt] = []
    for trial_id in manifest.scope.trial_ids:
        for role, configuration in configurations:
            attempts.append(
                ComparisonAttempt(
                    ordinal=len(attempts),
                    total=total,
                    trial_id=trial_id,
                    role=role,
                    configuration=configuration,
                    manifest_sha256=manifest_sha256,
                )
            )
    return tuple(attempts)


class OfflineComparisonRunner:
    """Execute one locked manifest in stable order without failover/substitution."""

    def __init__(
        self,
        adapter: ComparisonExecutionAdapter,
        *,
        cache: BoundedAttemptCache | None = None,
    ) -> None:
        self.adapter = adapter
        self.cache = cache

    def run(
        self,
        manifest: ComparisonManifest,
        inventory: EvidenceInventory,
        *,
        cancel_event: Event | None = None,
        progress: ProgressCallback | None = None,
        attempt_progress: Callable[[int, int, float | None], None] | None = None,
    ) -> ComparisonRunResult:
        report = progress or (lambda _value, _message: None)
        report(0.0, "Validating frozen study inputs")
        readiness = preflight_manifest(manifest, inventory)
        if not readiness.ready:
            codes = ", ".join(item.code for item in readiness.issues if item.severity.value == "error")
            raise ValueError(f"comparison manifest is not ready: {codes}")
        adapter_common_sha256 = getattr(self.adapter, "common_pipeline_sha256", None)
        if adapter_common_sha256 is None:
            raise ValueError("comparison adapter does not expose its frozen common-pipeline identity")
        if adapter_common_sha256 != manifest.common_pipeline.common_pipeline_sha256:
            raise ValueError("comparison adapter common pipeline differs from the locked manifest")
        validator = getattr(self.adapter, "validate_manifest", None)
        if validator is None:
            raise ValueError("comparison adapter does not implement manifest validation")
        validator(manifest)
        cancellation = cancel_event or Event()
        attempts = build_attempts(manifest)
        records: list[AttemptRecord] = []
        run_started = perf_counter()
        cancelled = False

        def counts():
            if attempt_progress is None:
                return
            measured = [record.runtime_seconds for record in records
                        if record.status is AttemptStatus.COMPLETED]
            done = sum(record.status in {AttemptStatus.COMPLETED, AttemptStatus.CACHED,
                                         AttemptStatus.MISSING, AttemptStatus.FAILED}
                       for record in records)
            # Stage fractions are not wall-time estimates. Wait for three real
            # completed attempts, and never infer speed from cache hits.
            remaining = (sum(measured) / len(measured) * (len(attempts) - done)
                         if len(measured) >= 3 else None)
            attempt_progress(done, len(attempts), remaining)

        counts()
        for attempt in attempts:
            if cancelled or cancellation.is_set():
                cancelled = True
                records.append(
                    AttemptRecord(attempt, AttemptStatus.NOT_ATTEMPTED_CANCELLED, 0.0)
                )
                continue
            report(
                attempt.ordinal / len(attempts),
                f"Attempt {attempt.ordinal + 1}/{len(attempts)} · "
                f"{attempt.trial_id}: {attempt.configuration.configuration_id}",
            )
            cached = self.cache.get(attempt.attempt_sha256) if self.cache is not None else None
            if cached is not None:
                records.append(AttemptRecord(attempt, AttemptStatus.CACHED, 0.0, cached))
                counts()
                continue
            started = perf_counter()
            try:
                output = self.adapter.execute(
                    attempt,
                    cancellation,
                    lambda value, message, current=attempt: report(
                        (current.ordinal + max(0.0, min(1.0, value))) / len(attempts),
                        f"Attempt {current.ordinal + 1}/{len(attempts)} · "
                        f"{current.configuration.configuration_id} · {message}",
                    ),
                )
                if cancellation.is_set():
                    raise ComparisonCancelled(
                        "comparison cancelled after adapter completion before publication"
                    )
                if not isinstance(output, AttemptOutput):
                    raise TypeError("comparison adapter must return AttemptOutput")
                elapsed = perf_counter() - started
                records.append(AttemptRecord(attempt, AttemptStatus.COMPLETED, elapsed, output))
                if self.cache is not None:
                    self.cache.put(attempt.attempt_sha256, output)
            except ComparisonCancelled as exc:
                cancelled = True
                cancellation.set()
                records.append(
                    AttemptRecord(
                        attempt,
                        AttemptStatus.CANCELLED,
                        perf_counter() - started,
                        message=str(exc),
                    )
                )
            except ComparisonMissingData as exc:
                records.append(
                    AttemptRecord(
                        attempt,
                        AttemptStatus.MISSING,
                        perf_counter() - started,
                        message=str(exc),
                    )
                )
            except Exception as exc:  # adapter failures are preserved per attempt
                records.append(
                    AttemptRecord(
                        attempt,
                        AttemptStatus.FAILED,
                        perf_counter() - started,
                        message=str(exc),
                        exception_type=type(exc).__name__,
                    )
                )
            counts()
        if cancelled:
            state = RunState.CANCELLED
        elif any(
            item.status in {AttemptStatus.FAILED, AttemptStatus.MISSING} for item in records
        ):
            state = RunState.COMPLETE_WITH_FAILURES
        else:
            state = RunState.COMPLETE
        report(1.0, "Comparison run complete" if not cancelled else "Comparison run cancelled")
        return ComparisonRunResult(
            manifest=manifest,
            state=state,
            records=tuple(records),
            runtime_seconds=perf_counter() - run_started,
        )


__all__ = [
    "AttemptOutput",
    "AttemptRecord",
    "AttemptStatus",
    "BoundedAttemptCache",
    "ComparisonAttempt",
    "ComparisonCancelled",
    "ComparisonExecutionAdapter",
    "ComparisonMissingData",
    "ComparisonRunResult",
    "OfflineComparisonRunner",
    "ProgressCallback",
    "RunState",
    "build_attempts",
    "comparison_result_identity_sha256",
]
