"""Real permanent-corpus adapter for the PySide6 workbench.

This module is the only bridge between the headless estimator and the UI data
contracts.  It never imports or calls the legacy web IMUlyzer algorithm.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, replace
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from threading import Event, RLock
from time import perf_counter
from typing import Any

import numpy as np

from cervical_imu_lab import __version__
from cervical_imu_lab.coordinate_frames import (
    physiological_frame_label,
    physiological_frame_metadata,
    physiological_positions_xy,
    reflect_signed_planar,
    reflect_xy,
)
from cervical_imu_lab.domain import AnalysisConfig, SensorGeometry, TrialAnalysis
from cervical_imu_lab.estimation.curve import CurveConfig, estimate_external_curves
from cervical_imu_lab.estimation.geometry_providers import (
    EXPECTED_SENSOR_IDS,
    DirectGeometryProvider,
    GeometryProvider,
    VideoHolderGeometryProvider,
    WorkbookGeometryProvider,
)
from cervical_imu_lab.estimation.pipeline import analyze_estimator_from_shared, analyze_trial
from cervical_imu_lab.estimation.scientific_array_contract import (
    normalized_continuous_quaternions,
    reconstructed_tangent_change_deg,
)
from cervical_imu_lab.io.alignment import STANDARD_GRAVITY_M_S2
from cervical_imu_lab.services import (
    ComputationCancelled,
    EvidenceTier,
    ParameterSpec,
    RunMode,
    RunRequest,
    RunResult,
    TrialRecord,
    canonical_parameter_values,
)

_DIRECTION_DISPLAY = {
    "extension_to_flexion": "E-to-F",
    "flexion_to_extension": "F-to-E",
}


def _plain(value: Any) -> Any:
    """Convert immutable/numpy domain values to JSON-compatible structures."""

    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(item) for item in value]
    if hasattr(value, "value"):
        return value.value
    return value


class CorpusWorkbenchAdapter:
    """Execute the new estimator against the immutable 22-trial corpus."""

    name = "Causal VQF 6-D + C7-relative spatial tangent integration"

    def __init__(
        self,
        repo_root: str | Path,
        *,
        app_root: str | Path | None = None,
        geometry_provider: GeometryProvider | SensorGeometry | None = None,
    ) -> None:
        self.repo_root = Path(repo_root).expanduser().resolve()
        self.app_root = (
            Path(app_root).expanduser().resolve()
            if app_root is not None
            else Path(__file__).resolve().parents[2]
        )
        self.manifest_path = self.app_root / "config" / "trials.json"
        self.geometry_path = self.repo_root / "measurments" / "csv" / "initial_coordinates.xlsx"
        if not self.manifest_path.is_file():
            raise FileNotFoundError(f"corpus manifest is missing: {self.manifest_path}")
        self._manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        self._entries = {item["trial_id"]: item for item in self._manifest["trials"]}
        self._trial_order = tuple(item["trial_id"] for item in self._manifest["trials"])
        if len(self._entries) != 22 or len(self._trial_order) != 22:
            raise ValueError("permanent corpus manifest must contain exactly 22 unique trials")
        self._specs = self._parameter_specs()
        self._records = self._build_trial_records()
        self._cache: dict[tuple[str, AnalysisConfig, str], TrialAnalysis] = {}
        self._cache_lock = RLock()
        selected_provider = (
            WorkbookGeometryProvider(self.geometry_path) if geometry_provider is None else geometry_provider
        )
        self.set_geometry_provider(selected_provider)

    def get_geometry_provider(self) -> GeometryProvider:
        """Return the immutable provider snapshot currently selected for runs."""

        with self._cache_lock:
            return self._geometry_provider

    def set_geometry_provider(self, provider: GeometryProvider | SensorGeometry) -> None:
        """Switch initial geometry explicitly and invalidate stale estimator results."""

        if isinstance(provider, SensorGeometry):
            supplied_geometry = provider
            provider = DirectGeometryProvider(supplied_geometry)
            source_path = str(supplied_geometry.source_path)
            if source_path:
                try:
                    source = Path(source_path).expanduser()
                    if (
                        source.suffix.lower() in {".xlsx", ".xlsm", ".xls"}
                        and source.is_file()
                        and source.resolve() == self.geometry_path.resolve()
                    ):
                        workbook = WorkbookGeometryProvider(source)
                        workbook_geometry = workbook.get_geometry()
                        if (
                            supplied_geometry.coordinates == workbook_geometry.coordinates
                            and supplied_geometry.base_sensor_id == workbook_geometry.base_sensor_id
                            and supplied_geometry.source_sha256 == workbook_geometry.source_sha256
                        ):
                            provider = workbook
                except (OSError, ValueError):
                    # An explicit in-memory geometry remains valid even if its
                    # descriptive source path no longer resolves to a workbook.
                    pass
        if not isinstance(provider, GeometryProvider):
            raise TypeError("geometry provider must implement the explicit GeometryProvider contract")
        geometry = provider.get_geometry(base_sensor_id="S8")
        if set(geometry.sensor_ids) != set(EXPECTED_SENSOR_IDS) or len(geometry.sensor_ids) != 8:
            raise ValueError("corpus initial geometry must explicitly contain exactly sensors S1-S8")
        if geometry.base_sensor_id != "S8" or geometry.units != "mm":
            raise ValueError("corpus initial geometry must be metric with S8/C7 as its base")
        with self._cache_lock:
            self._geometry_provider = provider
            self._cache.clear()

    def reset_geometry_provider(self) -> None:
        """Restore the audited workbook provider without requiring an app restart."""

        self.set_geometry_provider(WorkbookGeometryProvider(self.geometry_path))

    def use_video_geometry(
        self,
        centers_mm_by_sensor: Mapping[str, Sequence[float] | np.ndarray],
        *,
        metadata: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Apply S8-relative physiological holder centres already scaled in mm.

        The provider reflects +Y-cranial input into the estimator's native
        +Y-downward frame.  Existing displays/export reflect it back once.
        """

        provider = VideoHolderGeometryProvider.from_centers_mm(
            centers_mm_by_sensor,
            base_sensor_id="S8",
            source_metadata=metadata,
        )
        self.set_geometry_provider(provider)
        return provider.describe()

    def current_geometry_metadata(self) -> dict[str, Any]:
        """Return serializable, source-honest metadata for UI/export consumers."""

        provider = self.get_geometry_provider()
        metadata = provider.describe()
        metadata["source_hashes"] = provider.source_hashes()
        return metadata

    def parameter_specs(self) -> Sequence[ParameterSpec]:
        return self._specs

    def trial_records(self) -> Sequence[TrialRecord]:
        return self._records

    def inspect_calibration_input(self, trial_id: str) -> dict[str, Any]:
        """Read source and align raw channels for QC, without running any estimator.

        The returned sensor IDs are recorded channel IDs, not relabelled geometry
        assignments. Only alignment/padding diagnostics are established here;
        reading or drawing these samples never establishes calibration acceptance.
        """
        from cervical_imu_lab.io import load_delsys_csv
        from cervical_imu_lab.io.alignment import align_inertial_channels

        if trial_id not in self._entries:
            raise ValueError(f"unknown calibration trial: {trial_id}")
        entry = self._entries[trial_id]["source_csv"]
        path = self.repo_root / entry["path"]
        recording = load_delsys_csv(path)
        if recording.source_sha256 != entry["sha256"]:
            raise ValueError(f"{trial_id}: source hash differs from the audited manifest")
        aligned = align_inertial_channels(recording)
        return {
            "trial_id": trial_id,
            "source_path": str(path),
            "source_sha256": recording.source_sha256,
            "native_time_s": aligned.time_s.copy(),
            "sensor_ids": tuple(aligned.sensor_ids),
            "acceleration_g": aligned.acceleration_m_s2.copy() / STANDARD_GRAVITY_M_S2,
            "angular_velocity_deg_s": np.rad2deg(aligned.angular_velocity_rad_s),
            "valid_mask": aligned.valid_mask.copy(),
            "diagnostics": _plain(aligned.diagnostics),
        }

    def inspect_trial_timing(self, trial_id):
        """Small source-stat-keyed cache for GUI duration labels, never RUN evidence."""
        entry = self._entries[trial_id]["source_csv"]
        stat = (self.repo_root / entry["path"]).stat()
        key = (trial_id, stat.st_size, stat.st_mtime_ns)
        cache = getattr(self, "_trial_timing_cache", {})
        if key not in cache:
            raw = self.inspect_calibration_input(trial_id)
            cache[key] = {"native_time_s": raw["native_time_s"], "source_sha256": raw["source_sha256"]}
            self._trial_timing_cache = cache
        return cache[key]

    def comparison_execution_adapter(self, *, evidence=None, common=None):
        """Return the explicit offline-comparison adapter for this corpus snapshot.

        The import remains local so the locked primary workbench protocol does
        not acquire comparison-only dependencies or mutate its numerical path.
        """

        from cervical_imu_lab.estimation.corpus_comparison import (
            CorpusComparisonExecutionAdapter,
        )

        return CorpusComparisonExecutionAdapter(
            repo_root=self.repo_root,
            entries=self._entries,
            geometry_provider=self.get_geometry_provider(),
            evidence=evidence,
            common=common,
            catalogue_sha256=sha256(self.manifest_path.read_bytes()).hexdigest(),
        )

    def comparison_source_digests(self, trial_ids: Sequence[str]) -> dict[str, str]:
        """Resolve manifest-registered source hashes without trusting UI paths."""

        unknown = set(trial_ids) - set(self._entries)
        if unknown:
            raise ValueError(f"unknown comparison trials: {', '.join(sorted(unknown))}")
        output = {
            f"trial:{trial_id}": str(self._entries[trial_id]["source_csv"]["sha256"])
            for trial_id in trial_ids
        }
        output.update(
            {
                f"geometry:{name}": digest
                for name, digest in self.get_geometry_provider().source_hashes().items()
            }
        )
        output["manifest:trials.json"] = sha256(self.manifest_path.read_bytes()).hexdigest()
        return output

    def validate_comparison_inputs(
        self, trial_ids: Sequence[str], expected_sources: Mapping[str, str]
    ) -> None:
        """Recheck actual source bytes for an explicit Methods draft; never execute.

        A previously unavailable or changed recording cannot silently become the
        selected source revision. This gate is repeated at Check setup and Run.
        """
        from cervical_imu_lab.persistence.hashing import hash_file

        selected = tuple(trial_ids)
        if not selected or len(selected) != len(set(selected)) or set(expected_sources) != set(selected):
            raise ValueError("Methods source snapshot must cover exactly the selected unique trials")
        registered = self.comparison_source_digests(selected)
        for trial_id in selected:
            expected = expected_sources[trial_id]
            if not expected or registered[f"trial:{trial_id}"] != expected:
                raise ValueError(
                    f"{trial_id}: selected source identity is missing or stale; refresh explicitly"
                )
            path = self.repo_root / self._entries[trial_id]["source_csv"]["path"]
            if not path.is_file() or hash_file(path) != expected:
                raise ValueError(f"{trial_id}: source bytes are unavailable or changed; Check setup is stale")

    def comparison_code_identity(self) -> str:
        """Hash the executable comparison/orientation/reconstruction source set."""

        relative_paths = (
            "core_adapter.py",
            "domain/models.py",
            "coordinate_frames.py",
            "io/delsys.py",
            "io/alignment.py",
            "calibration/static.py",
            "calibration/functional_axis.py",
            "estimation/orientation.py",
            "estimation/curve.py",
            "estimation/geometry_providers.py",
            "estimation/comparison_specs.py",
            "estimation/comparison_runner.py",
            "estimation/corpus_comparison.py",
            "estimation/scientific_array_contract.py",
            "persistence/comparison_bundle.py",
            "services/methods_evidence.py",
            "services/methods_study.py",
            "services/processing_geometry.py",
            "video/trial_alignment.py",
            "video/synchronization.py",
            "video/geometry_policy.py",
            "validation/qc.py",
        )
        digest = sha256()
        package_root = Path(__file__).resolve().parent
        for relative in relative_paths:
            path = package_root / relative
            if not path.is_file():
                raise FileNotFoundError(f"comparison code source is missing: {path}")
            payload = path.read_bytes()
            digest.update(relative.encode("utf-8"))
            digest.update(b"\0")
            digest.update(sha256(payload).digest())
        from importlib.metadata import PackageNotFoundError, version

        for distribution in ("numpy", "scipy", "vqf"):
            try:
                dependency_version = version(distribution)
            except PackageNotFoundError:
                dependency_version = "UNAVAILABLE"
            digest.update(f"dependency:{distribution}".encode())
            digest.update(b"\0")
            digest.update(dependency_version.encode())
        return digest.hexdigest()

    def compute(
        self,
        request: RunRequest,
        cancel_event: Event,
        progress,
    ) -> RunResult:
        from cervical_imu_lab.services.estimator_branches import BRANCH_METHODS, pack_estimator_branches

        request = self._capture_video_alignment(request, cancel_event, progress)
        from cervical_imu_lab.services.video_trial_geometry import FALLBACK_POLICIES, freeze_trial_geometries

        geometry_trials = ((request.active_trial,) if request.mode is RunMode.PREVIEW else
                           tuple(dict.fromkeys((*request.selected_trials, request.active_trial))))
        if request.context.get("processing_geometry_policy") in FALLBACK_POLICIES:
            from cervical_imu_lab.services.processing_geometry import capture_geometry

            context = _plain(request.context)
            context.setdefault("processing_workbook_geometry", capture_geometry(
                WorkbookGeometryProvider(self.geometry_path)))
            context["processing_trial_series"] = {
                trial: self._entries[trial]["series_id"] for trial in geometry_trials}
            request = replace(request, context=context)
        request = replace(request, context=freeze_trial_geometries(
            _plain(request.context), geometry_trials,
            {trial: self._entries[trial]["movement"]["direction_label"] for trial in geometry_trials}))
        selection = request.context.get("processing_estimators")
        if selection is None:
            return self._compute_single(request, cancel_event, progress)
        ids = tuple(dict.fromkeys(selection.get("selected", ())))
        primary = selection.get("primary")
        if not ids or primary not in ids or any(key not in BRANCH_METHODS for key in ids):
            raise ValueError("Select estimators and a primary estimator from that selection")
        ids = (primary, *(key for key in ids if key != primary))
        results, failures = {}, {}
        for index, key in enumerate(ids):
            self._checkpoint(cancel_event)
            child = replace(
                request,
                parameters={**request.parameters, "orientation_method": BRANCH_METHODS[key]},
                context={**request.context, "estimator_branch_id": key},
            )
            try:
                results[key] = self._compute_single(
                    child,
                    cancel_event,
                    lambda fraction, message, i=index, label=key: progress(
                        (i + fraction) / len(ids), f"{label}: {message}"
                    ),
                )
            except ComputationCancelled:
                raise
            except Exception as exc:
                if key == primary:
                    raise
                failures[key] = f"{type(exc).__name__}: {exc}"
            self._checkpoint(cancel_event)
        result = pack_estimator_branches(primary, results, failures)
        # Selection is part of RUN identity even when primary parameters match.
        suffix = sha256(json.dumps(selection, sort_keys=True).encode()).hexdigest()[:8]
        return replace(result, run_id=f"{result.run_id}-{suffix}")

    def _capture_video_alignment(self, request, cancel_event, progress):
        """Freeze once before branch execution; all source inspection is on the worker."""
        from cervical_imu_lab.video.trial_alignment import capture_alignment, draft_segment, inspect_video

        draft = request.context.get("video_alignment_draft")
        if draft is None:
            return request  # Historical/programmatic requests keep their explicit context.
        draft = _plain(draft)
        # Resolve untouched trials' sources without borrowing another trial's start.
        try:
            from cervical_imu_lab.video.io import discover_corpus_videos

            discovered = discover_corpus_videos(self.repo_root)
        except ImportError:
            discovered = {}
        for series, path in discovered.items():
            draft.setdefault("sources", {}).setdefault(series, str(path))
        selected = ((request.active_trial,) if request.mode is RunMode.PREVIEW
                    else tuple(dict.fromkeys(request.selected_trials)))
        records = {}
        for trial in selected:
            self._checkpoint(cancel_event)
            segment = draft_segment(draft, trial)
            if segment is None:
                continue  # IMU-only processing remains supported.
            progress(0.0, f"Validating shared video alignment: {trial}")
            source, start, legacy = segment
            raw = self.inspect_calibration_input(trial)
            records[trial] = capture_alignment(
                trial, raw["native_time_s"], raw["source_sha256"], start, inspect_video(source),
                legacy=legacy.get("legacy_segment"),
            )
        context = _plain(request.context)
        context.pop("video_alignment_draft", None)
        context["trial_video_alignments"] = records
        snapshot = context.get("processing_geometry")
        if snapshot and snapshot["source_kind"] == "video_holder_geometry":
            from cervical_imu_lab.services.processing_geometry import bind_geometry_alignment

            context["processing_geometry"] = bind_geometry_alignment(snapshot, records)
        return replace(request, context=context)

    def _compute_single(self, request: RunRequest, cancel_event: Event, progress) -> RunResult:
        started = perf_counter()
        request = replace(request, parameters={**request.parameters, "compute_uncertainty": True})
        values = canonical_parameter_values(self._specs, request.parameters)
        self._validate_request(request)
        from cervical_imu_lab.services.processing_geometry import restore_geometry, validate_video_mapping

        snapshot = request.context.get("processing_geometry")
        geometry_provider = (
            restore_geometry(snapshot) if snapshot is not None else self.get_geometry_provider()
        )
        if snapshot is not None and geometry_provider.source_kind == "video_holder_geometry":
            validate_video_mapping(geometry_provider)
        geometry_metadata = geometry_provider.describe()
        selected = (
            (request.active_trial,)
            if request.mode is RunMode.PREVIEW
            else tuple(dict.fromkeys(request.selected_trials))
        )
        progress(0.01, "Validated corpus request and immutable manifest")
        analyses: dict[str, TrialAnalysis] = {}
        from cervical_imu_lab.services.video_trial_geometry import geometry_for_trial

        for index, trial_id in enumerate(selected):
            self._checkpoint(cancel_event)
            trial_geometry = geometry_for_trial(request.context, trial_id, geometry_provider)
            config = self._analysis_config(trial_id, request, values)
            analyses[trial_id] = self._analysis(trial_id, config, geometry_provider=trial_geometry)
            alignment = request.context.get("trial_video_alignments", {}).get(trial_id)
            if alignment is not None:
                from cervical_imu_lab.video.trial_alignment import validate_alignment

                validate_alignment(alignment, trial_id=trial_id,
                                   native_times=analyses[trial_id].aligned_imu.time_s,
                                   source_sha256=analyses[trial_id].recording.source_sha256,
                                   require_coverage=False)
            self._verify_manifest_hash(trial_id, analyses[trial_id], geometry_provider=trial_geometry)
            progress(
                0.03 + 0.72 * (index + 1) / len(selected),
                f"Estimated {trial_id} ({index + 1}/{len(selected)})",
            )

        self._checkpoint(cancel_event)
        active = analyses.get(request.active_trial)
        if active is None:
            active_config = self._analysis_config(request.active_trial, request, values)
            active_geometry = geometry_for_trial(request.context, request.active_trial, geometry_provider)
            active = self._analysis(request.active_trial, active_config, geometry_provider=active_geometry)
            self._verify_manifest_hash(request.active_trial, active, geometry_provider=active_geometry)
        active_geometry = geometry_for_trial(request.context, request.active_trial, geometry_provider)
        geometry_metadata = active_geometry.describe()
        progress(0.77, "Phase-normalizing external-angle changes")

        display_count = int(values["preview_phase_samples"])
        trial_series = {
            trial_id: self._phase_external_angle(analysis, trial_id, display_count)
            for trial_id, analysis in analyses.items()
        }
        if request.active_trial not in trial_series:
            trial_series[request.active_trial] = self._phase_external_angle(
                active, request.active_trial, display_count
            )

        # RunResult requires a shared length for playback and overlays.  Keep
        # active-trial playback at native duration while phase-resampling every
        # comparison curve onto the same number of samples.
        native_time = active.spline_curve.time_s - active.spline_curve.time_s[0]
        display_time = np.linspace(0.0, float(native_time[-1]), display_count)
        base_sensor_index = active.spline_curve.sensor_ids.index(active.spline_curve.base_sensor_id)
        positions_2d = physiological_positions_xy(
            _interpolate(native_time, active.spline_curve.points_mm, display_time),
            base_sensor_index,
        )
        positions = np.pad(positions_2d, ((0, 0), (0, 0), (0, 1)))
        tangent_change_deg = self._tangent_change_deg(active)
        orientations = _interpolate(native_time, tangent_change_deg, display_time)
        signal_series = self._signal_series(active, native_time, display_time)

        stack = np.stack(tuple(trial_series.values()), axis=0)
        median = np.median(stack, axis=0)
        pooled_repeatability_rms = float(np.sqrt(np.mean((stack - median) ** 2)))
        repeatability_rms, repeatability_strata = self._stratified_repeatability(trial_series)
        constraint = np.rad2deg(
            np.sqrt(
                np.mean(
                    (active.spline_curve.tangent_rad - active.discrete_curve.tangent_rad) ** 2,
                    axis=1,
                )
            )
        )
        constraint_display = _interpolate(native_time, constraint, display_time)
        signal_series["baseline–robust tangent difference"] = constraint_display

        baseline_positions_2d = physiological_positions_xy(
            _interpolate(native_time, active.discrete_curve.points_mm, display_time),
            base_sensor_index,
        )
        active_orientation_indexes = [
            active.orientation.sensor_ids.index(sensor) for sensor in active.spline_curve.sensor_ids
        ]
        active_quaternions = normalized_continuous_quaternions(
            active.orientation.quaternion_wxyz[:, active_orientation_indexes])
        arrays: dict[str, np.ndarray] = {
            "phase_fraction": np.linspace(0.0, 1.0, display_count),
            "baseline_positions_mm": np.pad(
                baseline_positions_2d,
                ((0, 0), (0, 0), (0, 1)),
            ),
            "curvature_rad_per_mm": reflect_signed_planar(
                _interpolate(native_time, active.spline_curve.curvature_rad_per_mm, display_time)
            ),
            "position_std_mm": np.pad(
                _interpolate(native_time, active.spline_curve.position_std_mm, display_time),
                ((0, 0), (0, 0), (0, 1)),
            ),
            "orientation_quaternion_wxyz": normalized_continuous_quaternions(_interpolate(
                native_time, active_quaternions, display_time
            )),
            "pairwise_repeatability_rms_deg": _pairwise_rms(stack),
        }
        for trial_id, analysis in analyses.items():
            trial_time = analysis.spline_curve.time_s - analysis.spline_curve.time_s[0]
            signals = self._signal_series(analysis, trial_time, trial_time)
            signals["baseline–robust tangent difference"] = np.rad2deg(np.sqrt(np.mean(
                (analysis.spline_curve.tangent_rad - analysis.discrete_curve.tangent_rad) ** 2, axis=1)))
            for name, signal in signals.items():
                arrays[f"trial_native_signal::{trial_id}::{name}"] = signal
            arrays[f"trial_functional_axes::{trial_id}"] = analysis.sagittal_calibration.axes_sensor_frame
            arrays[f"trial_functional_axis_explained_variance::{trial_id}"] = (
                analysis.sagittal_calibration.explained_variance
            )
            orientation_indexes = [
                analysis.orientation.sensor_ids.index(s) for s in analysis.spline_curve.sensor_ids]
            arrays[f"trial_native_orientation_valid::{trial_id}"] = (
                analysis.orientation.valid_mask[:, orientation_indexes])
            arrays[f"trial_native_quaternion_wxyz::{trial_id}"] = normalized_continuous_quaternions(
                analysis.orientation.quaternion_wxyz[:, orientation_indexes])
            arrays[f"trial_native_tangent_rad::{trial_id}"] = reflect_signed_planar(
                analysis.spline_curve.tangent_rad
            )
            arrays[f"trial_native_baseline_positions_mm::{trial_id}"] = physiological_positions_xy(
                analysis.discrete_curve.points_mm,
                0,
            )
            arrays[f"trial_native_time::{trial_id}"] = (
                analysis.spline_curve.time_s - analysis.spline_curve.time_s[0]
            )
            arrays[f"trial_native_external_angle::{trial_id}"] = self._external_angle_change_deg(analysis)
            trial_base_index = analysis.spline_curve.sensor_ids.index(analysis.spline_curve.base_sensor_id)
            arrays[f"trial_native_tangent_change_deg::{trial_id}"] = self._tangent_change_deg(analysis)
            arrays[f"trial_native_positions_mm::{trial_id}"] = physiological_positions_xy(
                analysis.spline_curve.points_mm,
                trial_base_index,
            )
            phase_tangent_deg, phase_positions_2d = self._phase_sensor_fields(
                analysis,
                trial_id,
                display_count,
            )
            arrays[f"trial_phase_tangent_change_deg::{trial_id}"] = phase_tangent_deg
            arrays[f"trial_phase_positions_mm::{trial_id}"] = phase_positions_2d
            endpoint_positions_2d = physiological_positions_xy(
                analysis.spline_curve.points_mm[[0, -1]],
                trial_base_index,
            )
            arrays[f"trial_endpoint_positions_mm::{trial_id}"] = np.pad(
                endpoint_positions_2d,
                ((0, 0), (0, 0), (0, 1)),
            )

        warnings = self._warnings(analyses, request, values, geometry_provider=geometry_provider)
        warnings.extend(dict.fromkeys(item["fallback_reason"] for item in
                        request.context.get("processing_geometry_sources", {}).values()
                        if item.get("fallback_reason")))
        if any(item["source_kind"] == "workbook" for item in
               request.context.get("processing_geometry_sources", {}).values()):
            warnings.append(f"Workbook fallback uses the selected {values['geometry_reference']} anchor; "
                            "video-sourced trials use their aligned Segment start.")
        sweep_metrics: dict[str, float | int | str] = {}
        if bool(values["run_smoothing_sweep"]) and request.mode is RunMode.COMMITTED:
            progress(0.82, "Running bounded smoothing sensitivity loop")
            sweep_arrays, sweep_metrics = self._smoothing_sweep(
                analyses,
                values,
                display_count,
                cancel_event,
                lambda fraction, message: progress(0.82 + 0.12 * fraction, message),
            )
            arrays.update(sweep_arrays)
            warnings.append(
                "The automated smoothing result is a corpus-internal sensitivity candidate, "
                "not an accuracy optimum."
            )
        elif bool(values["run_smoothing_sweep"]):
            warnings.append("Smoothing sweep is executed only for committed runs, not previews.")

        full_corpus = set(analyses) == set(self._trial_order)
        evidence = (
            EvidenceTier.CORPUS_REGRESSION_VERIFIED
            if request.mode is RunMode.COMMITTED
            and full_corpus
            and geometry_provider.source_kind == "workbook"
            else EvidenceTier.EXPLORATORY
        )
        source_hashes = {
            trial_id: analysis.recording.source_sha256 for trial_id, analysis in analyses.items()
        }
        source_hashes.update(geometry_provider.source_hashes())
        for trial, frozen in request.context.get("processing_geometry_by_trial", {}).items():
            source_hashes[f"video_trial_geometry:{trial}"] = frozen["snapshot_sha256"]
        source_hashes["trials.json"] = sha256(self.manifest_path.read_bytes()).hexdigest()
        parameter_payload = json.dumps(values, sort_keys=True, separators=(",", ":"))
        calibration_payload = json.dumps(
            request.context.get("calibration_by_trial", request.context.get("calibration", {})),
            sort_keys=True, separators=(",", ":")
        )
        run_digest = sha256(
            (
                request.active_trial
                + parameter_payload
                + calibration_payload
                + json.dumps(request.context.get("trial_video_alignments", {}), sort_keys=True)
                + "".join(sorted(source_hashes.values()))
            ).encode()
        ).hexdigest()[:10]
        run_id = (
            f"PREVIEW-G{request.generation_id}-{run_digest}"
            if request.mode is RunMode.PREVIEW
            else f"RUN-{request.requested_at.astimezone(UTC):%Y%m%d-%H%M%S}-{run_digest}"
        )
        native_frame = str(active.spline_curve.diagnostics["reference_frame"])
        frame = physiological_frame_label(native_frame)
        max_angle = float(np.max(np.abs(self._external_angle_change_deg(active))))
        calibration_mode = str(active.calibration.diagnostics.get("selection_mode", "automatic"))
        assignment_diagnostics = active.aligned_imu.diagnostics
        diagnostics = {
            "scientific_array_contract": "cervical_imu_lab.processing_arrays.v2",
            "quantity_definitions": {
                "trial_phase_tangent_change_deg": "selected_reconstruction_tangent_change",
                "quaternion_sensor_order": "sensor_ids",
                "quaternion_normalization": "unit_norm_continuous_sign_inside_valid_runs",
            },
            "sensor_ids": list(active.spline_curve.sensor_ids),
            "playback_origin": {
                "sensor_id": active.spline_curve.base_sensor_id,
                "sensor_index": base_sensor_index,
                "coordinates_mm": [0.0, 0.0, 0.0],
                "policy": (
                    "base position is subtracted at every playback sample, then native Y is "
                    "reflected to physiological +Y cranial"
                ),
            },
            "output_coordinate_frame": physiological_frame_metadata(
                active.spline_curve.base_sensor_id,
                native_frame,
            ),
            "model_source": ("mixed" if len({item["source_kind"] for item in
                             request.context.get("processing_geometry_sources", {}).values()}) > 1
                             else active_geometry.source_kind),
            "initial_geometry": geometry_metadata,
            "initial_geometry_by_trial": {
                trial: frozen["metadata"] for trial, frozen in
                request.context.get("processing_geometry_by_trial", {}).items()},
            "sensor_assignment_mode": str(assignment_diagnostics["sensor_assignment_mode"]),
            "recorded_sensor_ids": list(assignment_diagnostics["recorded_sensor_ids"]),
            "assigned_geometry_sensor_ids": list(assignment_diagnostics["assigned_geometry_sensor_ids"]),
            "recorded_to_geometry_sensor_id": _plain(
                assignment_diagnostics["recorded_to_geometry_sensor_id"]
            ),
            "geometry_to_recorded_sensor_id": _plain(
                assignment_diagnostics["geometry_to_recorded_sensor_id"]
            ),
            "sensor_assignment": _plain(assignment_diagnostics["sensor_assignment"]),
            "time_or_motion_direction_reversed": bool(
                assignment_diagnostics["time_or_motion_direction_reversed"]
            ),
            "active_trial": request.active_trial,
            "selected_trials": list(analyses),
            "full_corpus_processed": full_corpus,
            "calibration_status": f"accepted_{calibration_mode}",
            "calibration": {
                **_plain(active.calibration.diagnostics),
                "sensor_ids": list(active.calibration.sensor_ids),
            },
            "calibration_by_trial": {
                trial_id: {
                    "status": "accepted_" + str(
                        analysis.calibration.diagnostics.get("selection_mode", "automatic")
                    ),
                    "diagnostics": {
                        **_plain(analysis.calibration.diagnostics),
                        "sensor_ids": list(analysis.calibration.sensor_ids),
                    },
                }
                for trial_id, analysis in analyses.items()
            },
            "quality_control": {
                "accepted": active.qc.accepted,
                "metrics": _plain(active.qc.metrics),
                "flags": [asdict(flag) for flag in active.qc.flags],
            },
            "functional_axis": _plain(active.sagittal_calibration.diagnostics),
            "functional_axis_explained_variance": active.sagittal_calibration.explained_variance.tolist(),
            "orientation": _plain(active.orientation.diagnostics),
            "curve": _plain(active.spline_curve.diagnostics),
            "sensitivity": (
                {
                    "rms_effect_mm": _plain(active.sensitivity.rms_effect_mm),
                    "perturbations": _plain(active.sensitivity.perturbations),
                    "interpretation": active.sensitivity.interpretation,
                }
                if active.sensitivity is not None
                else {}
            ),
            "comparison_transform": (
                "Every F-to-E trace is reversed in time after source-dependent geometry anchoring; "
                "all trial_series therefore run extension-to-flexion on linear phase."
            ),
            "repeatability_policy": (
                "Primary repeatability is calculated within experiment-series and gross-direction "
                "strata; pooled dispersion is retained separately."
            ),
            "repeatability_by_stratum": repeatability_strata,
            "reference_status": "absent",
            "video_status": (
                "holder-geometry-referenced initializer; not independent optical ground truth"
                if geometry_provider.source_kind == "video_holder_geometry"
                else "context/approximate event mapping; not synchronized metric truth"
            ),
            "compute_environment": _plain(active.provenance.environment),
            "per_trial_summary": {
                trial_id: self._trial_summary(trial_id, analysis) for trial_id, analysis in analyses.items()
            },
            "per_trial_sensor_ids": {
                trial_id: list(analysis.spline_curve.sensor_ids) for trial_id, analysis in analyses.items()
            },
        }
        all_explained_variance = np.concatenate(
            [analysis.sagittal_calibration.explained_variance for analysis in analyses.values()]
        )
        all_external_angles = {
            trial_id: self._external_angle_change_deg(analysis) for trial_id, analysis in analyses.items()
        }
        metrics: dict[str, float | int | str] = {
            "repeatability_rms_deg": repeatability_rms,
            "pooled_repeatability_rms_deg": pooled_repeatability_rms,
            "constraint_rms_deg": float(np.sqrt(np.mean(constraint**2))),
            "peak_external_angle_deg": max_angle,
            "selected_trial_count": len(analyses),
            "converged": "yes",
            "compute_ms": round((perf_counter() - started) * 1000.0, 2),
            "minimum_functional_axis_explained_variance": float(np.min(all_explained_variance)),
            "median_functional_axis_explained_variance": float(np.median(all_explained_variance)),
            "qc_accepted_trial_count": sum(analysis.qc.accepted for analysis in analyses.values()),
            "fallback_trial_count": sum(
                bool(analysis.orientation.diagnostics.get("fallback_used")) for analysis in analyses.values()
            ),
            "corpus_peak_external_angle_deg": float(
                max(np.max(np.abs(values)) for values in all_external_angles.values())
            ),
            "maximum_playback_base_offset_mm": float(
                np.max(np.linalg.norm(positions[:, base_sensor_index], axis=1))
            ),
        }
        metrics.update(sweep_metrics)
        for trial, alignment in request.context.get("trial_video_alignments", {}).items():
            if alignment["status"] != "covered":
                warnings.append(f"{trial}: video alignment unavailable: {alignment['reason']}")
        progress(1.0, "Real corpus result ready")
        result = RunResult(
            generation_id=request.generation_id,
            run_id=run_id,
            mode=request.mode,
            evidence_tier=evidence,
            algorithm_name=f"{active.orientation.method} · functional-axis spatial tangent-chain",
            algorithm_version=__version__,
            frame=frame,
            position_unit="mm",
            angle_unit="deg",
            time_s=display_time,
            positions=positions,
            orientations_deg=orientations,
            signal_series=signal_series,
            trial_series=trial_series,
            metrics=metrics,
            diagnostics=diagnostics,
            parameters=values,
            context={
                **_plain(request.context),
                "trial_processing_evidence": {
                    trial_id: self._processing_evidence(
                        analysis, self._analysis_config(trial_id, request, values)
                    )
                    for trial_id, analysis in analyses.items()
                },
            },
            warnings=tuple(dict.fromkeys(warnings)),
            arrays=arrays,
            source_hashes=source_hashes,
            completed_at=datetime.now(UTC),
        )
        return self._mask_branch_validity(result, analyses, request.active_trial)

    def _mask_branch_validity(self, result, analyses, active_trial):
        """Never expose placeholder orientations or interpolate through invalid spans."""
        arrays = dict(result.arrays)
        series = dict(result.trial_series)
        summaries = {
            key: dict(value) for key, value in result.diagnostics.get("per_trial_summary", {}).items()
        }
        coverage = {}
        for trial_id, analysis in analyses.items():
            valid = np.all(analysis.orientation.valid_mask, axis=1)
            reference = int(analysis.spline_curve.diagnostics["curve_reference_index"])
            interpolated = analysis.spline_curve.diagnostics.get("curve_reference_interpolated", False)
            if not valid[reference] or (interpolated and not valid[reference - 1]):
                raise ValueError(
                    f"{trial_id}: reconstruction reference is outside valid orientation evidence"
                )
            coverage[trial_id] = {"valid_frames": int(valid.sum()), "total_frames": len(valid)}
            if not valid.all() and trial_id in summaries:
                summary = summaries[trial_id]
                summary["orientation_coverage"] = coverage[trial_id]
                summary["derived_summary_status"] = "unavailable: incomplete orientation coverage"
                for key in (
                    "peak_external_angle_change_deg",
                    "extension_to_flexion_phase_endpoint_deg",
                    "peak_tip_displacement_from_reference_mm",
                    "peak_reported_tip_position_std_mm",
                ):
                    summary[key] = float("nan")
                summary["signed_external_angle_range_deg"] = [float("nan"), float("nan")]
                summary["gross_direction_sign_consistent"] = None
                if not valid[[0, -1]].all():
                    for key in (
                        "recorded_endpoint_delta_xy_mm_by_sensor",
                        "endpoint_displacement_mm_by_sensor",
                    ):
                        summary[key] = {
                            sensor: (
                                [float("nan"), float("nan")] if isinstance(value, list) else float("nan")
                            )
                            for sensor, value in summary.get(key, {}).items()
                        }
            phase_valid = (
                valid[::-1]
                if self._entries[trial_id]["movement"]["direction_label"] == ("flexion_to_extension")
                else valid
            )
            display_valid = (
                np.interp(
                    np.linspace(0, 1, len(result.time_s)),
                    np.linspace(0, 1, len(valid)),
                    phase_valid.astype(float),
                )
                >= 1.0
            )
            for name, data in tuple(arrays.items()):
                if not (name.endswith(f"::{trial_id}") or
                        name.startswith(f"trial_native_signal::{trial_id}::")):
                    continue
                if name.startswith("trial_native_") and not name.startswith(
                    ("trial_native_time::", "trial_native_orientation_valid::")
                ):
                    data = np.asarray(data, dtype=float).copy()
                    data[~valid] = np.nan
                    arrays[name] = data
                elif name.startswith("trial_phase_"):
                    data = np.asarray(data, dtype=float).copy()
                    data[~display_valid] = np.nan
                    arrays[name] = data
                elif name.startswith("trial_endpoint_positions_mm::"):
                    data = np.asarray(data, dtype=float).copy()
                    data[~valid[[0, -1]]] = np.nan
                    arrays[name] = data
            series[trial_id] = np.where(display_valid, series[trial_id], np.nan)
        active = analyses.get(active_trial)
        if active is None:
            return result
        valid = np.all(active.orientation.valid_mask, axis=1)
        display_valid = (
            np.interp(
                result.time_s, active.orientation.time_s - active.orientation.time_s[0], valid.astype(float)
            )
            >= 1.0
        )

        def masked(value):
            value = np.asarray(value, dtype=float).copy()
            value[~display_valid] = np.nan
            return value

        for name in (
            "baseline_positions_mm",
            "curvature_rad_per_mm",
            "position_std_mm",
            "orientation_quaternion_wxyz",
        ):
            arrays[name] = masked(arrays[name])
        metrics = dict(result.metrics)
        warnings = list(result.warnings)
        if any(row["valid_frames"] != row["total_frames"] for row in coverage.values()):
            warnings.append(
                "Invalid orientation spans remain gaps; full-coverage summary metrics unavailable."
            )
            for key in metrics:
                if any(word in key for word in ("rms", "peak", "offset")):
                    metrics[key] = float("nan")
            arrays["pairwise_repeatability_rms_deg"] = _pairwise_rms(np.stack(tuple(series.values())))
        return replace(
            result,
            positions=masked(result.positions),
            orientations_deg=masked(result.orientations_deg),
            signal_series={name: masked(value) for name, value in result.signal_series.items()},
            arrays=arrays,
            trial_series=series,
            metrics=metrics,
            warnings=tuple(warnings),
            diagnostics={
                **result.diagnostics,
                "orientation_coverage": coverage,
                "per_trial_summary": summaries,
            },
        )

    def _analysis(
        self,
        trial_id: str,
        config: AnalysisConfig,
        *,
        geometry_provider: GeometryProvider | None = None,
    ) -> TrialAnalysis:
        provider = geometry_provider or self.get_geometry_provider()
        key = (trial_id, config, provider.cache_identity)
        with self._cache_lock:
            cached = self._cache.get(key)
        if cached is not None:
            return cached
        path = self.repo_root / self._entries[trial_id]["source_csv"]["path"]
        # Reuse frozen preparation across estimator branches, not merely repeat a
        # deterministic axis fit. Non-estimator settings must match exactly.
        shared_config = replace(config, orientation_method="auto", tau_acc_s=None)
        with self._cache_lock:
            shared = next(
                (
                    item
                    for (tid, cfg, geometry), item in self._cache.items()
                    if tid == trial_id
                    and geometry == provider.cache_identity
                    and replace(cfg, orientation_method="auto", tau_acc_s=None) == shared_config
                ),
                None,
            )
        analysis = (
            analyze_estimator_from_shared(shared, config)
            if shared is not None
            else analyze_trial(path, provider.get_geometry(base_sensor_id="S8"), config)
        )
        with self._cache_lock:
            self._cache[key] = analysis
        return analysis

    def _analysis_config(
        self,
        trial_id: str,
        request: RunRequest,
        values: Mapping[str, float | int | bool | str],
    ) -> AnalysisConfig:
        reference_mode = str(values["geometry_reference"])
        from cervical_imu_lab.services.processing_geometry import mapped_trial_reference, restore_geometry

        snapshot = request.context.get("processing_geometry")
        provider = restore_geometry(snapshot) if snapshot is not None else self.get_geometry_provider()
        from cervical_imu_lab.services.video_trial_geometry import geometry_for_trial

        provider = geometry_for_trial(request.context, trial_id, provider)
        reference_time = None
        if reference_mode == "direction-aware extension":
            direction = self._entries[trial_id]["movement"]["direction_label"]
            reference_sample = "start" if direction == "extension_to_flexion" else "end"
        else:
            reference_sample = "start" if reference_mode == "trial start" else "end"
        if provider.source_kind == "video_holder_geometry":
            reference_sample = "mapped_time"
            reference_time = mapped_trial_reference(provider, trial_id)
        frame = (
            "base_body_relative"
            if values["reference_frame"] == "C7 body-relative"
            else "base_translated_gravity_aligned"
        )
        static_start: float | None = None
        static_end: float | None = None
        by_trial = request.context.get("calibration_by_trial")
        if by_trial is not None:
            if not isinstance(by_trial, Mapping) or trial_id not in by_trial:
                raise ValueError(f"{trial_id}: missing per-trial calibration request")
            calibration_context = by_trial[trial_id]
            if not isinstance(calibration_context, Mapping):
                raise ValueError(f"{trial_id}: invalid per-trial calibration request")
            scope = calibration_context.get("scope")
            if scope is not None and (
                not isinstance(scope, Mapping) or scope.get("trial_id") != trial_id
                or scope.get("source_sha256") != self._entries[trial_id]["source_csv"]["sha256"]
            ):
                raise ValueError(f"{trial_id}: calibration request belongs to another trial/source")
        else:
            # Preserve historical single-trial request semantics for older callers.
            calibration_context = (
                request.context.get("calibration", {}) if trial_id == request.active_trial else {}
            )
        from cervical_imu_lab.calibration_thresholds import CalibrationThresholds

        thresholds = CalibrationThresholds()
        if isinstance(calibration_context, Mapping):
            thresholds = CalibrationThresholds(**calibration_context.get("thresholds", {}))
        if (
            isinstance(calibration_context, Mapping)
            and calibration_context.get("request") == "reviewed_window"
        ):
            window = calibration_context.get("window_s")
            if not isinstance(window, (tuple, list)) or len(window) != 2:
                raise ValueError("reviewed calibration context has no valid start/end pair")
            static_start, static_end = float(window[0]), float(window[1])
        if (
            isinstance(calibration_context, Mapping)
            and calibration_context.get("request") in {"rejected", "invalid"}
        ):
            raise ValueError("operator rejected or invalidated the calibration window")
        return AnalysisConfig(
            orientation_method=str(values["orientation_method"]),
            static_window_s=float(values["static_window_s"]),
            reverse_sensor_assignment=bool(values["reverse_sensor_assignment"]),
            spline_smoothing=float(values["spatial_smoothness"]),
            robust_huber_deg=float(values["robust_huber_deg"]),
            compute_uncertainty=True,
            uncertainty_stride=int(values["uncertainty_stride"]),
            base_sensor_id="S8",
            reference_frame_mode=frame,
            curve_reference_sample=reference_sample,
            curve_reference_time_s=reference_time,
            geometry_source_kind=provider.source_kind,
            static_window_start_s=static_start,
            static_window_end_s=static_end,
            calibration_thresholds=thresholds,
            tau_acc_s=(
                float(values["tau_acc_s"])
                if str(values["orientation_method"]) in {"auto", "vqf", "offline_vqf"}
                else None
            ),
        )

    @staticmethod
    def _processing_evidence(analysis, config):
        calibration, axes = analysis.calibration, analysis.sagittal_calibration
        times = analysis.aligned_imu.time_s
        return _plain(
            {
                "sensor_ids": axes.sensor_ids,
                "axes_sensor_frame": axes.axes_sensor_frame,
                "explained_variance": axes.explained_variance,
                "axis_diagnostics": axes.diagnostics,
                "nominal_axis": axes.nominal_axis,
                "source_sha256": analysis.recording.source_sha256,
                "calibration_window_s": [
                    float(times[calibration.static_start_index] - times[0]),
                    float(times[calibration.static_stop_index - 1] - times[0]),
                ],
                "calibration_time_basis": "trial_relative",
                "calibration_bounds": "inclusive_sample_centres",
                "calibration_sample_indices": [calibration.static_start_index, calibration.static_stop_index],
                "calibration_window_native_s": [
                    float(times[calibration.static_start_index]),
                    float(times[calibration.static_stop_index - 1]),
                ],
                "calibration_thresholds": config.calibration_thresholds.to_dict(),
                "calibration_diagnostics": calibration.diagnostics,
            }
        )

    def _build_trial_records(self) -> tuple[TrialRecord, ...]:
        records = []
        for item in self._manifest["trials"]:
            observed = item["source_csv"]["observed_csv"]
            records.append(
                TrialRecord(
                    trial_id=item["trial_id"],
                    series=item["series_id"],
                    direction=_DIRECTION_DISPLAY[item["movement"]["direction_label"]],
                    duration_s=float(observed["common_live_interval"]["duration_s"]),
                    sampling_hz=float(observed["inertial_sampling_hz"]),
                    sensor_count=len(observed["sensor_labels"]),
                    qc_status="manifest audited",
                    source_path=self.repo_root / item["source_csv"]["path"],
                    evidence_note="one participant / one session / unchanged attachment",
                )
            )
        return tuple(records)

    def _validate_request(self, request: RunRequest) -> None:
        if request.active_trial not in self._entries:
            raise ValueError(f"unknown active trial: {request.active_trial}")
        unknown = set(request.selected_trials) - set(self._entries)
        if unknown:
            raise ValueError(f"unknown selected trials: {', '.join(sorted(unknown))}")
        if not request.selected_trials:
            raise ValueError("at least one selected trial is required")

    def _verify_manifest_hash(
        self,
        trial_id: str,
        analysis: TrialAnalysis,
        *,
        geometry_provider: GeometryProvider | None = None,
    ) -> None:
        expected = self._entries[trial_id]["source_csv"]["sha256"]
        if analysis.recording.source_sha256 != expected:
            raise ValueError(f"{trial_id}: source hash differs from the audited manifest")
        provider = geometry_provider or self.get_geometry_provider()
        if provider.source_kind == "workbook":
            workbook = next(
                (
                    item
                    for item in self._manifest.get("supporting_artifacts", ())
                    if item.get("artifact_id") == "initial_coordinates"
                ),
                None,
            )
            if workbook is not None and analysis.geometry.source_sha256 != workbook.get("sha256"):
                raise ValueError("coordinate workbook source hash differs from the audited manifest")

    @staticmethod
    def _checkpoint(cancel_event: Event) -> None:
        if cancel_event.is_set():
            raise ComputationCancelled("corpus computation cancelled at a safe checkpoint")

    @staticmethod
    def _tangent_change_deg(analysis: TrialAnalysis) -> np.ndarray:
        return reconstructed_tangent_change_deg(analysis.spline_curve)

    def _external_angle_change_deg(self, analysis: TrialAnalysis) -> np.ndarray:
        change = self._tangent_change_deg(analysis)
        return change[:, -1] - change[:, 0]

    def _phase_external_angle(self, analysis: TrialAnalysis, trial_id: str, samples: int) -> np.ndarray:
        values = self._external_angle_change_deg(analysis)
        if self._entries[trial_id]["movement"]["direction_label"] == "flexion_to_extension":
            values = values[::-1]
        source_phase = np.linspace(0.0, 1.0, len(values))
        return np.interp(np.linspace(0.0, 1.0, samples), source_phase, values)

    def _phase_sensor_fields(
        self,
        analysis: TrialAnalysis,
        trial_id: str,
        samples: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return local tangents and anchored positions on the common E-to-F phase."""

        tangent_change_deg = self._tangent_change_deg(analysis)
        base_index = analysis.spline_curve.sensor_ids.index(analysis.spline_curve.base_sensor_id)
        positions_2d = physiological_positions_xy(
            analysis.spline_curve.points_mm,
            base_index,
        )
        if self._entries[trial_id]["movement"]["direction_label"] == "flexion_to_extension":
            tangent_change_deg = tangent_change_deg[::-1]
            positions_2d = positions_2d[::-1]
        source_phase = np.linspace(0.0, 1.0, len(tangent_change_deg))
        target_phase = np.linspace(0.0, 1.0, samples)
        return (
            _interpolate(source_phase, tangent_change_deg, target_phase),
            _interpolate(source_phase, positions_2d, target_phase),
        )

    def _signal_series(
        self, analysis: TrialAnalysis, native_time: np.ndarray, display_time: np.ndarray
    ) -> dict[str, np.ndarray]:
        acceleration_norm = np.median(
            np.linalg.norm(analysis.aligned_imu.acceleration_m_s2, axis=2) / STANDARD_GRAVITY_M_S2,
            axis=1,
        )
        sensor_index = analysis.aligned_imu.sensor_ids.index("S1")
        axis_index = analysis.sagittal_calibration.sensor_ids.index("S1")
        corrected = (
            analysis.aligned_imu.angular_velocity_rad_s[:, sensor_index]
            - analysis.calibration.gyro_bias_rad_s[sensor_index]
        )
        native_rate = np.rad2deg(corrected @ analysis.sagittal_calibration.axes_sensor_frame[axis_index])
        rate = reflect_signed_planar(native_rate)
        external = self._external_angle_change_deg(analysis)
        return {
            "acceleration norm proxy": _interpolate(native_time, acceleration_norm, display_time),
            "S1 sagittal tangent rate (CCW +)": _interpolate(native_time, rate, display_time),
            "C0–C7 signed external-angle change (CCW +)": _interpolate(
                native_time,
                external,
                display_time,
            ),
        }

    def _warnings(
        self,
        analyses: Mapping[str, TrialAnalysis],
        request: RunRequest,
        values: Mapping[str, float | int | bool | str],
        *,
        geometry_provider: GeometryProvider | None = None,
    ) -> list[str]:
        provider = geometry_provider or self.get_geometry_provider()
        warnings = [
            "External holder-centre curve only; not vertebral geometry or a clinical measurement.",
            "No independent synchronized metric ground truth exists; differences are "
            "within-session repeatability.",
            "C7/S8 world translation, skin stretch, holder slip, and skin-to-bone motion remain unobserved.",
        ]
        if provider.source_kind == "video_holder_geometry":
            warnings.extend(
                (
                    "Video-derived initial geometry is scaled from investigator-specified rigid "
                    "holder dimensions; it is not independently camera-calibrated ground truth.",
                    "The video initializes the IMU geometry: reference-posture agreement and "
                    "the fixed S8/C7 origin are imposed, not independent accuracy observations.",
                    "Legacy workbook corpus-regression verification does not apply to a "
                    "video-derived initial geometry; results remain exploratory.",
                )
            )
        elif provider.source_kind == "direct_external_geometry":
            warnings.append(
                "Initial geometry was supplied directly as an external metric SensorGeometry; "
                "its optical, anatomical, and camera-calibration origin has not been assumed."
            )
        if provider.source_kind == "video_holder_geometry":
            metadata = provider.describe()
            if metadata.get("initialization_policy") == "tracked_at_aligned_segment_start":
                warnings.append(
                    "Video-sourced trials use valid tracked holder poses at their aligned Segment start. "
                    "The mapping frame is only the tracking initialization; no extension posture is assumed. "
                    "Frozen tracking and alignment evidence are shared across estimators; "
                    "timing is not independently hardware verified.")
            else:
                warnings.append(
                f"Video mapping anchors the exact mapped frame {metadata.get('reference_frame')} "
                f"at video time {metadata.get('reference_timestamp_s')} s through its saved "
                "Video-to-IMU timing alignment; timing is not hardware synchronized "
                "or independently verified. "
                f"Declared mapped posture: {metadata.get('reference_posture', 'unknown')}; "
                "this label is not independently verified."
                )
        elif values["geometry_reference"] == "direction-aware extension":
            if provider.source_kind == "workbook":
                warnings.append(
                    "Direction-aware anchoring assumes initial_coordinates.xlsx describes "
                    "the extension reference posture."
                )
            else:
                warnings.append(
                    "Direction-aware anchoring assumes the externally supplied direct "
                    "initial geometry represents extension; independently verify that posture."
                )
        elif provider.source_kind == "workbook":
            warnings.append(
                f"Workbook geometry from initial_coordinates.xlsx is assumed to describe the selected "
                f"{values['geometry_reference']} anchor."
            )
        if bool(values["reverse_sensor_assignment"]):
            assignment = next(iter(analyses.values())).aligned_imu.diagnostics.get("sensor_assignment", ())
            endpoints = ""
            if assignment:
                first, last = assignment[0], assignment[-1]
                endpoints = (
                    f" (raw {first['recorded_sensor_id']} -> "
                    f"{first['geometry_sensor_id']}/{first['placement']} through raw "
                    f"{last['recorded_sensor_id']} -> "
                    f"{last['geometry_sensor_id']}/{last['placement']})"
                )
            warnings.append(
                "Reverse sensor-to-geometry assignment is enabled"
                f"{endpoints}; time and motion direction are unchanged."
            )
        for trial_id, analysis in analyses.items():
            if not analysis.qc.accepted:
                warnings.append(f"{trial_id}: core quality-control report was not accepted.")
            orientation = analysis.orientation.diagnostics
            if orientation.get("fallback_used"):
                warnings.append(
                    f"{trial_id}: VQF unavailable; explicit {analysis.orientation.method} fallback used "
                    f"({orientation.get('fallback_reason_type', 'unknown reason')})."
                )
            weak = analysis.sagittal_calibration.diagnostics.get("planarity_warning_sensors", [])
            if weak:
                warnings.append(f"{trial_id}: weak sagittal-axis planarity for {', '.join(weak)}.")
            phase_endpoint = float(self._phase_external_angle(analysis, trial_id, 2)[-1])
            if phase_endpoint >= 0:
                warnings.append(
                    f"{trial_id}: gross video direction and the physiological-frame C7-relative "
                    f"external-angle endpoint disagree ({phase_endpoint:+.2f} deg; expected negative "
                    "for anterior flexion with counter-clockwise-positive tangents); retained without "
                    "sign forcing."
                )
        if request.mode is RunMode.PREVIEW:
            warnings.append(
                "Preview processes only the active trial; commit a run for selected-corpus statistics."
            )
        return warnings

    def _trial_summary(self, trial_id: str, analysis: TrialAnalysis) -> dict[str, Any]:
        """Return compact, auditable diagnostics for one processed corpus trial."""

        curve = analysis.spline_curve
        reference_index = int(curve.diagnostics["curve_reference_index"])
        external = self._external_angle_change_deg(analysis)
        from .services.direction_sign import POLICY, phase_change, sign_consistent

        phase_endpoint = phase_change(self._phase_external_angle(analysis, trial_id, 2))
        ordered_geometry = analysis.geometry.base_to_tip()
        expected_reference = np.asarray([(item.x_mm, item.y_mm) for item in ordered_geometry], dtype=float)
        expected_reference -= expected_reference[0]
        reference_points = curve.points_mm[reference_index]
        if curve.diagnostics.get("curve_reference_interpolated"):
            reference_points = np.asarray(curve.diagnostics["reference_geometry_points_mm"])
        reference_error = np.linalg.norm(
            reference_points - expected_reference,
            axis=1,
        )
        endpoint_delta = reflect_xy(curve.points_mm[-1] - curve.points_mm[0])
        endpoint_displacement = np.linalg.norm(endpoint_delta, axis=1)
        sensor_placement = {item.sensor_id: item.vertebrae_placement for item in ordered_geometry}
        tip_reference = reference_points[-1]
        tip_displacement = np.linalg.norm(curve.points_mm[:, -1] - tip_reference, axis=1)
        explained = analysis.sagittal_calibration.explained_variance
        flags = [
            {
                "code": flag.code,
                "severity": flag.severity.value,
                "sensor_id": flag.sensor_id,
                "value": flag.value,
                "limit": flag.limit,
            }
            for flag in analysis.qc.flags
        ]
        return {
            "series": self._entries[trial_id]["series_id"],
            "direction": self._entries[trial_id]["movement"]["direction_label"],
            "sample_count": len(analysis.aligned_imu.time_s),
            "duration_s": float(analysis.aligned_imu.time_s[-1] - analysis.aligned_imu.time_s[0]),
            "sampling_hz": analysis.aligned_imu.sampling_hz,
            "qc_accepted": analysis.qc.accepted,
            "qc_flags": flags,
            "sensor_assignment_mode": str(analysis.aligned_imu.diagnostics["sensor_assignment_mode"]),
            "recorded_to_geometry_sensor_id": dict(
                analysis.aligned_imu.diagnostics["recorded_to_geometry_sensor_id"]
            ),
            "calibration_selection": str(analysis.calibration.diagnostics.get("selection_mode", "unknown")),
            "calibration_window_s": [
                float(analysis.calibration.diagnostics.get("window_start_s", np.nan)),
                float(analysis.calibration.diagnostics.get("window_stop_s", np.nan)),
            ],
            "orientation_method": analysis.orientation.method,
            "orientation_fallback_used": bool(analysis.orientation.diagnostics.get("fallback_used")),
            "functional_axis_explained_variance_min": float(np.min(explained)),
            "functional_axis_explained_variance_median": float(np.median(explained)),
            "functional_axis_explained_variance_max": float(np.max(explained)),
            "planarity_warning_sensors": list(
                analysis.sagittal_calibration.diagnostics.get("planarity_warning_sensors", [])
            ),
            "curve_reference_sample": str(curve.diagnostics["curve_reference_sample"]),
            "curve_reference_time_s": float(curve.diagnostics["curve_reference_time_s"]),
            "curve_reference_interpolated": bool(
                curve.diagnostics.get("curve_reference_interpolated", False)),
            "reference_geometry_error_evaluation": (
                "constructed at SLERP-interpolated mapped reference; not independent validation"
                if curve.diagnostics.get("curve_reference_interpolated") else "native reference sample"
            ),
            "maximum_reference_geometry_error_mm": float(np.max(reference_error)),
            "sensor_ids_base_to_tip": list(curve.sensor_ids),
            "sensor_placement_by_id": sensor_placement,
            "endpoint_displacement_definition": (
                "Euclidean distance between each sensor centre at the first and last "
                "synchronized samples; one scalar observation per trial and sensor"
            ),
            "recorded_endpoint_delta_xy_mm_by_sensor": {
                sensor_id: [float(delta[0]), float(delta[1])]
                for sensor_id, delta in zip(curve.sensor_ids, endpoint_delta, strict=True)
            },
            "endpoint_displacement_mm_by_sensor": {
                sensor_id: float(displacement)
                for sensor_id, displacement in zip(curve.sensor_ids, endpoint_displacement, strict=True)
            },
            "peak_external_angle_change_deg": float(np.max(np.abs(external))),
            "signed_external_angle_range_deg": [
                float(np.min(external)),
                float(np.max(external)),
            ],
            "extension_to_flexion_phase_endpoint_deg": phase_endpoint,
            "gross_direction_sign_consistent": sign_consistent(phase_endpoint),
            "endpoint_direction_policy": POLICY,
            "peak_tip_displacement_from_reference_mm": float(np.max(tip_displacement)),
            "peak_reported_tip_position_std_mm": float(
                np.max(np.linalg.norm(curve.position_std_mm[:, -1], axis=1))
            ),
            "source_sha256": analysis.recording.source_sha256,
        }

    def _stratified_repeatability(
        self, traces: Mapping[str, np.ndarray]
    ) -> tuple[float, dict[str, dict[str, float | int]]]:
        """Calculate dispersion without mixing experiment or direction strata."""

        groups: dict[str, list[np.ndarray]] = {}
        for trial_id, trace in traces.items():
            entry = self._entries[trial_id]
            key = f"{entry['series_id']}::{entry['movement']['direction_label']}"
            groups.setdefault(key, []).append(np.asarray(trace, dtype=float))
        usable = {key: values for key, values in groups.items() if len(values) >= 2}
        if not usable:
            usable = {"pooled_fallback_no_replicated_stratum": list(traces.values())}
        squared_residuals: list[np.ndarray] = []
        summaries: dict[str, dict[str, float | int]] = {}
        for key, values in usable.items():
            stack = np.stack(values)
            centre = np.median(stack, axis=0)
            residual = stack - centre
            squared_residuals.append(residual**2)
            summaries[key] = {
                "trial_count": len(values),
                "rms_deg": float(np.sqrt(np.mean(residual**2))),
                "median_pointwise_sd_deg": float(
                    np.median(np.std(stack, axis=0, ddof=1 if len(values) > 1 else 0))
                ),
            }
        return (
            float(np.sqrt(np.mean(np.concatenate([item.ravel() for item in squared_residuals])))),
            summaries,
        )

    def _smoothing_sweep(
        self,
        analyses: Mapping[str, TrialAnalysis],
        values: Mapping[str, float | int | bool | str],
        samples: int,
        cancel_event: Event,
        progress,
    ) -> tuple[dict[str, np.ndarray], dict[str, float | int | str]]:
        if len(analyses) < 2:
            raise ValueError("automated smoothing sensitivity requires at least two selected trials")
        tested = np.linspace(
            float(values["sweep_min"]),
            float(values["sweep_max"]),
            int(values["sweep_points"]),
        )
        repeatability = np.empty_like(tested)
        baseline_difference = np.empty_like(tested)
        roughness = np.empty_like(tested)
        for value_index, smoothing in enumerate(tested):
            self._checkpoint(cancel_event)
            traces: dict[str, np.ndarray] = {}
            model_differences = []
            spatial_roughness = []
            for trial_id, analysis in analyses.items():
                reference_sample = str(analysis.spline_curve.diagnostics["curve_reference_sample"])
                curve_config = CurveConfig(
                    spline_smoothing=float(smoothing),
                    robust_huber_deg=float(values["robust_huber_deg"]),
                    reference_frame_mode=str(analysis.spline_curve.diagnostics["reference_frame_mode"]),
                    compute_uncertainty=False,
                    reference_sample=reference_sample,
                    reference_time_s=analysis.spline_curve.diagnostics.get("curve_reference_trial_time_s"),
                    geometry_source_kind=str(
                        analysis.spline_curve.diagnostics.get("geometry_source_kind", "workbook")),
                    uncertainty_stride=int(values["uncertainty_stride"]),
                )
                discrete, spline = estimate_external_curves(
                    analysis.geometry,
                    analysis.orientation,
                    analysis.sagittal_calibration,
                    curve_config,
                )
                temporary = _analysis_with_curves(analysis, discrete, spline)
                traces[trial_id] = self._phase_external_angle(temporary, trial_id, samples)
                model_differences.append(
                    np.rad2deg(np.sqrt(np.mean((spline.tangent_rad - discrete.tangent_rad) ** 2)))
                )
                spatial_roughness.append(
                    np.rad2deg(np.sqrt(np.mean(np.diff(spline.tangent_rad, n=2, axis=1) ** 2)))
                )
            repeatability[value_index], _strata = self._stratified_repeatability(traces)
            baseline_difference[value_index] = np.mean(model_differences)
            roughness[value_index] = np.mean(spatial_roughness)
            progress(
                (value_index + 1) / len(tested),
                f"Smoothing sweep {value_index + 1}/{len(tested)}",
            )
        # A transparent equal-weight normalized distance-to-ideal supplies a
        # candidate, never an automatic promotion or accuracy claim.
        objectives = np.stack((repeatability, baseline_difference, roughness), axis=1)
        spans = np.ptp(objectives, axis=0)
        normalized = (objectives - np.min(objectives, axis=0)) / np.where(spans > 0, spans, 1.0)
        score = np.sqrt(np.mean(normalized**2, axis=1))
        candidate_index = int(np.argmin(score))
        return (
            {
                "sweep_spatial_smoothness": tested,
                "sweep_repeatability_rms_deg": repeatability,
                "sweep_baseline_difference_deg": baseline_difference,
                "sweep_spatial_roughness_deg": roughness,
                "sweep_normalized_decision_score": score,
            },
            {
                "sweep_candidate_spatial_smoothness": float(tested[candidate_index]),
                "sweep_candidate_score": float(score[candidate_index]),
                "sweep_points_completed": len(tested),
                "sweep_interpretation": (
                    "equal-weight normalized sensitivity candidate; human review required"
                ),
            },
        )

    @staticmethod
    def _parameter_specs() -> tuple[ParameterSpec, ...]:
        return (
            ParameterSpec(
                "orientation_method",
                "Orientation estimator",
                "Orientation",
                "choice",
                "auto",
                choices=("auto", "vqf", "fallback", "offline_vqf", "gyro_only"),
                description="Auto requires VQF when installed and records any dependency fallback.",
                role="solver",
            ),
            ParameterSpec(
                "tau_acc_s",
                "VQF τAcc",
                "Orientation",
                "float",
                3.0,
                unit="s",
                minimum=0.01,
                maximum=120.0,
                step=0.1,
                description="Accelerometer time constant. Applies to causal VQF and OfflineVQF only.",
            ),
            ParameterSpec(
                "static_window_s",
                "Automatic quiet-window length",
                "Calibration",
                "float",
                0.5,
                unit="s",
                minimum=0.15,
                maximum=2.0,
                step=0.05,
                decimals=2,
                description="Used only when no explicit reviewed calibration window is requested.",
                role="calibration",
            ),
            ParameterSpec(
                "reverse_sensor_assignment",
                "Reverse recorded sensor order",
                "Geometry",
                "bool",
                False,
                description=(
                    "Off maps raw S1 to geometry S1/C0 through raw S8 to S8/C7. "
                    "On maps raw S1 to S8/C7 through raw S8 to S1/C0. "
                    "It does not reverse time or movement direction."
                ),
                role="physical input",
            ),
            ParameterSpec(
                "geometry_reference",
                "Initial geometry anchor",
                "Geometry",
                "choice",
                "direction-aware extension",
                choices=("direction-aware extension", "trial start", "trial end"),
                description=(
                    "Direction-aware mode anchors E-to-F at start and F-to-E at end, under the "
                    "explicit hypothesis that the selected initial geometry represents extension."
                ),
                role="physical input",
            ),
            ParameterSpec(
                "reference_frame",
                "Reference frame",
                "Geometry",
                "choice",
                "C7 translated / gravity-aligned",
                choices=("C7 body-relative", "C7 translated / gravity-aligned"),
                description="Body-relative subtracts S8 sagittal rotation as well as anchoring its position.",
                role="physical input",
            ),
            ParameterSpec(
                "spatial_smoothness",
                "Spatial tangent smoothing",
                "Robust curve",
                "float",
                0.2,
                minimum=0.0,
                maximum=2.0,
                step=0.05,
                decimals=2,
                description="Penalty on orientation-derived tangent change; never alters anchor geometry.",
                role="hyperparameter",
            ),
            ParameterSpec(
                "robust_huber_deg",
                "Huber transition",
                "Robust curve",
                "float",
                3.0,
                unit="deg",
                minimum=0.25,
                maximum=20.0,
                step=0.25,
                decimals=2,
                description="Residual scale for spatially contaminated holder orientations.",
                role="hyperparameter",
            ),
            ParameterSpec(
                "compute_uncertainty",
                "Propagate orientation uncertainty",
                "Uncertainty",
                "bool",
                True,
                description="First-order sensor/model propagation, not a validated confidence interval.",
                role="solver",
            ),
            ParameterSpec(
                "uncertainty_stride",
                "Uncertainty stride",
                "Uncertainty",
                "int",
                1,
                minimum=1,
                maximum=20,
                step=1,
                description="Compute exact first-order propagation every N samples and interpolate.",
                role="solver",
                advanced=True,
            ),
            ParameterSpec(
                "preview_phase_samples",
                "Display samples",
                "Display",
                "int",
                401,
                minimum=101,
                maximum=1601,
                step=100,
                description="Display/export resampling only; the estimator always uses native IMU samples.",
                role="visualization",
                advanced=True,
            ),
            ParameterSpec(
                "run_smoothing_sweep",
                "Automated bounded smoothing loop",
                "Validation loop",
                "bool",
                False,
                description="Committed runs evaluate a declared grid without auto-promoting a candidate.",
                role="solver",
            ),
            ParameterSpec(
                "sweep_min",
                "Sweep minimum",
                "Validation loop",
                "float",
                0.0,
                minimum=0.0,
                maximum=2.0,
                step=0.05,
                decimals=2,
                role="solver",
                advanced=True,
            ),
            ParameterSpec(
                "sweep_max",
                "Sweep maximum",
                "Validation loop",
                "float",
                0.8,
                minimum=0.0,
                maximum=2.0,
                step=0.05,
                decimals=2,
                role="solver",
                advanced=True,
            ),
            ParameterSpec(
                "sweep_points",
                "Sweep points",
                "Validation loop",
                "int",
                5,
                minimum=3,
                maximum=11,
                step=2,
                role="solver",
                advanced=True,
            ),
        )


def _interpolate(source_x: np.ndarray, values: np.ndarray, target_x: np.ndarray) -> np.ndarray:
    values = np.asarray(values)
    flat = values.reshape(len(source_x), -1)
    output = np.stack(
        [np.interp(target_x, source_x, flat[:, column]) for column in range(flat.shape[1])],
        axis=1,
    )
    return output.reshape((len(target_x),) + values.shape[1:])


def _pairwise_rms(stack: np.ndarray) -> np.ndarray:
    return np.sqrt(np.mean((stack[:, None, :] - stack[None, :, :]) ** 2, axis=2))


def _analysis_with_curves(analysis: TrialAnalysis, discrete, spline) -> TrialAnalysis:
    """Make a lightweight immutable view for phase helpers during a sweep."""

    return TrialAnalysis(
        recording=analysis.recording,
        geometry=analysis.geometry,
        aligned_imu=analysis.aligned_imu,
        qc=analysis.qc,
        calibration=analysis.calibration,
        sagittal_calibration=analysis.sagittal_calibration,
        orientation=analysis.orientation,
        discrete_curve=discrete,
        spline_curve=spline,
        provenance=analysis.provenance,
        sensitivity=None,
    )


__all__ = ["CorpusWorkbenchAdapter"]
