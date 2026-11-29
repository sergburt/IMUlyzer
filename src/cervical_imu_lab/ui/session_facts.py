"""Read-only scientific readiness adapters for stable workflow deliverables.

These facts do not run analyses, certify clinical validity, or promote drafts to
reviewed evidence. Expensive immutable-result identities are cached; display
colours, camera/playback position, expanded panels, and UI scale are excluded.
File stat polling is a freshness hint, not a substitute for the session store's
save/load integrity verification.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Mapping
from dataclasses import fields, is_dataclass, replace
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np

from cervical_imu_lab.services.session_workflow import WORKFLOW_STEPS


def _get(value: Any, name: str, default: Any = None) -> Any:
    return value.get(name, default) if isinstance(value, Mapping) else getattr(value, name, default)


def _plain(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, (Path, datetime)):
        return str(value)
    if isinstance(value, np.generic):
        return _plain(value.item())
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(item) for item in value]
    if is_dataclass(value):
        return {field.name: _plain(getattr(value, field.name)) for field in fields(value)}
    raise TypeError(f"Unsupported scientific identity value: {type(value).__name__}")


def _hash(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            _plain(value), sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
        ).encode("utf-8")
    ).hexdigest()


def _cached(window: Any, name: str, token: Any, factory: Callable[[], Any]) -> Any:
    cache = getattr(window, "_session_facts_cache", None)
    if cache is None:
        cache = {}
        window._session_facts_cache = cache
    old = cache.get(name)
    if old is not None and old[0] == token:
        return old[1]
    value = factory()
    cache[name] = (token, value)
    return value


def _file_stamp(path: Any) -> dict[str, Any] | None:
    if not path:
        return None
    resolved = Path(path).expanduser().resolve()
    try:
        stat = resolved.stat()
        return {
            "path": str(resolved),
            "exists": resolved.is_file(),
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
        }
    except OSError:
        return {"path": str(resolved), "exists": False}


def _file_digest(window: Any, slot: str, path: Path, *, force: bool = False) -> str:
    stamp = _file_stamp(path)

    def read() -> str:
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()

    if force:
        digest = read()
        cache = getattr(window, "_session_facts_cache", None)
        if cache is not None:
            cache[slot] = (_hash(stamp), digest)
        return digest
    return _cached(window, slot, _hash(stamp), read)


def _fact(
    payload: Any,
    *,
    ready: bool,
    detail: str,
    started: bool = False,
    blocked: bool = False,
    progress: Any = None,
) -> dict[str, Any]:
    return {
        "fingerprint": _hash(payload),
        "ready": bool(ready),
        "detail": detail,
        "started": bool(started),
        "blocked": bool(blocked),
        "progress": progress,
    }


def _value(owner: Any, name: str, method: str = "value", default: Any = None) -> Any:
    control = getattr(owner, name, None)
    function = getattr(control, method, None)
    return function() if callable(function) else default


def _calibration_request(tab: Any) -> dict[str, Any]:
    context = tab.run_context()
    return {key: context.get(key) for key in ("request", "window_s")}


def _result_identity(window: Any, result: Any, name: str = "primary_result") -> str | None:
    if result is None:
        return None
    from cervical_imu_lab.services.run_result_bundle import run_result_semantic_sha256

    token = (id(result), str(result.run_id), str(result.completed_at))
    digest = _cached(window, f"run_result:{id(result)}", token, lambda: run_result_semantic_sha256(result))
    # The same immutable result is consumed by several tabs. Hash it once, not
    # once per tab, and bound metadata-only cache growth during long previews.
    cache = window._session_facts_cache
    keys = [key for key in cache if key.startswith("run_result:")]
    for key in keys[:-64]:
        del cache[key]
    return digest


def _tracking_identity(window: Any, result: Any) -> str | None:
    if result is None:
        return None
    from cervical_imu_lab.video.model3d.poses import tracking_result_sha256

    return _cached(
        window,
        "tracking_result",
        (id(result), str(result.backend_id)),
        lambda: tracking_result_sha256(result),
    )


def _project_inputs(window: Any) -> dict[str, Any]:
    selected = tuple(getattr(window, "_selected_trials", ()))
    model = getattr(getattr(window, "project_tab", None), "trial_model", None)
    trials = tuple(getattr(model, "_trials", ()))
    selected_records = [trial for trial in trials if trial.trial_id in selected]
    video_tab = getattr(window, "video_tracking_tab", None)
    video_path = getattr(video_tab, "video_path", None)
    return {
        "selected": sorted(selected),
        "sources": [
            {
                "trial_id": trial.trial_id,
                "source": _file_stamp(trial.source_path),
                "series": trial.series,
                "direction": trial.direction,
                "qc_status": trial.qc_status,
                "evidence_note": trial.evidence_note,
            }
            for trial in selected_records
        ],
        "video": _file_stamp(video_path),
        "video_sha256": getattr(video_tab, "_video_sha256", ""),
    }


def _primary_inputs(window: Any) -> dict[str, Any]:
    active = window.algorithm_tab.active_trial_id()
    selected = tuple(getattr(window, "_selected_trials", ()))
    effective = tuple(dict.fromkeys((*selected, active))) if selected else ()
    geometry_method = getattr(getattr(window, "adapter", None), "current_geometry_metadata", None)
    spec_method = getattr(getattr(window, "adapter", None), "parameter_specs", None)
    visual_keys = (
        sorted(spec.key for spec in spec_method() if spec.role == "visualization")
        if callable(spec_method)
        else []
    )
    return {
        "parameters": {
            key: value
            for key, value in window.algorithm_tab.parameter_values().items()
            if key not in visual_keys
        },
        "display_parameter_keys": visual_keys,
        "processing_estimators": (
            {
                "selected": list(window.algorithm_tab.estimator_controls.selected.checked_data()),
                "primary": window.algorithm_tab.estimator_controls.primary.currentData(),
            }
            if hasattr(window.algorithm_tab, "estimator_controls")
            and "orientation_method" in window.algorithm_tab.parameter_values()
            else None
        ),
        "calibration": _calibration_request(window.calibration_tab),
        "active_trial": active,
        "selected_trials": sorted(effective),
        "geometry": geometry_method() if callable(geometry_method) else {},
    }


def _primary_matches(
    result: Any,
    inputs: Mapping[str, Any],
    *,
    allow_preview: bool = False,
) -> tuple[bool, str]:
    if result is None:
        return False, "Run and retain a full IMU analysis."
    if str(getattr(result.mode, "value", result.mode)) != "committed" and not allow_preview:
        return False, "The displayed result is a preview; commit a full run."
    scientific_parameters = {
        key: value
        for key, value in result.parameters.items()
        if key not in inputs.get("display_parameter_keys", ())
    }
    if _plain(scientific_parameters) != _plain(inputs["parameters"]):
        return (
            False,
            "The retained result uses different algorithm parameters; run the current configuration.",
        )
    actual_calibration = result.context.get("calibration", {})
    requested_estimators = inputs.get("processing_estimators")
    if (
        requested_estimators is not None
        and _plain(result.context.get("processing_estimators")) != _plain(requested_estimators)
    ):
        return False, "Estimator selection changed; generate a new RUN for these branches."
    saved_calibration = {key: actual_calibration.get(key) for key in ("request", "window_s")}
    if _plain(saved_calibration) != _plain(inputs["calibration"]):
        return False, "Calibration request changed since this result was generated."
    actual_trials = result.diagnostics.get("selected_trials", tuple(result.trial_series))
    if set(actual_trials) != set(inputs["selected_trials"]):
        return False, "Selected trials differ from this result's processed trial scope."
    if result.diagnostics.get("active_trial") != inputs["active_trial"]:
        return False, "The displayed result belongs to a different active trial."
    geometry_hashes = inputs.get("geometry", {}).get("source_hashes", {})
    if any(result.source_hashes.get(key) != digest for key, digest in geometry_hashes.items()):
        return False, "Initial geometry source changed; rerun the IMU estimator."
    return True, "Matching committed IMU result is ready for investigator review."


def _review_result(window: Any, shown: Any) -> Any:
    """Reuse retained evidence for a display-only preview, never promote it."""
    if shown is None or str(getattr(shown.mode, "value", shown.mode)) != "preview":
        return shown
    try:
        inputs = _primary_inputs(window)
        if not _primary_matches(shown, inputs, allow_preview=True)[0]:
            return shown
        for retained in reversed(tuple(window.ledger.values())):
            if _primary_matches(retained, inputs)[0]:
                return retained
    except (AttributeError, KeyError, TypeError, ValueError):
        return shown
    return shown


def _video_inputs(tab: Any) -> dict[str, Any]:
    preprocessing = tab._preprocessing_config()
    backend = str((_value(tab, "backend_combo", "currentData", {}) or {}).get("id", ""))
    profile = tab._profile_payload()
    # Human-readable profile names and rendering style do not change geometry.
    profile.pop("name", None)
    return {
        "source": _file_stamp(tab.video_path),
        "source_sha256": getattr(tab, "_video_sha256", ""),
        "backend": backend,
        "preprocessing": preprocessing.canonical_payload(),
        "tracking": _plain(tab._tracking_config_for_prepared_input()),
        "start_frame": _value(tab, "start_frame_spin"),
        "stop_frame": _value(tab, "stop_frame_spin"),
        "reference_frame": getattr(tab, "annotation_frame_index", None),
        "profile": profile,
        "initial_edges": _plain(tab._initial_tracking_edges()),
        "corrections": _plain(getattr(tab, "_corrections", {})),
        "sensor_center_offset_applied": _value(tab, "geometry_assistance_checkbox", "isChecked", False),
        "rigid_geometry_assistance": False,  # Retired; historical execution evidence stays unchanged.
        "endpoint_sigma_px": _value(tab, "endpoint_sigma_px"),
        "trial_id": _value(tab, "trial_combo", "currentData"),
        "synchronization": _plain(tab._current_synchronization_model()),
        "representation": {
            "smoothing": _value(tab, "use_temporal_smoothing_checkbox", "isChecked", False),
            "multipass": _value(tab, "multipass_representation_combo", "currentData"),
            "tapnext": _value(tab, "tapnext_representation_combo", "currentData"),
        },
    }


def _tracking_matches(tab: Any, result: Any, inputs: Mapping[str, Any]) -> tuple[bool, str]:
    if result is None:
        return False, "Generate a tracking result for the selected recording and holder annotations."
    if not inputs["source"] or not inputs["source"]["exists"]:
        return False, "Source video is missing; locate it to complete source review."
    if str(result.backend_id) != inputs["backend"]:
        return False, "The selected tracker differs from the displayed result."
    provenance = result.metadata.get("tracker_input_preprocessing", {})
    if not provenance or provenance.get("source_sha256") != inputs["source_sha256"]:
        return False, "Tracking source identity is missing or does not match the open recording."
    run = result.metadata.get("offline_workbench_run", result.metadata)
    execution = run.get("stage_k_execution_configuration", {})
    settings = execution.get("settings", {})
    for key in ("preprocessing", "tracking", "sensor_center_offset_applied", "rigid_geometry_assistance"):
        if _plain(settings.get(key)) != _plain(inputs[key]):
            return False, f"Tracking {key.replace('_', ' ')} changed; rerun the current configuration."
    for key in ("start_frame", "stop_frame"):
        if run.get(f"analysis_{key}") != inputs[key]:
            return False, "The current tracking frame range differs from the generated result."
    profile = tab.holder_profile()
    if not inputs["sensor_center_offset_applied"]:
        profile = replace(profile, center_offset_parallel_mm=0.0, center_offset_normal_mm=0.0)
    for key in (
        "edge_height_mm",
        "center_offset_parallel_mm",
        "center_offset_normal_mm",
        "holder_pitch_mm",
        "facing_sign",
    ):
        if getattr(profile, key) != getattr(result.profile, key):
            return False, "Measured holder geometry differs from the generated trajectory."
    frame_index = {int(frame): index for index, frame in enumerate(result.frame_indices)}
    sensor_index = {str(sensor): index for index, sensor in enumerate(result.sensor_ids)}
    if len(inputs["initial_edges"]) != len(result.sensor_ids):
        return False, "The reference frame does not contain every required holder annotation."
    anchors = list(inputs["initial_edges"])
    for frame, corrections in inputs["corrections"].items():
        if not inputs["start_frame"] <= int(frame) <= inputs["stop_frame"]:
            continue
        for sensor, correction in corrections.items():
            if correction.get("source") == "investigator_manual_keyframe_draft":
                return False, "A manual keyframe draft requires explicit review and retracking."
            if correction.get("visible"):
                anchors.append(
                    {
                        "sensor_id": sensor,
                        "frame_index": int(frame),
                        "lower_xy": correction.get("lower_xy"),
                        "upper_xy": correction.get("upper_xy"),
                    }
                )
    for anchor in anchors:
        row = frame_index.get(int(anchor["frame_index"]))
        column = sensor_index.get(str(anchor["sensor_id"]))
        if row is None or column is None:
            return False, "A reviewed annotation is outside the saved result's frame or holder scope."
        expected = np.asarray([anchor["lower_xy"], anchor["upper_xy"]], dtype=float)
        if not np.allclose(result.endpoints_xy[row, column], expected, atol=1e-5, rtol=0):
            return (
                False,
                "Holder annotations changed after tracking; rerun before marking this step complete.",
            )
    if getattr(tab, "_active_worker", None) is not None:
        return False, "Tracking is still running; completion requires its retained final result."
    return True, "Tracking result matches current inputs. Review missingness and prediction provenance."


def _comparison_fact(window: Any) -> dict[str, Any]:
    tab = window.imu_comparison_tab
    manifest = getattr(tab, "_manifest", None)
    result = getattr(tab, "_result", None)
    result_hash = getattr(getattr(result, "manifest", None), "manifest_sha256", None)
    state = str(getattr(getattr(result, "state", None), "value", ""))
    result_identity = None
    if result is not None:
        from cervical_imu_lab.estimation.comparison_runner import comparison_result_identity_sha256

        result_identity = _cached(
            window,
            "comparison_result",
            (id(result), result_hash),
            lambda: comparison_result_identity_sha256(result),
        )
    # Review belongs to the displayed immutable execution, not the editable next
    # study or an independent worker. Source/evidence provenance is in its manifest.
    parent_matches = result is not None and tab.result_matches_parent(result)
    ready = bool(result_hash and state == "complete" and parent_matches)
    count = getattr(result, "completed_count", 0)
    total = len(getattr(result, "records", ()))
    detail = (
        f"{count} of {total} locked attempts completed; review the comparison results."
        if ready
        else "Methods must be executed for the selected main RUN, then reviewed."
    )
    return _fact(
        {
            "manifest": result_hash,
            "result": result_identity,
            "parent_run": tab.current_parent_run().to_dict() if tab.current_parent_run() else None,
        },
        ready=ready,
        detail=detail,
        started=bool(manifest or result),
        progress={"completed": count, "total": total},
    )


def _model3d_fact(window: Any) -> dict[str, Any]:
    model = getattr(window, "model3d_workspace", None)
    source = getattr(model, "_figure_source", None)
    ready = bool(model is not None and source and model._sidecar_matches()
                 and source.get("tracking_revision_id"))
    return _fact(
        {"source": source.get("source_sha256") if source else None,
         "revision": model.selected_revision_id() if model else None, "compatible": ready},
        ready=ready, started=bool(source),
        detail=("Review the exact 3D sidecar and interference diagnostics; projected overlap is not "
                "proof of physical interference." if ready else
                "Build or load a 3D sidecar matching the exact selected tracking revision."),
    )


def _analysis_fact(window: Any) -> dict[str, Any]:
    """Review the selected frozen analysis, not an unrelated Processing draft."""
    tab = getattr(window, "analysis_workspace", getattr(window, "analysis_tab", None))
    if tab is None:
        return _fact(
            {"analysis": None}, ready=False, detail="Select a saved Analysis source and specification."
        )
    state_method = getattr(tab, "numerical_review_state", getattr(tab, "review_state", None))
    if not callable(state_method) or not callable(getattr(tab, "ready_for_review", None)):
        raise ValueError("Analysis does not expose an exact review specification")
    state = state_method()
    readiness = tab.ready_for_review()
    ready, detail = (
        readiness
        if isinstance(readiness, tuple)
        else (bool(readiness), "Review the exact selected analysis specification and findings.")
    )
    return _fact({"analysis": state}, ready=ready, detail=str(detail), started=bool(state))


def _scoped_calibration_fact(window: Any, *, verify_files: bool = False) -> dict[str, Any]:
    """Use request/source/configuration identities, never compare different clocks."""
    from cervical_imu_lab.services.calibration_review import acceptance_matches_result, configuration_sha256

    tab = window.calibration_tab
    review = tab.current_review
    if review is None:
        return _fact(
            {"review": None}, ready=False, detail="Select an exact trial/source for calibration review."
        )
    acceptance = review.acceptance
    payload = {"review": review.to_dict()}
    ready = bool(acceptance and review.request not in {"invalid", "rejected"})
    detail = "Obtain core acceptance for this exact trial/source, window and configuration."
    scope = getattr(tab, "_scope", review.scope)
    if scope != review.scope:
        ready = False
    parameters = getattr(getattr(window, "algorithm_tab", None), "parameter_values", None)
    if callable(parameters):
        current_config = configuration_sha256(parameters())
        payload["current_config_sha256"] = current_config
        ready = ready and current_config == review.config_sha256
    active_trial = getattr(getattr(window, "algorithm_tab", None), "active_trial_id", None)
    if callable(active_trial):
        payload["active_trial"] = active_trial()
        ready = ready and payload["active_trial"] == review.scope.trial_id
    session_id = _get(_get(getattr(window, "sessions", None), "record"), "session_id")
    if session_id is not None:
        ready = ready and session_id == review.scope.session_id
    # A frozen acceptance reference is meaningful only while its exact result is
    # retained. Another currently displayed run need not be the accepted result.
    candidates = dict(getattr(tab, "_evidence_results", {}))
    candidates.update(getattr(window, "_session_all_runs", {}))
    ledger = getattr(window, "ledger", None)
    for result in (
        *tuple(ledger.values() if ledger is not None else ()),
        getattr(window, "current_result", None),
    ):
        if result is not None:
            candidates[result.run_id] = result
    evidence = candidates.get(acceptance.result_id) if acceptance else None
    if evidence is None:
        ready = False
    elif acceptance:
        matching = acceptance_matches_result(
            review,
            evidence,
            result_sha256=_result_identity(window, evidence),
        )
        ready = ready and matching
    model = getattr(getattr(window, "project_tab", None), "trial_model", None)
    record = next(
        (row for row in getattr(model, "_trials", ()) if row.trial_id == review.scope.trial_id), None
    )
    path = getattr(record, "source_path", None)
    stamp = _file_stamp(path)
    payload["source"] = stamp
    blocked = bool(stamp and not stamp["exists"])
    if stamp and stamp["exists"] and verify_files:
        actual = _file_digest(window, f"calibration_source:{review.scope.trial_id}", Path(path), force=True)
        if actual != review.scope.source_sha256:
            ready = False
            detail = "Current recording bytes differ from the calibration review source."
    if hasattr(tab, "_raw") and tab._raw is None:
        blocked = True
        detail = "Raw calibration source is unavailable; retained evidence is historical only."
    return _fact(
        payload,
        ready=ready and not blocked,
        blocked=blocked,
        started=review.request != "not_requested" or acceptance is not None,
        detail="Matching core-accepted calibration is available for this exact trial/source."
        if ready and not blocked
        else detail,
    )


def _deferred_fact(window: Any, key: str, *, imu_required: bool) -> dict[str, Any] | None:
    """Unopened owners are unknown, not invalid and never newly qualified.

    Do not compute fingerprints from their default widgets. In particular,
    opening/saving a session must not invalidate a historical approval merely
    because its owning numerical view has not been visited.
    """
    deferred = getattr(window, "_deferred_workspace", None)
    if deferred is None:
        return None
    owners = {
        "project": ("processing",) if imu_required else ("video",),
        "calibration": ("processing",), "algorithm": ("processing",),
        "analysis": ("analysis",), "overlay": ("processing", "analysis"),
        "differences": ("processing", "analysis"),
        "runs": ("processing",) if imu_required else ("video",),
        "imu_comparison": ("methods",), "video_tracking": ("video",),
        "model3d": ("video",),
    }
    missing = [group for group in owners[key] if not deferred.ready(group)]
    if not missing:
        return None
    errors = [deferred.errors[group] for group in missing if group in deferred.errors]
    detail = (f"Saved inputs not loaded for this review. Open {', '.join(missing)} to verify them. "
              "Historical review records are retained; this is not a new verification.")
    if errors:
        detail += " Loading error: " + "; ".join(errors)
    # Deliberately omit ready/blocked/fingerprint: False would invalidate saved
    # scientific evidence, and a claimed fingerprint would qualify an unloaded owner.
    return {"deferred": True, "detail": detail, "progress": None}


def collect_facts(window: Any, *, verify_files: bool = False) -> dict[str, dict[str, Any]]:
    """Inspect scientific inputs/results, independently isolating invalid tabs.

    Explicit completion uses ``verify_files=True`` to compare current recording
    bytes with result provenance. Polling uses inexpensive source stamps to
    invalidate changed work; it never declares completion itself.
    """
    facts: dict[str, dict[str, Any]] = {}
    workflow = getattr(getattr(window, "sessions", None), "workflow", {})
    steps = workflow.get("steps", {}) if isinstance(workflow, Mapping) else {}
    imu_required = any(
        steps.get(key, {}).get("required", False) for key in ("calibration", "algorithm", "imu_comparison")
    )

    def collect(key: str, factory: Callable[[], dict[str, Any]]) -> None:
        pending = _deferred_fact(window, key, imu_required=imu_required)
        if pending is not None:
            facts[key] = pending
            return
        try:
            facts[key] = factory()
        except (AttributeError, KeyError, OSError, TypeError, ValueError) as exc:
            facts[key] = _fact(
                {"step": key, "unavailable": str(exc)},
                ready=False,
                blocked=True,
                detail=f"Cannot establish readiness: {exc}",
            )

    # A metadata-only session must not inspect source files or default owners.
    needs_project = any(_deferred_fact(window, key, imu_required=imu_required) is None
                        for key in ("project", "algorithm", "calibration", "overlay", "differences", "runs"))
    project = (_project_inputs(window) if needs_project else
               {"selected": (), "sources": (), "video": None, "video_sha256": ""})
    missing = [item for item in project["sources"] if item["source"] and not item["source"]["exists"]]
    source_ready = bool(
        project["selected"] and len(project["sources"]) == len(project["selected"]) and not missing
    )
    video_ready = bool(project["video"] and project["video"]["exists"])
    # A video-only workflow does not demand unrelated IMU inputs.
    project_ready = source_ready if imu_required else source_ready or video_ready
    # Opening an optional video must not invalidate independent IMU source/QC
    # review. Video dependencies are tracked by its own step; a geometry-provider
    # change still participates separately in the primary IMU scientific inputs.
    project_scope = (
        {"selected": project["selected"], "sources": project["sources"]}
        if imu_required
        else {"video": project["video"], "video_sha256": project["video_sha256"]}
    )
    collect("project", lambda: _fact(
        project_scope,
        ready=project_ready,
        started=bool(project["selected"] or project["video"]),
        blocked=bool(missing and imu_required),
        detail=(
            f"{len(project['selected'])} trial(s) selected; review source scope and QC."
            if source_ready
            else "Video recording available; review source and selection."
            if video_ready and not imu_required
            else "Select available experiment inputs and resolve missing sources."
        ),
    ))
    result = (_review_result(window, getattr(window, "current_result", None))
              if _deferred_fact(window, "algorithm", imu_required=imu_required) is None else None)

    strict_source_digests = {}

    def source_integrity_matches(candidate: Any) -> bool:
        if not verify_files or candidate is None:
            return True
        for source in project["sources"]:
            stamp = source["source"]
            if stamp and stamp["exists"]:
                expected = candidate.source_hashes.get(source["trial_id"])
                if stamp["path"] not in strict_source_digests:
                    strict_source_digests[stamp["path"]] = _file_digest(
                        window, f"source_trial:{source['trial_id']}", Path(stamp["path"]), force=True
                    )
                actual = strict_source_digests[stamp["path"]]
                if not expected or expected != actual:
                    return False
        return True

    def primary_fact() -> dict[str, Any]:
        inputs = _primary_inputs(window)
        ready, detail = _primary_matches(result, inputs)
        if ready and not source_integrity_matches(result):
            ready, detail = False, "Current recording bytes differ from this IMU result's source provenance."
        return _fact(
            {
                "inputs": inputs,
                "source_scope": project["sources"],
                "result": _result_identity(window, result),
            },
            ready=ready and source_ready,
            detail=detail if source_ready else "Required IMU source files are unavailable.",
            started=result is not None,
            blocked=bool(missing),
        )

    collect("algorithm", primary_fact)

    def calibration_fact() -> dict[str, Any]:
        if hasattr(window.calibration_tab, "current_review"):
            return _scoped_calibration_fact(window, verify_files=verify_files)
        context = _calibration_request(window.calibration_tab)
        status = str(_get(_get(result, "diagnostics", {}), "calibration_status", ""))
        old_context = _get(_get(result, "context", {}), "calibration", {})
        matching = _plain({key: old_context.get(key) for key in ("request", "window_s")}) == _plain(context)
        ready = (
            matching
            and status.startswith("accepted_")
            and context.get("request") not in {"invalid", "rejected"}
        )
        ready = ready and source_integrity_matches(result)
        return _fact(
            {
                "request": context,
                "source_scope": project["sources"],
                "status": status,
                "diagnostics": _get(_get(result, "diagnostics", {}), "calibration", {}),
            },
            ready=ready and source_ready,
            started=result is not None,
            detail="Matching core-accepted calibration is available for review."
            if ready
            else "Obtain a core-accepted calibration matching the current reviewed window.",
        )

    collect("calibration", calibration_fact)
    collect("analysis", lambda: _analysis_fact(window))
    for key in ("overlay", "differences"):

        def review_fact(step: str = key) -> dict[str, Any]:
            tab = getattr(window, f"{step}_tab")
            shown = _review_result(window, getattr(tab, "result", None))
            ready, detail = _primary_matches(shown, _primary_inputs(window))
            if ready and not source_integrity_matches(shown):
                ready, detail = False, "Current recording bytes differ from the reviewed result's provenance."
            count = len(getattr(shown, "trial_series", {}))
            if step == "differences" and count < 2:
                ready, detail = False, "Repeatability requires at least two retained trial traces."
            return _fact(
                {
                    "result": _result_identity(window, shown, f"{step}_result"),
                    "inputs": _primary_inputs(window),
                },
                ready=ready and source_ready,
                started=shown is not None,
                detail=detail,
                progress={"available_trials": count},
            )

        collect(key, review_fact)

    def video_fact() -> dict[str, Any]:
        tab = window.video_tracking_tab
        inputs = _video_inputs(tab)
        tracking = getattr(tab, "tracking_result", None)
        ready, detail = _tracking_matches(tab, tracking, inputs)
        if ready and verify_files:
            actual_hash = _file_digest(window, "source_video", Path(inputs["source"]["path"]), force=True)
            if actual_hash != inputs["source_sha256"]:
                ready, detail = False, "Current video bytes differ from the recording used for tracking."
        return _fact(
            {"inputs": inputs, "result": _tracking_identity(window, tracking)},
            ready=ready,
            detail=detail,
            started=bool(tracking is not None or inputs["initial_edges"]),
            blocked=bool(inputs["source"] and not inputs["source"]["exists"]),
            progress={"frames": len(getattr(tracking, "frame_indices", ()))},
        )

    collect("video_tracking", video_fact)

    def runs_fact() -> dict[str, Any]:
        retained = tuple(window.ledger.values())
        catalogue = getattr(window, "_session_run_catalogue", None)
        saved_ids = set(getattr(window, "_session_history_bindings", {}).get("ledger_ids", ()))
        unloaded = sorted(saved_ids - {item.run_id for item in retained}) if catalogue is not None else []
        matching = any(
            _primary_matches(item, _primary_inputs(window))[0] and source_integrity_matches(item)
            for item in retained
        )
        video_available = bool(facts["video_tracking"].get("ready"))
        ready = matching if imu_required else matching or video_available
        return _fact(
            {
                "runs": [
                    {
                        "run_id": item.run_id,
                        "completed_at": str(item.completed_at),
                        "parameters": item.parameters,
                        "source_hashes": item.source_hashes,
                    }
                    for item in retained
                ],
                "current_imu": facts["algorithm"]["fingerprint"] if imu_required else None,
                "retained_unloaded_run_ids": unloaded,
                "current_video": facts["video_tracking"].get("fingerprint") if not imu_required else None,
            },
            ready=ready,
            started=bool(retained or unloaded or video_available),
            detail=f"{len(retained) + len(unloaded)} committed IMU run(s) retained "
            f"({len(unloaded)} historical RUNs unloaded, not used as scientific verification); "
            f"matching video result: {video_available}. "
            "Save the session to persist these results."
            if ready
            else "Retain a completed run matching the current experiment settings.",
        )

    collect("runs", runs_fact)
    collect("imu_comparison", lambda: _comparison_fact(window))
    collect("model3d", lambda: _model3d_fact(window))
    return {key: facts[key] for key in WORKFLOW_STEPS}
