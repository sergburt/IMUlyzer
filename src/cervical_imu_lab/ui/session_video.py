"""Session snapshot adapter for video workbench; never starts a worker.

Call restore on a fresh workbench. Numerical data can be recovered detached
when the original movie is unavailable, but must never overlay another movie.
"""

from __future__ import annotations

import copy
import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from cervical_imu_lab.loading_diagnostics import loading_stage
from cervical_imu_lab.persistence.shared_measurements_bundle import (
    load_shared_measurements,
    save_shared_measurements,
)
from cervical_imu_lab.persistence.tracking_bundle import load_tracking_bundle, save_tracking_bundle
from cervical_imu_lab.persistence.video_history import (
    TrackingHistoryDescriptor,
    load_video_history,
    save_video_history,
)

from .session_save_io import save_io

SCHEMA = "cervical_imu_lab.session_video.v1"
_RESULT_FIELDS = {
    "current": "_tracking_result",
    "by_backend": "_tracking_results_by_backend",
    "multipass": "_offline_multipass_result",
    "geometry": "_geometry_assisted_tracking",
    "tapnext_revisions": "_tapnext_result_revisions",
    "tapnext_mode_history": "_tapnext_mode_history",
    "tapnext_selected_revisions": "_tapnext_selected_revisions",
    "neutral_analysis": "_neutral_analysis",
    "cycle_analysis": "_cycle_analysis",
    "neutral_candidates": "_neutral_candidates",
    "confirmed_neutral_ids": "_confirmed_neutral_ids",
    "rejected_neutral_ids": "_rejected_neutral_ids",
    "validation_drafts": "_validation_drafts",
    "smoothing_selection_by_backend": "_smoothing_selection_by_backend",
}


def _relative_file(directory: Path, value: object) -> Path:
    relative = Path(str(value))
    if relative.is_absolute() or relative.drive or ".." in relative.parts:
        raise ValueError("video artifact path must remain inside the snapshot")
    result = (directory / relative).resolve()
    if not result.is_relative_to(directory.resolve()) or not result.is_file():
        raise ValueError("video artifact missing or outside the snapshot")
    return result


def capture_shared_video(registry, snapshot_dir: str | Path) -> str:
    """Capture the shared evidence owner independently of the Video editor."""
    directory = Path(snapshot_dir).resolve()
    snapshot = copy.copy(registry)
    for name in ("datasets", "comparisons", "geometry_mappings"):
        setattr(snapshot, name, dict(getattr(registry, name)))
    for name in ("runs", "figures", "current_datasets"):
        setattr(snapshot, name, copy.deepcopy(getattr(registry, name)))
    shared = save_io("Capturing shared video evidence", snapshot.to_dict)
    relative = "shared_video_measurements.zip"
    save_io("Saving shared video evidence", save_shared_measurements, shared, directory / relative)
    return relative


def capture_video(tab: Any, snapshot_dir: str | Path, *, include_workspace=True) -> dict[str, Any]:
    """Store annotations/sidecars and exact result arrays in a snapshot directory."""
    directory = Path(snapshot_dir).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    source = str(getattr(tab, "_video_path", None) or "")
    payload: dict[str, Any] = {
        "schema": SCHEMA, "annotation": None, "tracking_bundle": None,
        "source_video": source,
        "source_video_sha256": getattr(tab, "_video_sha256", None),
        "posture_confirmation_frame": getattr(tab, "_posture_confirmation_frame", None),
        "warnings": [],
    }
    registry = getattr(tab, "shared_video_registry", None) if include_workspace else None
    if registry is not None:
        # Completed evidence records are append-only; detach the mutable indices
        # before pumping Qt events so late figure callbacks cannot race this save.
        payload["shared_measurements_bundle"] = capture_shared_video(registry, directory)
    # Estimator visibility is a RUN view choice, not a video annotation. Retain
    # it even before a movie is loaded or while tracking is detached.
    imu_run = getattr(tab, "_imu_run", None)
    selector = getattr(tab, "imu_estimator_selector", None)
    payload["imu_selection"] = ({
        "run_id": imu_run.run_id,
        "run_sha256": getattr(tab, "_imu_identity", None),
        "selected_branch_ids": list(selector.checked_data()),
    } if imu_run is not None and selector is not None else getattr(tab, "_saved_imu_binding", None))
    graph = {key: getattr(tab, name, None) for key, name in _RESULT_FIELDS.items()}
    detached = getattr(tab, "_session_detached_tracking", None)
    recovery = getattr(tab, "_session_video_recovery", None)
    if detached and not graph["current"] and not graph["by_backend"]:
        graph = detached
        if recovery:
            old_payload, old_directory = recovery
            # Do not attach detached results to a movie auto-discovered in a
            # newly built tab. Preserve the original source binding and sidecars.
            payload.update({key: old_payload.get(key) for key in
                            ("source_video", "source_video_sha256", "posture_confirmation_frame")})
            payload["annotation"] = old_payload.get("annotation")
            payload["annotation_artifacts"] = list(old_payload.get("annotation_artifacts", ()))
            for relative in payload["annotation_artifacts"]:
                original = _relative_file(Path(old_directory), relative)
                target = directory / str(relative)
                target.parent.mkdir(parents=True, exist_ok=True)
                save_io("Copying detached video setup", shutil.copy2, original, target)
            source = ""
    meaningful = {key: value for key, value in graph.items()
                  if key != "smoothing_selection_by_backend"}
    if source or any(value is not None and not (
            isinstance(value, (dict, list, tuple, set)) and not value
    ) for value in meaningful.values()):
        catalogue = getattr(tab, "_session_tracking_catalogue", None) or graph.get("_history_catalogue")
        if catalogue is not None or graph.get("tapnext_revisions") or graph.get("tapnext_mode_history"):
            save_io("Saving independent tracking revision history", save_video_history,
                    graph, directory / "video_tracking_history.json", previous=catalogue)
            payload["tracking_bundle"] = "video_tracking_history.json"
        else:
            save_io("Saving video tracking results", save_tracking_bundle,
                    graph, directory / "video_tracking.zip")
            payload["tracking_bundle"] = "video_tracking.zip"
    if source:
        # Existing serializer includes A/B arrays and model3D bundles. Errors
        # abort the global save; never claim annotations were saved when absent.
        # Snapshot capture copies evidence; it must not redirect the live reuse
        # baseline into the capture directory (removed after publication, or on
        # a failed save). Standalone annotation saves may adopt their destination.
        model_bundle = getattr(tab, "_model3d_bundle", None)
        model_path = getattr(tab, "_model3d_bundle_path", None)
        try:
            tab.save_session(directory / "video_annotation.json")
        finally:
            if model_bundle is not None and getattr(tab, "_model3d_bundle", None) is model_bundle:
                tab._model3d_bundle_path = model_path
        payload["annotation"] = "video_annotation.json"
        payload["annotation_artifacts"] = sorted(
            str(path.relative_to(directory)) for path in directory.rglob("*")
            if path.is_file() and path.relative_to(directory).parts[0].startswith("video_annotation")
        )
    if include_workspace:
        from .video_source_sessions import export_retained

        payload["retained_video_sources"] = export_retained(tab, directory)
        payload["pending_video_setups"] = copy.deepcopy(getattr(tab, "_pending_video_setups", {}))
    return payload


def load_shared_video_state(payload, snapshot_dir):
    """Accept legacy inline evidence, but never let it override a declared artifact."""
    if payload.get("shared_measurements_bundle"):
        path = _relative_file(Path(snapshot_dir), payload["shared_measurements_bundle"])
        return load_shared_measurements(path)
    return payload.get("shared_measurements")


def load_video_results(
    payload: dict[str, Any], snapshot_dir: str | Path, *, validate_shared: bool = True,
) -> dict[str, Any]:
    """Read detached numerical results for a result browser, with no UI mutation."""
    if payload.get("schema") != SCHEMA:
        raise ValueError("unsupported session video schema")
    if validate_shared:
        shared = load_shared_video_state(payload, snapshot_dir)
        if shared is not None:
            from cervical_imu_lab.services.shared_video_registry import SharedVideoRegistry

            SharedVideoRegistry().restore(shared)  # Preflight before replacing a live workspace.
    if not payload.get("tracking_bundle"):
        return {}
    from .session_load_io import load_checkpoint

    artifact = _relative_file(Path(snapshot_dir), payload["tracking_bundle"])
    graph = (load_video_history(artifact, checkpoint=load_checkpoint) if artifact.suffix == ".json"
             else load_tracking_bundle(artifact))
    if not isinstance(graph, dict) or set(graph) - {*_RESULT_FIELDS, "_history_catalogue"}:
        raise ValueError("invalid video result graph")
    from .video_tracking_history import validate

    validate(graph.get("tapnext_mode_history") or {}, graph.get("tapnext_selected_revisions") or {})
    return graph


@loading_stage("Restore Video tracking and 3D sidecars")
def restore_video(tab: Any, payload: dict[str, Any], snapshot_dir: str | Path, *,
                  prepared=None, include_workspace=True) -> list[str]:
    """Restore saved observations without publishing or calculating new evidence."""
    previous = getattr(tab, "_restoring_shared_evidence", False)
    tab._restoring_shared_evidence = True
    try:
        if include_workspace:
            from .video_source_sessions import import_retained

            import_retained(tab, payload.get("retained_video_sources", {}), Path(snapshot_dir))
            tab._pending_video_setups = copy.deepcopy(payload.get("pending_video_setups", {}))
        return _restore_video(tab, payload, snapshot_dir, prepared=prepared)
    finally:
        tab._restoring_shared_evidence = previous


def _restore_video(
    tab: Any, payload: dict[str, Any], snapshot_dir: str | Path, *, prepared=None,
) -> list[str]:
    """Restore on a fresh tab; missing/mismatched movies leave results detached."""
    warnings: list[str] = []
    directory = Path(snapshot_dir).resolve()
    if payload.get("schema") != SCHEMA:
        raise ValueError("unsupported session video schema")
    registry = getattr(tab, "shared_video_registry", None)
    if prepared is not None:
        prepared.require_verified(directory)
    graph = (prepared.video_graph if prepared is not None else
             load_video_results(payload, directory, validate_shared=registry is None))
    tab._session_tracking_catalogue = graph.get("_history_catalogue")
    shared = (prepared.video_shared if prepared is not None else
              load_shared_video_state(payload, directory))
    if registry is not None:
        if prepared is not None and prepared.video_registry is not None:
            registry.restore_prepared(prepared.video_registry)
        elif shared is not None:
            registry.restore(shared)
    if isinstance(payload.get("imu_selection"), dict):
        tab._saved_imu_binding = dict(payload["imu_selection"])
        tab._restore_imu_binding_pending = True
    tab._session_detached_tracking = graph
    tab._session_video_recovery = (dict(payload), directory)
    # Stopping playback is intentional. No result-completed hook is invoked:
    # it requires a live worker and would publish new tracking evidence.
    timer = getattr(tab, "_play_timer", None)
    if timer is not None:
        timer.stop()
    if not payload.get("annotation"):
        if graph:
            warnings.append("Video results recovered detached: no source-bound annotation was saved.")
        return warnings
    try:
        annotation_path = _relative_file(directory, payload["annotation"])
        tab.load_session(annotation_path)
        tab._session_tracking_catalogue = graph.get("_history_catalogue")
        if isinstance(payload.get("imu_selection"), dict):
            tab._saved_imu_binding = dict(payload["imu_selection"])
            tab._restore_imu_binding_pending = True
    except (OSError, ValueError, KeyError, TypeError) as exc:
        warnings.append(
            f"Video annotations not applied; saved numerical results remain available detached: {exc}"
        )
        return warnings

    current = graph.get("current")
    # Check frame/time identity again before installing graph data. The annotation
    # loader verifies movie SHA and annotations, but not these separately stored arrays.
    candidates = [current, *(graph.get("by_backend") or {}).values(),
                  *(graph.get("tapnext_revisions") or ()),
                  *(result for rows in (graph.get("tapnext_mode_history") or {}).values()
                    for result in rows)]
    try:
        for result in candidates:
            if result is None or isinstance(result, TrackingHistoryDescriptor):
                continue
            indices = np.asarray(result.frame_indices, dtype=int)
            times = np.asarray(tab._timestamps, dtype=float)
            if (indices.size == 0 or np.any(indices < 0) or np.any(indices >= len(times))
                    or not np.allclose(times[indices], result.timestamps_s, rtol=0, atol=1e-6)):
                raise ValueError("saved tracking frame/timestamp identity does not match the source movie")
            metadata = getattr(result, "metadata", {})
            saved_hash = metadata.get("source_video_sha256")
            if saved_hash and str(saved_hash).lower() != str(tab._video_sha256).lower():
                raise ValueError("saved tracking source-video hash mismatch")
        for key, name in _RESULT_FIELDS.items():
            if key in graph and graph[key] is not None:
                setattr(tab, name, graph[key])
        confirmation = payload.get("posture_confirmation_frame")
        if confirmation is not None and confirmation == tab._annotation_frame_index:
            tab._posture_confirmation_frame = int(confirmation)
        multipass = graph.get("multipass")
        if multipass is not None:
            available = set(multipass.available_representations())
            combo = tab.multipass_representation_combo
            for index in range(combo.count()):
                model_item = combo.model().item(index)
                if model_item is not None:
                    model_item.setEnabled(str(combo.itemData(index)) in available)
        # Refresh read-only visual projections only, not neutral estimation,
        # synchronization fitting, geometry application, or model inference.
        for name in ("_refresh_quality_plot", "_refresh_comparison", "_refresh_neutral_plots",
                     "_update_action_state"):
            callback = getattr(tab, name, None)
            if callback is not None:
                callback()
        tab.show_frame(tab._frame_index)
        if current is not None and hasattr(tab, "tracking_status"):
            tab.tracking_status.setText(
                f"Restored saved {current.backend_id} result · "
                f"{len(current.frame_indices):,} frames · no rerun"
            )
        from .video_tracking_history import activate

        activate(tab)
        publisher = getattr(tab, "tracking_library_publisher", None)
        if publisher is not None:
            publisher.index_history(tab)
        tab._session_detached_tracking = {}
        tab._session_video_recovery = None
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        # Preserve an inspectable graph even when an optional presentation surface
        # cannot restore. Numerical artifacts remain authoritative and unchanged.
        warnings.append(f"Video result restoration needs attention; saved arrays remain available: {exc}")
    return warnings


def relocate_video(
    tab: Any, payload: dict[str, Any], snapshot_dir: str | Path, replacement_path: str | Path,
) -> list[str]:
    """Relink a byte-identical movie without rewriting the saved revision.

    A hash mismatch raises before any tab mutation. The caller marks the Session
    dirty after success and saves a new revision to retain the repaired path.
    """
    from cervical_imu_lab.video.persistence import file_sha256

    directory = Path(snapshot_dir).resolve()
    replacement = Path(replacement_path).expanduser().resolve()
    expected = str(payload.get("source_video_sha256") or "").lower()
    if len(expected) != 64 or any(c not in "0123456789abcdef" for c in expected):
        raise ValueError("Saved session has no trustworthy source-video SHA-256 identity.")
    if not replacement.is_file() or file_sha256(replacement) != expected:
        raise ValueError("Replacement video SHA-256 does not match the saved recording; nothing was changed.")
    if not payload.get("annotation"):
        raise ValueError("No source-bound annotation is available to relocate.")
    original_annotation = _relative_file(directory, payload["annotation"])
    envelope = json.loads(original_annotation.read_text(encoding="utf-8"))
    annotation = envelope.get("ui_state", envelope.get("annotation", envelope))
    if not isinstance(annotation, dict) or annotation.get("source_video_sha256") != expected:
        raise ValueError("Annotation and Session source-video identities disagree; nothing was changed.")
    original_graph = load_video_results(payload, directory)  # Verify before changing an existing tab.
    artifact_names = set(payload.get("annotation_artifacts", ())) | {payload["annotation"]}
    if payload.get("tracking_bundle"):
        artifact_names.add(payload["tracking_bundle"])
    original_catalogue = original_graph.get("_history_catalogue")
    if original_catalogue is not None:
        index = json.loads(_relative_file(directory, payload["tracking_bundle"]).read_bytes())
        artifact_names.add(index["state"]["artifact"])
        artifact_names.update(value.receipt["artifact"] for value in original_catalogue.descriptors.values())
    artifacts = [(name, _relative_file(directory, name)) for name in artifact_names]
    with tempfile.TemporaryDirectory(prefix="cervical-session-relocate-") as temporary:
        staged = Path(temporary)
        for name, original in artifacts:
            target = staged / str(name)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(original, target)
        for section in (envelope, envelope.get("annotation"), envelope.get("ui_state")):
            if isinstance(section, dict) and "source_video" in section:
                section["source_video"] = str(replacement)
        (staged / str(payload["annotation"])).write_text(
            json.dumps(envelope, ensure_ascii=False, allow_nan=False), encoding="utf-8",
        )
        relocated = dict(payload, source_video=str(replacement))
        warnings = restore_video(tab, relocated, staged)
        if original_catalogue is not None:
            # The relink scratch directory is temporary, but historical backing
            # remains the original owned snapshot, whose bytes were verified above.
            tab._session_tracking_catalogue = original_catalogue
            detached = getattr(tab, "_session_detached_tracking", None)
            if detached:
                detached["_history_catalogue"] = original_catalogue
        # Optional model3D artifacts are fully loaded, but their display/export
        # provenance path must not point into the soon-to-be-removed temp folder.
        model_path = getattr(tab, "_model3d_bundle_path", None)
        if model_path is not None and Path(model_path).is_relative_to(staged):
            tab._model3d_bundle_path = directory / Path(model_path).relative_to(staged)
        if getattr(tab, "_session_video_recovery", None):
            tab._session_video_recovery = (dict(payload), directory)
        return warnings
