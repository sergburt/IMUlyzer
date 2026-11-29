"""Publish completed tracked evidence; tabs do not own scientific calculations."""

from copy import deepcopy

import numpy as np

from cervical_imu_lab.services.estimator_branches import primary_branch_id
from cervical_imu_lab.video.measurement_dataset import dataset_from_tracking, json_safe
from cervical_imu_lab.video.trial_alignment import timeline_identity, validate_alignment


def geometry_snapshot(tab):
    from cervical_imu_lab.video.geometry_policy import POLICY, effective_profile

    frame = tab._annotation_frame_index
    if frame is None or not len(tab._timestamps):
        return None
    edges = tab._reference_holder_edges()
    profile = tab._profile_payload()
    applied = tab.geometry_assistance_checkbox.isChecked()
    return {
        "frame_index": frame,
        "timestamp_s": float(tab._timestamps[frame]),
        "source_video_sha256": tab._video_sha256,
        "sensor_ids": list(edges),
        "endpoints_xy": json_safe(edges),
        "camera_anterior_x_sign": int(tab.camera_anterior_sign.currentData()),
        "profile": profile,
        "effective_profile": effective_profile(profile, applied),
        "sensor_center_offset_applied": applied,
        "geometry_policy": POLICY,
        "investigator_reviewed": True,
        "kind": "tracking_initialization_mapping",
    }


def tracking_seed(tab):
    """Track forward from the mapping frame; never reinterpret it as a trial posture."""
    from cervical_imu_lab.video.models import HolderEdge

    if not tab._timestamps.size:
        return (), 0, "Load video first."
    last = tab.stop_frame_spin.value()
    reference = tab._annotation_frame_index
    pairs = tab._reference_holder_edges()
    if reference is None or len(pairs) != 8:
        return (), last, "Map all eight holder edges at a suitable tracking-initialization frame."
    if not 0 <= reference < len(tab._timestamps):
        return (), last, "Mapping frame is outside the loaded video."
    if reference >= last:
        return (), last, "Selected end must follow the mapping frame for forward tracking."
    edges = tuple(
        HolderEdge(sensor, pair[0], pair[1], frame_index=reference) for sensor, pair in pairs.items()
    )
    return edges, last, ""


def editor_tracking_diagnostics(tab):
    """Display the selected Video representation, independently of RUN bindings."""
    result = tab._analysis_tracking_result() if tab._tracking_result is not None else None
    label = "Visibility/confidence source: selected Video tracking result"
    if result is None:
        return {"tracking": None, "source_label": label + " — not loaded / unavailable."}
    revision = tab._tracking_result.metadata.get("tracking_revision", {})
    details = [str(value) for value in (revision.get("created_utc"), revision.get("id")) if value]
    if tab._tapnext_has_corrections():
        details.insert(0, tab.tapnext_representation_combo.currentText())
    elif getattr(tab, "_offline_multipass_result", None) is not None:
        details.insert(0, tab.multipass_representation_combo.currentText())
    if details:
        label += " · " + " · ".join(details)
    return {
        "tracking": {key: getattr(result, key) for key in
                     ("timestamps_s", "frame_indices", "sensor_ids", "confidence", "valid")},
        "source_label": label + ". IMU comparisons retain their RUN-bound source.",
    }


def refresh_shared_measurements(tab):
    registry = tab.shared_video_registry
    result, run = tab._tracking_result, tab._imu_run
    dataset, records, reasons = None, [], []
    trial = tab.trial_combo.currentData()
    restoring = getattr(tab, "_restoring_shared_evidence", False)
    display_only = getattr(tab, "_tracking_history_display_only", False)
    from .video_tracking_history import is_current

    compatible = is_current(tab, result)
    frozen_run_selection = bool(run is not None and run.context.get("processing_tracking_selections"))
    backend_selector = getattr(tab, "backend_combo", None)
    mode_selected = (backend_selector is not None and
                     (backend_selector.currentData() or {}).get("id") == "tapnext")
    if frozen_run_selection and (result is None or not compatible):
        reasons.append("Video editor has no current result; "
                       "comparison plots use the RUN's frozen tracking revision.")
    elif mode_selected and result is None:
        reasons.append("Not processed. No tracking result exists for the selected correction mode.")
    elif result is not None and not compatible:
        reasons.append("Outdated tracking revision — inputs changed or unverified; retrack before processing.")
    if (run is not None and not restoring and not display_only and
            getattr(tab, "_shared_frozen_binding_key", None) != tab._imu_identity):
        changed = False
        try:
            # Workbook-based draft RUNs also freeze exact reference measurements.
            for trial_id, alignment in run.context.get("trial_video_alignments", {}).items():
                if registry.runs.get(str(run.run_id), {}).get(str(trial_id), {}).get("active"):
                    continue
                candidates = [item for item in run.context.get("processing_video_datasets", {}).values()
                              if item["video_identity"]["sha256"] == alignment.get("video_source", {}).get("sha256")]
                if len(candidates) == 1:
                    frozen = candidates[0]
                    registry.register_dataset(frozen)
                    changed = (registry.bind_registered(run.run_id, trial_id, frozen["dataset_sha256"],
                                                        alignment, notify=False) or changed)
            for trial_id, geometry in run.context.get("processing_geometry_by_trial", {}).items():
                source = run.context.get("processing_geometry_sources", {}).get(trial_id, {})
                key = (geometry["metadata"]["tracking_dataset_sha256"]
                       if geometry["source_kind"] == "video_holder_geometry"
                       else source.get("tracking_dataset_sha256"))
                if key is None:
                    continue
                frozen = run.context.get("processing_video_datasets", {}).get(key)
                alignment = run.context.get("trial_video_alignments", {}).get(trial_id)
                if frozen is None or alignment is None:
                    raise ValueError(f"{trial_id}: frozen tracked geometry evidence is missing; reprocess")
                registry.register_dataset(frozen)
                changed = (registry.bind_registered(run.run_id, trial_id, key, alignment, notify=False)
                           or changed)
        except ValueError as exc:
            reasons.append(str(exc))
        finally:
            if changed:
                registry.notify_changed()
        tab._shared_frozen_binding_key = tab._imu_identity
    revision_id = result.metadata.get("tracking_revision", {}).get("id") if result is not None else None
    draft_control = getattr(tab, "allow_yellow_predictions", None)
    draft_enabled = bool(draft_control is not None and draft_control.isChecked())
    if result is not None and tab._video_sha256 and (not restoring or revision_id):
        key = (id(result), tab._video_sha256, draft_enabled)
        revision_key = (revision_id, tab._video_sha256, draft_enabled)
        revision_cache = getattr(tab, "_shared_dataset_revision_cache", {})
        cached_revision = revision_cache.get(revision_key) if revision_id else None
        if revision_id and cached_revision is None:
            cached_revision = next((item for item in registry.datasets.values()
                if item["video_identity"]["sha256"] == tab._video_sha256
                and bool(item.get("draft_calculations", {}).get("enabled")) == draft_enabled
                and item["tracking"].get("metadata", {}).get("tracking_revision", {}).get("id")
                == revision_id), None)
        if cached_revision is not None:
            tab._shared_dataset_cache = cached_revision
            tab._shared_dataset_cache_key = key
        if getattr(tab, "_shared_dataset_cache_key", None) != key:
            # Draft geometry/corrections and local smoothing are not silently
            # promoted into completed tracking evidence.
            # Prepared tracking stores worker provenance under offline_workbench_run.
            # Retain compatibility with direct producers, but never fill absent
            # tracking evidence from the mutable mapping currently shown in Video.
            initial_geometry = result.metadata.get("offline_workbench_run", {}).get(
                "shared_initial_geometry", result.metadata.get("shared_initial_geometry")
            )
            dataset = dataset_from_tracking(
                result,
                {
                    "sha256": tab._video_sha256,
                    "path": str(tab._video_path),
                    "timestamps_s": tab._timestamps.tolist(),
                    "timeline": timeline_identity(tab._timestamps),
                },
                initial_geometry=initial_geometry,
            )
            if draft_enabled:
                from cervical_imu_lab.video.measurement_dataset import with_draft_predictions

                frame = tab.canvas.image_rgb
                dataset = with_draft_predictions(dataset, enabled=True,
                                                 image_size_wh=(frame.shape[1], frame.shape[0]))
            tab._shared_dataset_cache = dataset
            tab._shared_dataset_cache_key = key
        dataset = tab._shared_dataset_cache
        publisher = getattr(tab, "tracking_library_publisher", None)
        if publisher is not None:
            publisher.index(dataset)
        if revision_id:
            revision_cache[revision_key] = dataset
            tab._shared_dataset_revision_cache = revision_cache
        if (compatible and not display_only and not restoring and
                getattr(tab, "_shared_preparation_key", None) != dataset["dataset_sha256"]):
            registry.publish_dataset(dataset)
            tab._shared_preparation_key = dataset["dataset_sha256"]
    publication_key = (dataset["dataset_sha256"] if dataset else None, tab._imu_identity, trial)
    if (
        run is not None
        and dataset is not None
        and compatible and not restoring and not display_only
        and getattr(tab, "_shared_published_key", None) != publication_key
    ):
        dataset_id = dataset["dataset_sha256"]
        if dataset_id not in registry.datasets:
            registry.register_dataset(dataset)
        changed = False
        try:
            for trial_id, alignment in run.context.get("trial_video_alignments", {}).items():
                try:
                    # A displayed result must never retarget an existing RUN's
                    # exact measurement revision, including workbook-based RUNs.
                    if registry.runs.get(str(run.run_id), {}).get(str(trial_id), {}).get("active"):
                        continue
                    if bool(run.context.get("video_draft_predictions", False)) != draft_enabled:
                        raise ValueError("Draft calculation setting differs from the saved RUN; create a fresh Preview/RUN.")
                    validate_alignment(alignment, trial_id=trial_id, video_sha256=tab._video_sha256)
                    bound_dataset_id = dataset_id
                    frozen_geometry = run.context.get("processing_geometry_by_trial", {}).get(trial_id)
                    fallback_dataset_id = run.context.get("processing_geometry_sources", {}).get(
                        trial_id, {}).get("tracking_dataset_sha256")
                    if frozen_geometry and frozen_geometry["source_kind"] == "video_holder_geometry":
                        bound_dataset_id = frozen_geometry["metadata"]["tracking_dataset_sha256"]
                    elif fallback_dataset_id:
                        bound_dataset_id = fallback_dataset_id
                    if (frozen_geometry and frozen_geometry["source_kind"] == "video_holder_geometry"
                            or fallback_dataset_id):
                        frozen = run.context.get("processing_video_datasets", {}).get(bound_dataset_id)
                        if frozen is None:
                            raise ValueError("Frozen RUN tracking evidence is missing; reprocess")
                        registry.register_dataset(frozen)
                    times = np.asarray(result.timestamps_s, float)
                    covered = (
                        times[0] <= alignment["segment_start_s"] and times[-1] >= alignment["segment_end_s"]
                    )
                    if covered or trial_id == trial:
                        changed = (
                            registry.bind_registered(
                                run.run_id, trial_id, bound_dataset_id, alignment, notify=False
                            )
                            or changed
                        )
                except ValueError as exc:
                    if trial_id == trial:
                        reasons.append(str(exc))
        finally:
            if changed:
                registry.notify_changed()
        tab._shared_published_key = publication_key
    if run is not None and trial and (frozen_run_selection or not (
            mode_selected and (result is None or not compatible))):
        branches = tab._imu_branches or {primary_branch_id(run): run}
        source = None
        for branch_id in branches:
            if branch_id not in branches:
                continue
            try:
                if source is None:
                    if restoring:
                        from .session_load_io import load_data

                        # Capture binding on the UI thread, detach only plain
                        # data in the worker. Owned registry datasets are append-
                        # only; no widget or listener crosses this boundary.
                        source = load_data(
                            "Copy saved Video comparison source", deepcopy,
                            registry.reference_input(run.run_id, trial),
                        )
                    else:
                        source = registry.resolve(run.run_id, trial)
                if tab._video_sha256 and source["dataset"]["video_identity"]["sha256"] != tab._video_sha256:
                    raise ValueError("Saved measurements belong to another video; open the trial's source.")
                if dataset is not None and dataset["dataset_sha256"] != source["dataset"]["dataset_sha256"]:
                    if not frozen_run_selection:
                        raise ValueError("Displayed tracking is not the RUN-bound measurement revision.")
                    reasons.append("Comparison plots use the RUN's frozen tracking revision, "
                                   "not the Video editor selection.")
                if frozen_run_selection:
                    dataset = source["dataset"]
                record = registry.compare(
                    branches[branch_id],
                    trial,
                    branch_id=branch_id,
                    run_sha256=tab._imu_identity,
                    allow_calculation=not restoring and not display_only,
                )
                records.append(record)
                if dataset is None:
                    dataset = source["dataset"]
            except ValueError as exc:
                reasons.append(str(exc))
    tab._shared_comparison_records = records
    tab.shared_plots.visible_branch_ids = set(tab.imu_estimator_selector.checked_data())
    tab.shared_plots.set_measurements(
        dataset, records, reason=" · ".join(dict.fromkeys(reasons)),
        tracking_diagnostics=editor_tracking_diagnostics(tab),
    )
    if tab._timestamps.size:
        tab.shared_plots.set_playhead(float(tab._timestamps[tab._frame_index]))
