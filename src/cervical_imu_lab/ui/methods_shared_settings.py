"""Readable Methods settings, using the frozen RUN rather than current Data edits."""


def settings_summary(study, parent, trial_ids):
    rows = []
    evidence = parent.context.get("trial_processing_evidence", {}) if parent else {}
    if parent is not None:
        rows.append(
            "Calibration windows, acceptance limits and functional axes are reused per trial "
            "from the selected RUN. Current Data edits do not alter saved RUNs."
        )
    labels = {
        "reference_frame_mode": "Reference frame",
        "reference_sample_policy": "Initial geometry anchor",
        "automatic_static_window_s": "Data default window length (s)",
        "compute_uncertainty": "Uncertainty diagnostic",
    }
    values = {
        "base_body_relative": "C7 body-relative",
        "base_translated_gravity_aligned": "C7 gravity-aligned",
        "direction_aware_extension": "Direction-aware extension",
        "trial_start": "Trial start",
        "trial_end": "Trial end",
        "mapped_time": "Exact mapped video frame/time",
        "same_trial": "Automatic—from each trial",
    }
    for setting in study.settings:
        label = labels.get(setting.key, setting.label)
        value = values.get(setting.value, setting.value)
        if parent is not None and setting.key == "static_calibration":
            rows.append("Calibration windows: Per-trial saved RUN intervals — Shared")
            for trial_id in trial_ids:
                row = evidence.get(trial_id)
                if row is None:
                    rows.append(f"Trial {trial_id}: Not available in this RUN; new Processing RUN required")
                    continue
                mode = row.get("calibration_diagnostics", {}).get("selection_mode")
                request = parent.context.get("calibration_by_trial", {}).get(trial_id, {}).get("request")
                source = (
                    "Data manual review"
                    if request == "reviewed_window" or mode == "reviewed_explicit"
                    else "Data default (automatic)"
                    if mode == "automatic_quietest"
                    else "Saved RUN window (original selection not recorded)"
                )
                window = row.get("calibration_window_s", ())
                interval = (
                    f"{window[0]:.4g}–{window[1]:.4g} s (trial time)"
                    if len(window) == 2
                    else "Interval not recorded"
                )
                rows.append(f"Trial {trial_id}: {source} · {interval}")
            rows.append("Calibration acceptance limits: Per-trial values saved in the RUN — Shared")
            continue
        if parent is not None and setting.key == "functional_axis":
            value = "Automatic—from each trial; exact saved axes reused"
        if setting.key == "compute_uncertainty":
            value = (
                "Calculated (diagnostic, not a validated confidence interval)"
                if value == "True"
                else "Disabled in selected RUN"
            )
        if parent is not None and setting.key == "automatic_static_window_s":
            # No window search happens in Methods: the chosen sample interval,
            # including a default-selected one, is already frozen in the parent.
            continue
        rows.append(f"{label[:1].upper()}{label[1:]}: {value} — {setting.role.value}")
    if parent is not None:
        geometry = parent.context.get("processing_geometry", {})
        kind = geometry.get("source_kind", parent.diagnostics.get("initial_geometry", {}).get("source_kind"))
        name = {"workbook": "Workbook coordinates", "video_holder_geometry": "Video mapping"}.get(
            kind, "Selected RUN geometry (source type not recorded)"
        )
        if parent.context.get("processing_geometry_sources"):
            name = "Per-trial video geometry / workbook fallback"
        rows.append(f"Geometry source: {name} — Shared")
        alignments = parent.context.get("trial_video_alignments", {})
        mapped = [alignments[trial] for trial in trial_ids if trial in alignments]
        if mapped:
            covered = sum(record.get("status") == "covered" for record in mapped)
            rows.append("Trial/video timing: Saved per-trial Segment start + aligned IMU duration; "
                        "unit time scale — Shared")
            rows.append(f"Video coverage: {covered}/{len(trial_ids)} trials covered in this RUN; "
                        "manual registration, not hardware synchronization")
        else:
            rows.append("Trial/video timing: Not retained in this RUN; reprocess for video comparisons")
        if kind == "video_holder_geometry":
            metadata = geometry.get("metadata", {})
            if parent.context.get("processing_geometry_by_trial"):
                rows.append("Video geometry anchor: Actual tracked pose at each "
                            "aligned Segment start — Shared")
                for trial in trial_ids:
                    snapshot = parent.context["processing_geometry_by_trial"].get(trial, {})
                    if snapshot.get("source_kind") == "workbook":
                        reason = parent.context.get("processing_geometry_sources", {}).get(
                            trial, {}).get("fallback_reason", "Workbook geometry frozen in selected RUN")
                        rows.append(f"Trial {trial}: Workbook coordinates; saved workbook anchor; {reason}")
                        continue
                    pose = snapshot.get("metadata", {})
                    time = pose.get("reference_timestamp_s", "unavailable")
                    seed = pose.get("tracking_initialization_frame", "unavailable")
                    rows.append(f"Trial {trial}: Video time {time} s; Tracking seed frame {seed}")
            else:
                rows.append(
                f"Mapped reference: Frame {metadata.get('reference_frame', 'not recorded')} · "
                f"Video time {metadata.get('reference_timestamp_s', 'not recorded')} s — Shared"
                )
    return "\n".join(rows)
