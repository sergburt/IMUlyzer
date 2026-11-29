"""Pure preparation / Qt installation boundary for individual saved owners."""

from __future__ import annotations

from concurrent.futures import CancelledError
from pathlib import Path
from types import SimpleNamespace

from cervical_imu_lab.loading_diagnostics import loading_event, loading_stage

SHARED_GROUPS = {"processing", "methods", "analysis", "video"}


def prepare_group(payload, root, original, group, cancel):
    """Worker-only reads. No widgets, source substitution, calculation or write."""
    from cervical_imu_lab.services.session_verification import session_verification_scope

    from .session_bindings import PreparedWorkspace, _owned
    from .session_load_io import _current

    def checkpoint():
        if cancel.is_set():
            raise CancelledError()

    if group not in SHARED_GROUPS:
        raise ValueError(f"Workspace is unavailable or retired: {group}")
    token = _current.set(SimpleNamespace(checkpoint=checkpoint, ui_thread=-1))
    try:
        with session_verification_scope(cancel=cancel), loading_stage(f"Prepare deferred {group} view"):
            checkpoint()
            result = PreparedWorkspace(root=Path(root), snapshot_lease=original.snapshot_lease)
            result.files = original.files
            graph = {**original.graph, "runs": dict(original.graph["runs"])}
            domain = payload["domain"]
            views = domain.get("consolidated_views", {})
            ids = set()
            if group == "processing":
                ids.add(graph.get("current_id"))
                for review in domain.get("calibration_reviews", {}).get("reviews", ()):
                    ids.add((review.get("acceptance") or {}).get("result_id"))
            elif group == "analysis":
                ids.add(views.get("analysis", {}).get("selected_run_id"))
            elif group == "video":
                selected = (payload.get("video", {}).get("imu_selection") or {}).get("run_id")
                ids.add(
                    selected if selected is not None else views.get("analysis", {}).get("selected_run_id")
                )
            elif group == "methods":
                ids.add(views.get("analysis", {}).get("selected_run_id"))
                ids.add(domain.get("runs_selected_id"))
                for key in ("run_a", "run_b", "sensitivity_source"):
                    selected = payload["settings"].get("runs", {}).get(key, {}).get("data")
                    if selected and selected != "__historical__":
                        ids.add(selected)
                controls = payload["settings"].get("_consolidated_controls", {}).get("methods", {})
                for key in original.methods_history_control_keys:
                    selected = controls.get(key, {}).get("data")
                    if selected and selected != "__historical__":
                        ids.add(selected)
            catalogue = graph["_history_catalogue"]
            for identity in sorted(ids - {None}):
                checkpoint()
                if identity not in catalogue:
                    raise ValueError(f"Exact saved {group} RUN is missing: {identity}")
                graph["runs"][identity] = catalogue.resolve(identity)
            if group == "methods":
                from cervical_imu_lab.persistence.comparison_bundle import load_comparison_bundle
                from cervical_imu_lab.services.comparison_registry import comparison_execution_key

                for row in payload.get("comparisons", ()):
                    checkpoint()
                    item = load_comparison_bundle(_owned(root, row["artifact"]))
                    expected = (
                        comparison_execution_key(item)
                        if domain.get("comparison_identity_schema")
                        else item.manifest.run_id
                    )
                    if expected != row["id"]:
                        raise ValueError("Saved comparison differs from its exact receipt")
                    result.comparisons[row["id"]] = item
                from cervical_imu_lab.persistence.methods_recovery import load_recovered_results

                from .session_bindings import restore_comparison_manifest

                result.comparisons.update(load_recovered_results(
                    original.recovery_snapshot_root or root, result.comparisons, checkpoint))
                result.comparison_manifest = restore_comparison_manifest(
                    domain.get("comparison_manifest"), result.comparisons, root)
            if group in SHARED_GROUPS:
                from cervical_imu_lab.services.shared_video_registry import SharedVideoRegistry

                from .session_video import load_shared_video_state

                if original.video_registry is not None:
                    result.video_registry = original.video_registry
                else:
                    shared = load_shared_video_state(payload.get("video", {}), root)
                    if shared is not None:
                        result.video_registry = SharedVideoRegistry.prepare_restore(shared)
                        original.video_registry = result.video_registry
            if group == "video":
                from .session_video import load_video_results

                result.video_graph = load_video_results(payload.get("video", {}), root, validate_shared=False)
            result.graph, result.domain = graph, domain
            result.ready = result.verified = True
            checkpoint()
            loading_event("Deferred exact inputs prepared", group=group, run_count=len(ids - {None}))
            return result
    finally:
        _current.reset(token)


def install_group(window, payload, root, prepared, group):
    """Install just the requested owner; hidden numerical tabs are untouched."""
    from cervical_imu_lab.services import RunMode, RunResult

    from .deferred_workspace import SETTINGS_GROUP
    from .session_bindings import TAB_ATTRIBUTES
    from .session_widget_state import restore_controls
    from .retired_workspace import active_controls

    graph, domain = prepared.graph, prepared.domain
    views = domain.get("consolidated_views", {})
    warnings = []
    for identity, result in graph["runs"].items():
        if isinstance(result, RunResult) and (
            result.mode is RunMode.COMMITTED or identity in window._session_kept_preview_ids
        ):
            window._session_all_runs[identity] = result
    # Shared data owner may already contain newer explicitly created live data;
    # restore the saved registry once, never roll back edits on another tab.
    if prepared.video_registry is not None and not getattr(window, "_deferred_shared_video_installed", False):
        registry = window.shared_video_registry
        if any(getattr(registry, name) for name in registry._RESTORE_FIELDS):
            raise ValueError("New live shared video evidence exists; the saved registry cannot replace it")
        registry.restore_prepared(prepared.video_registry)
        window._deferred_shared_video_installed = True
    elif group in SHARED_GROUPS and prepared.video_registry is None:
        # Legacy snapshots may have no shared registry. Once checked absent,
        # newly created shared evidence must still be captured before Video opens.
        window._deferred_shared_video_installed = True
    if group == "processing":
        _install_processing(window, payload, root, prepared, warnings)
    elif group == "analysis":
        state = views.get("analysis")
        if state is not None:
            window.analysis_workspace.restore_state(state, graph["runs"])
            if state.get("selected_run_id") and window.analysis_workspace._result is None:
                raise ValueError("Exact saved Analysis source could not be restored")
        if (
            domain.get("analysis_figure_artifacts") is not None
            and hasattr(window.analysis_workspace, "restore_artifacts")
            and not getattr(window, "_analysis_artifacts_restored", False)
        ):
            window.analysis_workspace.restore_artifacts(root, domain["analysis_figure_artifacts"])
            window._analysis_artifacts_restored = True
    elif group == "video":
        from dataclasses import replace

        from .session_video import restore_video

        warnings.extend(
            restore_video(
                window.video_tracking_tab,
                payload.get("video", {}),
                root,
                prepared=replace(prepared, video_registry=None, video_shared=None),
            )
        )
        selected = (payload.get("video", {}).get("imu_selection") or {}).get("run_id")
        if selected is None:
            selected = views.get("analysis", {}).get("selected_run_id")
            if selected is not None:
                warnings.append("Legacy Video source restored from its saved Analysis selection.")
        if selected is not None:
            # Do not hydrate or alter Analysis merely to supply Video's saved RUN.
            result = graph["runs"][selected]
            window.video_tracking_tab.set_imu_run(result)
    elif group == "methods":
        from .methods_session import migrate_legacy_methods_view, restore_methods_view
        from .session_bindings import _restore_comparison

        _restore_comparison(window, payload, graph, Path(root), warnings, prepared=prepared)
        window.runs_tab.set_runs(tuple(window._session_all_runs.values()))
        if domain.get("timing_sensitivity"):
            window.methods_workspace.timing_sensitivity.restore_artifact(domain["timing_sensitivity"])
        if "methods_study" in views:
            restore_methods_view(window, views["methods_study"])
        else:
            warnings.extend(migrate_legacy_methods_view(window, payload))
        window.methods_workspace.restore_view(views)
    else:
        raise ValueError(f"Unknown deferred workspace: {group}")
    for key, attr in TAB_ATTRIBUTES.items():
        if SETTINGS_GROUP.get(key) == group and group != "analysis":
            warnings.extend(restore_controls(getattr(window, attr), active_controls(payload["settings"].get(key, {}), key)))
    if group in {"processing", "methods"}:
        key, widget = (
            ("data_qc", window.data_qc_workspace)
            if group == "processing"
            else ("methods", window.methods_workspace)
        )
        warnings.extend(
            restore_controls(widget, active_controls(payload["settings"].get("_consolidated_controls", {}).get(key, {}), key))
        )
    if group == "methods":
        selected_run = domain.get("runs_selected_id")
        for row in range(window.runs_tab.run_model.rowCount()):
            if window.runs_tab.run_model.result_at(row).run_id == selected_run:
                window.runs_tab.table.selectRow(row)
                window.runs_tab._selected_run_changed(window.runs_tab.table.currentIndex(), None)
                break
        window.runs_tab._plot_sensitivity()
        window.methods_workspace.refresh_saved_comparison()
    if group in {"processing", "video"}:
        from .video_session_sources import sync_session_sources

        sync_session_sources(window.video_tracking_tab)
        # Do not populate the registry from the external library ahead of its
        # saved owner, or hash linked media for unrelated hidden tabs.
        window.algorithm_tab.geometry_controls.tracking_library.set_suspended(False)
    window._preview_timer.stop()
    return warnings


def _install_processing(w, payload, root, prepared, warnings):
    from cervical_imu_lab.services import RunResult

    from .session_bindings import _check_reference, _restore_geometry

    graph, domain = prepared.graph, prepared.domain
    _restore_geometry(w.adapter, graph.get("geometry"), warnings)
    controls = w.algorithm_tab.geometry_controls
    controls.restore_available(graph.get("processing_video_geometry"))
    controls.restore_tracking_selection(graph.get("processing_tracking_selections", {}))
    controls.restore_fallback(graph.get("processing_allow_workbook_fallback", False))
    w.current_result = graph["runs"].get(graph.get("current_id"))
    for identity in graph["ledger_ids"]:
        result = graph["runs"][identity]
        if isinstance(result, RunResult):
            w.ledger.commit(result)
    for tab in (w.runs_tab, w.algorithm_tab):
        tab.set_runs(w.ledger.values())
    if w.current_result is not None:
        for tab in (w.project_tab, w.calibration_tab, w.algorithm_tab):
            tab.set_result(w.current_result)
    w.project_tab.table.selectRow(domain.get("project_active_row", 0))
    w.calibration_tab._request_mode = domain.get("calibration_request_mode", "not_requested")
    w.calibration_tab.register_evidence_results(
        {key: value for key, value in graph["runs"].items() if isinstance(value, RunResult)}
    )
    w._sync_calibration_scope(restoring=True)
    if "calibration_reviews" in domain:
        w.calibration_tab.restore_reviews(domain["calibration_reviews"])
        w._sync_calibration_scope(restoring=True)
        review = w.calibration_tab.current_review
        if review is not None and review.acceptance is not None:
            from cervical_imu_lab.services.run_result_bundle import run_result_semantic_sha256

            accepted = graph["runs"].get(review.acceptance.result_id)
            if (
                accepted is not None
                and run_result_semantic_sha256(accepted) == review.acceptance.result_sha256
            ):
                w.calibration_tab.set_result(accepted)
            else:
                warnings.append(
                    "Saved calibration acceptance source is unavailable; no substitute was bound."
                )
    else:
        from cervical_imu_lab.persistence.hashing import canonicalize
        from cervical_imu_lab.services.calibration_review import configuration_sha256

        legacy = {
            "request": domain.get("calibration_request_mode", "not_requested"),
            "window_s": [w.calibration_tab.start_s.value(), w.calibration_tab.end_s.value()],
        }
        candidate, review = w.current_result, w.calibration_tab.current_review
        context = dict(candidate.context.get("calibration", {})) if candidate is not None else {}
        proven = (
            candidate is not None
            and review is not None
            and candidate.diagnostics.get("active_trial") == review.scope.trial_id
            and candidate.source_hashes.get(review.scope.trial_id) == review.scope.source_sha256
            and canonicalize({key: context.get(key) for key in legacy}) == canonicalize(legacy)
        )
        w.calibration_tab.migrate_legacy(
            legacy,
            proven_scope=review.scope if proven else None,
            config_sha256=configuration_sha256(candidate.parameters) if proven else None,
        )
    context = w.algorithm_tab.video
    source = _check_reference(domain.get("context_video"), warnings, "Context video")
    context._switching_segment = True
    if source:
        context.load_video(source)
    else:
        saved = domain.get("context_video")
        context._video_path = Path(saved["path"]) if saved else None
    context._switching_segment = False
    context.restore_segments(
        payload["settings"].get("_processing_video_segments"),
        w.algorithm_tab.active_trial_id(),
        load_source=source is not None,
    )
    context.restore_saved_proxy(source, graph.get("context_proxy_time"),
        graph.get("context_proxy_angle"),
    )
    from .video_session_sources import sync_session_sources

    sync_session_sources(w.video_tracking_tab)
    playback = domain.get("playback", {})
    w.clock.pause()
    if not w.algorithm_tab._refresh_trial_display():
        w.clock.set_range(playback.get("minimum", 0), playback.get("maximum", 1))
    w.clock.set_speed(playback.get("speed", 1))
    w.clock.set_loop(playback.get("loop", True))
    w.clock.seek(playback.get("time", 0))
    w.algorithm_tab._update_frame(w.clock.time)
    w.data_qc_workspace.views.setCurrentIndex(domain.get("consolidated_views", {}).get("data_qc_view", 0))
    w.algorithm_tab.video_overlay.retain_restored_verification()
