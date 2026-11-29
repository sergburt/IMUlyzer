"""Metadata-first indexed-session ownership and exact, on-demand tab hydration.

Descriptors are not scientific evidence. Untouched owners retain their original
snapshot state and artifacts when saved; no lazy default may erase saved work.
"""

from __future__ import annotations

import copy
import shutil
from concurrent.futures import CancelledError, ThreadPoolExecutor
from pathlib import Path
from threading import Event
from time import monotonic

from PySide6.QtCore import QObject, Qt, QTimer
from PySide6.QtWidgets import QProgressDialog

from cervical_imu_lab.loading_diagnostics import (
    loading_event,
    loading_log_path,
    loading_observer,
    loading_stage,
)

from .tab_load_progress import TabLoadProgress, TimingHistory, timing_key

GROUPS = ("processing", "video", "methods", "analysis")
TAB_GROUP = {"data_qc": "processing", "model3d": "video", **{key: key for key in GROUPS}}
SETTINGS_GROUP = {
    "project": "processing",
    "calibration": "processing",
    "algorithm": "processing",
    "_processing_video_segments": "processing",
    "overlay": "analysis",
    "differences": "analysis",
    "runs": "methods",
    "imu_comparison": "methods",
    "video_tracking": "video",
}
VIEW_GROUP = {
    "data_qc_view": "processing",
    "methods_view": "methods",
    "methods_view_name": "methods",
    "analysis": "analysis",
    "timing_sensitivity": "methods",
    "methods_study": "methods",
}
DOMAIN_GROUP = {
    "selected_trials": "processing",
    "project_active_row": "processing",
    "calibration_reviews": "processing",
    "calibration_request_mode": "processing",
    "context_video": "processing",
    "trial_sources": "processing",
    "playback": "processing",
    "comparison_active_trial": "methods",
    "comparison_identity_schema": "methods",
    "comparison_manifest": "methods",
    "comparison_current_id": "methods",
    "comparison_evidence": "methods",
    "comparison_panel_hidden": "methods",
    "runs_selected_id": "methods",
    "timing_sensitivity": "methods",
    "analysis_figure_artifacts": "analysis",
}
GRAPH_GROUP = {
    "current_id": "processing",
    "context_proxy_time": "processing",
    "context_proxy_angle": "processing",
    "geometry": "processing",
    "processing_video_geometry": "processing",
    "processing_tracking_selections": "processing",
    "processing_allow_workbook_fallback": "processing",
}


def metadata_preflight(payload, root, prepared, *, verification="fast"):
    """Validate small indexes and controls without resolving a numerical RUN."""
    from cervical_imu_lab.persistence.session_history import RunHistoryCatalogue, load_session_graph

    from .session_bindings import SUPPORTED_SCHEMAS, _owned, _preflight_consolidated_state

    if payload.get("schema") not in SUPPORTED_SCHEMAS:
        raise ValueError("Unsupported workspace session schema")
    if not isinstance(payload.get("settings"), dict) or not isinstance(payload.get("domain"), dict):
        raise ValueError("Invalid workspace domain/settings")
    graph = load_session_graph(_owned(root, payload["result_graph"]), verify_all=False,
                               verification=verification)
    catalogue = graph["runs"]
    if not isinstance(catalogue, RunHistoryCatalogue):
        raise ValueError("Metadata-first restoration requires indexed history")
    prepared.begin(root)
    graph["runs"] = dict(catalogue.descriptors)
    graph["_history_catalogue"] = catalogue
    # Heavy auxiliary payloads are schema/identity checked at their owner gate.
    # The envelope and exact selections are still validated at session open.
    domain = payload["domain"]
    from .retired_workspace import validate_retired_envelope

    validate_retired_envelope(domain, root)
    _preflight_consolidated_state(domain)
    prepared.graph, prepared.domain = graph, domain
    prepared.metadata_only = True
    prepared.ready = True
    loading_event(
        "Indexed session metadata prepared", run_descriptors=len(catalogue), numerical_runs_loaded=0
    )


class DeferredWorkspace(QObject):
    """One owner per installed session, with one queued job per exact tab group."""

    def __init__(self, window, payload, root, prepared):
        super().__init__(window.centralWidget())
        self.window, self.payload, self.root, self.prepared = window, payload, Path(root), prepared
        self.states = {key: "unloaded" for key in GROUPS}
        self.errors = {}
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="session-hydration")
        self._jobs = {}
        self._closed = False
        self._token = object()
        self._dialog = None
        self._dialog_group = None
        self._started = {}
        self._progress = {}
        self._timing_keys = {}
        log_path = loading_log_path()
        self._timings = TimingHistory(
            None if log_path is None else log_path.parent / "tab-loading-timings.json"
        )
        self._progress_refresh_at = 0.0
        self._callbacks = {}
        self._job_payloads = {}
        self._timer = QTimer(self)
        self._timer.setInterval(40)
        self._timer.timeout.connect(self._poll)
        for key, widget in window._workspace_widgets.items():
            if key in TAB_GROUP:
                artifact_browser = key == "analysis" and (
                    window.analysis_workspace.has_saved_artifacts
                    or window.analysis_workspace.current_view == "supplementary")
                widget.setEnabled(artifact_browser)
                widget.setToolTip(
                    "Saved workspace not loaded yet; select this tab to load its exact saved inputs."
                )
        self.destroyed.connect(lambda *_: self.close())

    @property
    def busy(self):
        return bool(self._jobs)

    def ready(self, group):
        return self.states.get(group) == "ready"

    def state_for_widget(self, widget):
        for key, item in self.window._workspace_widgets.items():
            if widget is item:
                return TAB_GROUP.get(key)
        return None

    def activate(self, widget):
        group = self.state_for_widget(widget)
        if group is None or self.ready(group):
            return False
        if group == "analysis" and self.window.analysis_workspace.has_saved_artifacts:
            return False  # Saved artwork browser needs no numerical source.
        if group == "analysis" and self.window.analysis_workspace.current_view == "supplementary":
            widget.setEnabled(True)
            return False  # Methods evidence is requested by explicit Supplementary generation.
        if group not in self._jobs:
            self.request(group)
        return True

    def request(self, group):
        if group not in GROUPS:
            raise ValueError(f"Workspace is unavailable or retired: {group}")
        if self._closed or self.ready(group) or group in self._jobs:
            return
        from .deferred_workspace_restore import prepare_group

        cancel = Event()
        token = self._token
        self.states[group] = "loading"
        self.errors.pop(group, None)
        payload = self.payload
        if group == "analysis":
            state = self.window.analysis_workspace.capture_state()
            domain = {
                **payload["domain"],
                "consolidated_views": {**payload["domain"].get("consolidated_views", {}), "analysis": state},
            }
            payload = {**payload, "domain": domain}
            # Figure browsing was allowed before requesting numeric inputs. Keep
            # that latest exact view, and prevent same-owner edits mid-handoff.
            self.window.analysis_workspace.setEnabled(False)
        self._job_payloads[group] = payload
        progress = TabLoadProgress()
        self._progress[group] = progress
        self._timing_keys[group] = timing_key(
            payload, group, self.prepared.graph["_history_catalogue"],
            getattr(self.window, "_deferred_shared_video_installed", False),
        )

        def prepare():
            progress.begin()
            row = progress.snapshot()
            loading_event("Deferred tab worker started", group=group,
                          queue_seconds=round(row["queue_seconds"], 3))
            with loading_observer(progress.observe):
                return prepare_group(payload, self.root, self.prepared, group, cancel)

        future = self._executor.submit(prepare)
        self._jobs[group] = (future, cancel, token)
        self._started[group] = monotonic()
        self._timer.start()
        self._show_progress(group)
        loading_event("Deferred tab hydration started", group=group)

    def defer_action(self, group, callback):
        """Run an explicit user handoff only after the destination was restored."""
        if self.ready(group):
            return False
        self._callbacks.setdefault(group, []).append(callback)
        self.request(group)
        return True

    def _show_progress(self, group):
        if self._dialog is not None:
            self._dialog.blockSignals(True)
            self._dialog.close()
            self._dialog.deleteLater()
        dialog = QProgressDialog(
            f"Loading exact saved {group} inputs…\nOther tabs and session history remain available.",
            "Cancel loading",
            0,
            0,
            self.window.centralWidget(),
        )
        dialog.setWindowTitle("Load saved view")
        dialog.setWindowModality(Qt.WindowModality.NonModal)
        dialog.setAutoClose(False)
        dialog.setMinimumDuration(0)
        dialog.canceled.connect(lambda: self.cancel(group))
        dialog.show()
        self._dialog = dialog
        self._dialog_group = group
        self._refresh_progress(force=True)

    def _refresh_progress(self, *, force=False):
        if self._dialog is None or self._dialog_group not in self._progress:
            return
        now = monotonic()
        if not force and now < self._progress_refresh_at:
            return
        self._progress_refresh_at = now + .2
        group = self._dialog_group
        job = self._jobs.get(group)
        self._dialog.setLabelText(self._progress[group].label(
            group, self._timings.range(self._timing_keys.get(group)),
            cancelling=job is not None and job[1].is_set(),
        ))

    def cancel(self, group):
        job = self._jobs.get(group)
        if job:
            job[1].set()
            job[0].cancel()
            self._refresh_progress(force=True)

    def _poll(self):
        from .deferred_workspace_restore import install_group
        from .session_widget_state import blocked_tree

        w = self.window
        self._refresh_progress()
        for group, (future, cancel, token) in tuple(self._jobs.items()):
            if not future.done():
                continue
            del self._jobs[group]
            if (
                self._closed
                or token is not self._token
                or getattr(w, "_deferred_workspace", None) is not self
            ):
                self._job_payloads.pop(group, None)
                continue
            try:
                result = future.result()
                if cancel.is_set():
                    raise CancelledError()
                # Loading must not mark unrelated edits saved. Controls can be
                # edited in already-ready owners while this worker is running.
                pending_edit = w.sessions.dirty or w.sessions.signature() != w.sessions._baseline
                previous = w._session_restoring
                w._session_restoring = True
                self._progress[group].installing()
                self._refresh_progress(force=True)
                try:
                    with blocked_tree(w.centralWidget()), loading_stage(f"Install deferred {group} view"):
                        warnings = install_group(
                            w, self._job_payloads.pop(group, self.payload), self.root, result, group
                        )
                finally:
                    w._session_restoring = previous
                self.states[group] = "ready"
                if group == "processing" and w.tabs.currentWidget() is w.algorithm_tab:
                    # The first tab visit returned early to start hydration.
                    # Resume its overlay now, after leaving restoration mode.
                    w.algorithm_tab.video_overlay.activate()
                for key, widget in w._workspace_widgets.items():
                    if TAB_GROUP.get(key) == group:
                        widget.setEnabled(True)
                        widget.setToolTip("")
                w.sessions.warnings.extend(
                    message for message in warnings if message not in w.sessions.warnings
                )
                # Hydration restores saved state; it is not an investigator edit.
                w.sessions._baseline = w.sessions.signature()
                w.sessions.dirty = pending_edit
                w.sessions.refresh(reload_library=False)
                timings = self._progress[group].snapshot()
                self._timings.record(self._timing_keys[group], timings["active_seconds"])
                loading_event(
                    "Deferred tab hydration completed",
                    group=group,
                    elapsed_seconds=round(monotonic() - self._started[group], 3),
                    queue_seconds=round(timings["queue_seconds"], 3),
                    active_seconds=round(timings["active_seconds"], 3),
                    install_seconds=round(timings["install_seconds"], 3),
                )
                from .tab_load_progress import duration_text

                w.statusBar().showMessage(
                    f"Saved {group} view ready in {duration_text(timings['elapsed'])} "
                    f"(waiting {duration_text(timings['queue_seconds'])}); exact source restored."
                )
                for callback in self._callbacks.pop(group, ()):
                    try:
                        callback()
                    except Exception as exc:
                        w.statusBar().showMessage(
                            f"Saved {group} is ready, but the requested action failed: {exc}"
                        )
            except CancelledError:
                self._callbacks.pop(group, None)
                self.states[group] = "unloaded"
                w.statusBar().showMessage(
                    f"Loading {group} cancelled. Saved state retained; reselect the tab to retry."
                )
                loading_event(
                    "Deferred tab hydration cancelled",
                    group=group,
                    elapsed_seconds=round(monotonic() - self._started[group], 3),
                )
            except Exception as exc:
                self._callbacks.pop(group, None)
                self.states[group] = "failed"
                self.errors[group] = str(exc)
                message = (
                    f"Saved {group} view unavailable: {exc}. No substitute selected; saved state retained."
                )
                w.sessions.warnings.append(message)
                w.statusBar().showMessage(message)
                loading_event(
                    "Deferred tab hydration failed",
                    group=group,
                    error_type=type(exc).__name__,
                    error=str(exc),
                    elapsed_seconds=round(monotonic() - self._started[group], 3),
                )
            self._job_payloads.pop(group, None)
            if group == "analysis" and not self.ready(group) and w.analysis_workspace.has_saved_artifacts:
                w.analysis_workspace.setEnabled(True)
            if self._dialog is not None and self._dialog_group == group:
                self._dialog.blockSignals(True)
                self._dialog.close()
                self._dialog.deleteLater()
                self._dialog = None
                self._dialog_group = None
        if not self._jobs:
            self._timer.stop()

    def close(self):
        self._closed = True
        self._token = object()
        for future, cancel, _ in self._jobs.values():
            cancel.set()
            future.cancel()
        self._executor.shutdown(wait=False, cancel_futures=True)
        from shiboken6 import isValid

        if self._dialog is not None and isValid(self._dialog):
            self._dialog.blockSignals(True)
            self._dialog.close()
            self._dialog.deleteLater()
        self._dialog = None
        self._dialog_group = None

    def shutdown(self, timeout_ms=0):
        self.close()
        return all(future.done() for future, _, _ in self._jobs.values())

    def merge(self, current, saved, ownership):
        result = dict(current)
        for key, group in ownership.items():
            if not self.ready(group):
                if key in saved:
                    result[key] = copy.deepcopy(saved[key])
                else:
                    result.pop(key, None)
        return result

    def settings(self, current):
        result = self.merge(current, self.payload["settings"], SETTINGS_GROUP)
        controls = dict(result.get("_consolidated_controls", {}))
        old = self.payload["settings"].get("_consolidated_controls", {})
        for key, group in (("data_qc", "processing"), ("methods", "methods")):
            if not self.ready(group) and key in old:
                controls[key] = copy.deepcopy(old[key])
        result["_consolidated_controls"] = controls
        return result

    def views(self, current):
        ownership = dict(VIEW_GROUP)
        # Artifact-only browsing still changes legitimate view preferences,
        # while Analysis.capture_state preserves its unresolved exact source.
        if (self.window.analysis_workspace.has_saved_artifacts
                or self.window.analysis_workspace.current_view == "supplementary"):
            ownership.pop("analysis", None)
        return self.merge(current, self.payload["domain"].get("consolidated_views", {}), ownership)

    def graph(self, current):
        return self.merge(current, self.prepared.graph, GRAPH_GROUP)

    def domain(self, current):
        ownership = dict(DOMAIN_GROUP)
        if self.window.analysis_workspace.has_saved_artifacts:
            ownership.pop("analysis_figure_artifacts", None)
        return self.merge(current, self.payload["domain"], ownership)

    def preserve_artifacts(self, target):
        """Copy original bytes, never alter original historical evidence."""
        target = Path(target).resolve()
        source = self.root.resolve()
        if target == source or target.is_relative_to(source):
            raise ValueError("Deferred capture must use a new directory outside the source snapshot")
        self.prepared.snapshot_lease.assert_intact() if self.prepared.snapshot_lease is not None else None
        for path in source.rglob("*"):
            if not path.is_file():
                continue
            relative = path.relative_to(source)
            name = relative.as_posix()
            if name in {"payload.json", "manifest.json", "workspace/history.json"}:
                continue
            # A hydrated Video owner captures its current retained recordings.
            # Pre-copying their old folders both collides with export_retained's
            # copytree and risks carrying obsolete sidecars into edited records.
            # Unloaded Video still needs the exact original folders carried over.
            if self.ready("video") and (
                name == "video_tracking_history.json" or relative.parts[0] in {"video_sources", "v"}
            ):
                continue
            destination = target / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, destination)


def install_metadata(window, payload, root, prepared):
    """Install catalogues and exact saved choices; all numerical owners stay gated."""
    from PySide6.QtCore import QByteArray

    from .session_widget_state import control_inventory, restore_controls

    graph, domain = prepared.graph, payload["domain"]
    window.analysis_workspace.supplementary.restore_artifacts(root, domain.get("supplementary_artifacts"))
    window.chrome.restore_names(domain.get("run_display_names", {}))
    window._session_run_catalogue = graph["_history_catalogue"]
    window._session_history_bindings = {"ledger_ids": list(graph["ledger_ids"])}
    window._session_kept_preview_ids = set(graph.get("kept_preview_ids", ()))
    window._selected_trials = tuple(domain.get("selected_trials", ()))
    window.project_tab.trial_model._included = set(window._selected_trials)
    window._session_generated_evidence = [
        {**row, "resolved_artifact": str(Path(root) / row["artifact"])}
        for row in domain.get("generated_evidence", ())
        if row.get("artifact")
    ]
    from .session_bindings import TAB_ATTRIBUTES

    for key, attr in TAB_ATTRIBUTES.items():
        restore_controls(getattr(window, attr), payload["settings"].get(key, {}))
    # The loader is suspended: retain the exact saved choices now so that a
    # Video-first activation cannot auto-select newer external library entries.
    window.algorithm_tab.geometry_controls.restore_tracking_selection(
        graph.get("processing_tracking_selections", {})
    )
    window.runs_tab.set_runs(())
    window.algorithm_tab.set_runs(())
    # Reparented A/B selectors live in Methods rather than Runs. Record their
    # declarative keys on the GUI thread; workers only inspect saved values.
    prepared.methods_history_control_keys = tuple(
        key
        for key, widget in control_inventory(window.methods_workspace).items()
        if widget in (window.runs_tab.run_a, window.runs_tab.run_b, window.runs_tab.sensitivity_source)
    )
    views = domain.get("consolidated_views", {})
    saved_sessions_view = views.get("sessions_view", 0)
    window.sessions_tab.views.setCurrentIndex(saved_sessions_view if saved_sessions_view < 2 else 0)
    interface = domain.get("interface", {})
    window.interface_scale.set_percent(interface.get("scale", 100))
    window.hide_top_bar_action.setChecked(interface.get("top_bar_hidden", False))
    window._set_top_bar_hidden(interface.get("top_bar_hidden", False))
    if interface.get("geometry"):
        window.restoreGeometry(QByteArray.fromHex(interface["geometry"].encode("ascii")))
    if "analysis" in views:
        window.analysis_workspace.restore_state(views["analysis"], graph["runs"], defer_source=True)
    artifacts = domain.get("analysis_figure_artifacts")
    if artifacts is not None and hasattr(window.analysis_workspace, "restore_artifacts"):
        window.analysis_workspace.restore_artifacts(root, artifacts)
        window._analysis_artifacts_restored = True
    window._deferred_workspace = DeferredWorkspace(window, payload, root, prepared)
    loading_event(
        "Session metadata installed", numerical_views="deferred", run_descriptors=len(graph["runs"])
    )
    return [
        "Saved session opened. Numerical views load on selection; unvisited evidence is not yet verified."
    ]
