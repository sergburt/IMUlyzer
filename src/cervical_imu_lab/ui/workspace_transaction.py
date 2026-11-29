"""Park an exact live workspace while a separate candidate is installed.

The window shell stays stable. Scientific owners are never cloned or serialized:
rollback restores the original objects, including unsaved state and selections.
"""

from time import perf_counter

from PySide6.QtCore import QCoreApplication, QEvent, QObject, QTimer
from shiboken6 import isValid

from cervical_imu_lab.loading_diagnostics import loading_event, loading_stage


def _restore_attributes(owner, saved):
    for key in set(vars(owner)) - set(saved):
        delattr(owner, key)
    vars(owner).update(saved)


def _retire(window, state, root, lease=None):
    """Only retired owners are touched; their signals remain blocked."""
    pending = False
    for name in ("_deferred_workspace", "analysis_workspace", "methods_workspace", "model3d_workspace",
                 "video_tracking_tab", "imu_comparison_tab", "jobs"):
        owner = state.get(name)
        if owner is not None and isValid(owner):
            try:
                with loading_stage(f"Stop retired {name}", nested_only=True, observe=False):
                    if owner.shutdown() is False:
                        pending = True
            except Exception:
                pending = True
    algorithm = state.get("algorithm_tab")
    if algorithm is not None and isValid(algorithm):
        try:
            with loading_stage("Stop retired Processing services", nested_only=True, observe=False):
                library = algorithm.geometry_controls.tracking_library
                if library is not None:
                    library.shutdown()
                algorithm.video_overlay.shutdown()
        except Exception:
            pending = True
    if pending:
        # Never delete a still-running QThread. Retain the detached, blocked
        # owner for explicit close cleanup instead of risking process failure.
        window._retired_workspace_owners = [
            *getattr(window, "_retired_workspace_owners", ()), (state, root, lease)
        ]
        loading_event("Retired workspace awaiting service shutdown")
        return False
    if root is not None:
        root.deleteLater()
        # Failed Open may return directly to application shutdown. Dispose only
        # this stopped, detached tree now; a later event-loop turn is not a
        # reliable owner for mandatory file locks. Do not pump arbitrary events.
        with loading_stage("Destroy retired Qt workspace", nested_only=True, observe=False):
            QCoreApplication.sendPostedEvents(root, QEvent.Type.DeferredDelete)
    if lease is not None:
        if root is not None and isValid(root):
            root.destroyed.connect(lambda *_: lease.close())
        else:
            lease.close()
    for name in ("clock", "jobs"):
        owner = state.get(name)
        if owner is not None and isValid(owner):
            owner.deleteLater()
    return True


def retire_pending_workspaces(window):
    pending = getattr(window, "_retired_workspace_owners", ())
    window._retired_workspace_owners = []
    for state, root, lease in pending:
        _retire(window, state, root, lease)
    return not window._retired_workspace_owners


class WorkspaceTransaction:
    """Exclusive GUI-thread ownership transaction with a parked rollback target."""

    def __init__(self, window, controller):
        self.window, self.controller = window, controller
        self.window_state = dict(vars(window))
        self.controller_state = dict(vars(controller))
        self.root = window.centralWidget()
        self.geometry = window.saveGeometry()
        self.status = window.statusBar().currentMessage()
        self.progress_visible = not window.progress.isHidden()
        self.chrome_suspended = getattr(window.chrome, "_workspace_suspended", False)
        getter = getattr(window.adapter, "get_geometry_provider", None)
        self.geometry_provider = getter() if getter is not None else None
        self.has_geometry_provider = getter is not None
        # CorpusWorkbenchAdapter invalidates this cache in its provider setter.
        # Retain immutable analysis objects, not a second numerical copy.
        cache = getattr(window.adapter, "_cache", None)
        self.adapter_cache = cache if isinstance(cache, dict) else None
        self.adapter_cache_items = dict(cache) if self.adapter_cache is not None else None
        self.staged = self.committed = False
        self.recovery_discard = None
        self.started = perf_counter()
        self.signal_states = []
        self.timers = []
        self.candidate_paint_root = None
        self.candidate_updates_enabled = None

    def __enter__(self):
        w, c = self.window, self.controller
        w.chrome._workspace_suspended = True
        # Capture before creating SessionLoadIO, so its progress/cancel timers
        # and worker are never suspended with the old workspace.
        roots = [self.root, w.clock, w.jobs, w.chrome.bar]
        objects = {item for root in roots if root is not None
                   for item in (root, *root.findChildren(QObject)) if isValid(item)}
        timers = {item for item in objects if isinstance(item, QTimer)}
        timers.update((w._preview_timer, c.preview_save_timer, c.timer,
                       c.recovery_timer, w.interface_scale._timer))
        self.timers = [(timer, timer.isActive(), timer.interval()) for timer in timers]
        for timer, _, _ in self.timers:
            timer.stop()
        self.signal_states = [(item, item.blockSignals(True)) for item in objects]
        c._epoch += 1
        c._pending_auto = c._save_again = False
        return self

    def stage(self):
        w, c = self.window, self.controller
        self.staged = True  # Partial constructors also roll back to the old tree.
        w.menuBar().removeEventFilter(w.chrome)
        w.chrome.bar.setParent(self.root)
        w.chrome.bar.hide()
        w.takeCentralWidget()
        self.root.hide()
        for name in ("progress", "status_generation"):
            widget = getattr(w, name)
            w.statusBar().removeWidget(widget)
            widget.setParent(self.root)
            widget.hide()
        connection = getattr(c, "_result_connection", None)
        if connection is not None:
            QObject.disconnect(connection)
        c._result_connection = None
        w._create_session_workspace()
        # Installation updates many hidden plot/control dependencies. Suppress
        # only candidate artwork, not the window shell or progress/cancel
        # dialog; the Qt loop, validation, signals and workers still run.
        # Never change the parked rollback target's update-enabled state.
        self.candidate_paint_root = w.centralWidget()
        if self.candidate_paint_root is not None:
            self.candidate_updates_enabled = self.candidate_paint_root.updatesEnabled()
            self.candidate_paint_root.setUpdatesEnabled(False)

    def commit(self):
        """No cancellation or fallible evidence installation after this point."""
        self.committed = True
        self.controller._install_started = False
        self.controller._epoch += 1
        self.controller._pending_auto = self.controller._save_again = False
        if self.candidate_paint_root is not None and isValid(self.candidate_paint_root):
            # Qt schedules one repaint when updates are re-enabled, preserving
            # explicitly disabled child widgets. Rollback retires this root
            # without re-enabling it, and never suppresses the original tree.
            self.candidate_paint_root.setUpdatesEnabled(self.candidate_updates_enabled)
        try:
            _retire(self.window, self.window_state, self.root,
                    self.controller_state.get("_snapshot_lease"))
        except Exception:
            self.window._retired_workspace_owners = [
                *getattr(self.window, "_retired_workspace_owners", ()),
                (self.window_state, self.root, self.controller_state.get("_snapshot_lease")),
            ]
            self.controller.warnings.append("Session opened; retired workspace cleanup will retry on close.")
            loading_event("Committed session retained after cleanup warning")
        # Persistent monitoring belongs to the window shell; old preview and
        # autosave timers must not become requests against the new experiment.
        persistent = (self.controller.timer, self.controller.recovery_timer)
        for timer, active, interval in self.timers:
            if timer in persistent and active and isValid(timer):
                try:
                    timer.start(interval)
                except RuntimeError:
                    self.controller.warnings.append("Session opened; a status timer could not restart.")
        if self.recovery_discard is not None:
            try:
                self.controller.store.clear_recovery(self.recovery_discard)
            except Exception as exc:
                self.controller.warnings.append(f"Previous recovery draft could not be removed: {exc}")
        loading_event("Session workspace transaction committed")

    def rollback(self):
        w, c = self.window, self.controller
        epoch = c._epoch + 1  # Never revive candidate or old queued-save epochs.
        candidate = dict(vars(w)) if self.staged else None
        candidate_root = w.takeCentralWidget() if self.staged else None
        candidate_lease = getattr(c, "_snapshot_lease", None)
        if self.staged:
            # Candidate signals/timers remain inert during retirement and after
            # restoring aliases to the prior owner.
            if candidate_root is not None:
                candidate_root.hide()
                for item in (candidate_root, *candidate_root.findChildren(QObject)):
                    if isValid(item):
                        item.blockSignals(True)
                        if isinstance(item, QTimer):
                            item.stop()
            chrome = candidate.get("chrome")
            if chrome is not self.window_state.get("chrome") and chrome is not None and isValid(chrome):
                w.menuBar().removeEventFilter(chrome)
                if candidate_root is not None:
                    chrome.bar.setParent(candidate_root)
                chrome.bar.hide()
            for name in ("progress", "status_generation"):
                widget = candidate.get(name)
                if widget is not self.window_state.get(name) and widget is not None and isValid(widget):
                    w.statusBar().removeWidget(widget)
                    if candidate_root is not None:
                        widget.setParent(candidate_root)
            connection = getattr(c, "_result_connection", None)
            if connection is not None:
                QObject.disconnect(connection)
        _restore_attributes(w, self.window_state)
        _restore_attributes(c, self.controller_state)
        c._epoch = epoch
        c._install_started = False
        w._session_restoring = True
        if self.has_geometry_provider:
            if self.geometry_provider is None:
                reset = getattr(w.adapter, "reset_geometry_provider", None)
                if reset is not None:
                    reset()
            else:
                w.adapter.set_geometry_provider(self.geometry_provider)
        if self.adapter_cache is not None:
            self.adapter_cache.clear()
            self.adapter_cache.update(self.adapter_cache_items)
            w.adapter._cache = self.adapter_cache
        if self.staged:
            w.setCentralWidget(self.root)
            self.root.show()
            w._menu_row_layout.addWidget(w.chrome.bar, 1)
            w.chrome.bar.show()
            w.menuBar().installEventFilter(w.chrome)
            w.statusBar().addPermanentWidget(w.status_generation)
            w.statusBar().addPermanentWidget(w.progress)
            w.status_generation.show()
            w.progress.setVisible(self.progress_visible)
            c._result_connection = w.resultDisplayed.connect(c.result_available)
            w.restoreGeometry(self.geometry)
        w.chrome._workspace_suspended = self.chrome_suspended
        # Preserve the paused instant, not elapsed wall time spent loading.
        paused = perf_counter() - self.started
        w.clock._last_tick += paused
        video = self.window_state.get("video_tracking_tab")
        if video is not None and hasattr(video, "_play_started_wall_s"):
            video._play_started_wall_s += paused
        for item, previous in self.signal_states:
            if isValid(item):
                item.blockSignals(previous)
        for timer, active, interval in self.timers:
            if isValid(timer):
                timer.stop()
                if active:
                    timer.start(interval)
        w.statusBar().showMessage(self.status)
        if self.staged:
            owned_candidate = {key: value for key, value in candidate.items()
                               if value is not self.window_state.get(key)}
            _retire(w, owned_candidate, candidate_root,
                    candidate_lease if candidate_lease is not getattr(c, "_snapshot_lease", None) else None)
        elif candidate_lease is not getattr(c, "_snapshot_lease", None) and candidate_lease is not None:
            candidate_lease.close()
        if c._pending_auto:
            QTimer.singleShot(0, lambda: c._save_completed() if c._epoch == epoch else None)
        loading_event("Previous session workspace restored without recalculation")

    def __exit__(self, kind, *_args):
        if not self.committed:
            try:
                self.rollback()
            except BaseException:
                # The controller's last-resort quarantine remains available
                # for a damaged Qt owner or an exceptional cleanup failure.
                self.controller._install_started = True
                raise
