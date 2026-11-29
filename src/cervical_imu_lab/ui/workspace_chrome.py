"""Shared navigation chrome without numerical ownership or source substitution."""

from PySide6.QtCore import QEvent, QObject, Qt, QTimer
from PySide6.QtWidgets import QSizePolicy, QStyle, QStyleOptionMenuItem

from .run_selector import RunNames, RunSelector, RunSelectorProxy
from .sessions_tab import StepStatusBar
from .workflow_groups import GROUPS


class WorkspaceChrome(QObject):
    def __init__(self, window):
        super().__init__(window.tabs)
        self.window = window
        self.names = RunNames()
        window.runs_tab.run_model.run_names = self.names
        self._steps = {}
        self.review_keys = ()
        self._layout_timer = QTimer(self)
        self._layout_timer.setSingleShot(True)
        self._layout_timer.timeout.connect(self._size)
        window.menuBar().setStyleSheet(
            "QMenuBar { font-size: 10pt; } QMenuBar::item { padding: 4px 6px; }"
        )
        window.menuBar().setProperty("dynamicLayoutSize", True)
        window.menuBar().setNativeMenuBar(False)
        window.menuBar().setLayoutDirection(Qt.LayoutDirection.LeftToRight)
        self.bar = StepStatusBar(window, compact=True)
        self.bar.setProperty("sessionTransient", True)
        self.bar.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        previous_bars = window._menu_row.findChildren(
            StepStatusBar, options=Qt.FindChildOption.FindDirectChildrenOnly)
        for previous in previous_bars:
            previous.hide()
            previous.deleteLater()
        # A sibling layout cell cannot obscure the menus or trigger their
        # native overflow logic, including while a session swaps workspaces.
        window._menu_row_layout.addWidget(self.bar, 1)
        self.bar.show()
        self.selector = RunSelectorProxy(window.tabs)
        self.selector.row_filter = self._session_run_visible
        self.selector.source_enabled = self._run_selection_enabled
        self.selector.runActivated.connect(self._open_selected_run)
        for widget in (self.selector, self.bar, window.tabs.tabBar()):
            widget.setProperty("dynamicLayoutSize", True)
        window.tabs.setCornerWidget(self.selector, Qt.Corner.TopRightCorner)
        self.selector.show()
        window.tabs.installEventFilter(self)
        window.menuBar().installEventFilter(self)
        self.selector.installEventFilter(self)
        self.bar.saveRequested.connect(lambda: window.sessions.guarded(window.sessions.save))
        self.bar.completeRequested.connect(
            lambda: window.sessions.guarded(window.sessions.mark_complete_group, self.review_keys)
        )
        self.bar.backRequested.connect(lambda: window.tabs.setCurrentWidget(window.sessions.page))
        self.bar.nextRequested.connect(
            lambda: window.tabs.setCurrentIndex(min(window.tabs.currentIndex() + 1, window.tabs.count() - 1))
        )
        window.tabs.currentChanged.connect(self.sync)
        for views in (
            window.data_qc_workspace.views,
            window.methods_workspace.views,
            window.analysis_workspace.views,
        ):
            views.currentChanged.connect(self.sync)
        for selector in window.tabs.findChildren(RunSelector):
            selector.bind_names(self.names)
        window.analysis_workspace.use_global_run_selector()
        window.imu_comparison_tab.executed_result_combo.show()
        QTimer.singleShot(0, self.sync)

    def restore_names(self, payload):
        self.names.restore(payload)
        for selector in self.window.tabs.findChildren(RunSelector):
            selector.bind_names(self.names)
        self.selector.refresh()

    def current_group(self):
        current = self.window.tabs.currentWidget()
        return next(
            (key for key, widget in self.window._workspace_widgets.items() if widget is current), "sessions"
        )

    def update_steps(self, steps):
        self._steps = {step["key"]: step for step in steps}
        self.sync()

    def _defer_during_restore(self):
        if getattr(self.window, "_session_restoring", False):
            # Native corner layout can move the proxy again after our _size.
            # Do not race it with zero-delay correction during candidate
            # installation. The controller explicitly syncs the surviving
            # current owner after success/rollback; never poll this condition.
            self._layout_deferred = True
            self._layout_timer.stop()
            return True
        return False

    def sync(self, *_args):
        window = self.window
        if getattr(self, "_workspace_suspended", False) or getattr(window, "chrome", self) is not self:
            return
        if self._defer_during_restore():
            return
        self._layout_deferred = False
        self._layout_timer.stop()
        group = self.current_group()
        if group == "processing" and getattr(self, "_previous_group", None) != group:
            window.algorithm_tab.geometry_controls.refresh(offer_draft=True)
        self._previous_group = group
        keys = tuple(key for key in GROUPS.get(group, ()) if self._steps.get(key, {}).get("required"))
        self.review_keys = keys
        steps = [self._steps[key] for key in keys]
        statuses = {step["status"] for step in steps}
        status = (
            "complete"
            if statuses == {"complete"}
            else next(
                (
                    value
                    for value in ("needs_update", "blocked", "in_progress", "not_started", "awaiting_review")
                    if value in statuses
                ),
                "not_required",
            )
        )
        controller = getattr(window, "sessions", None)
        record = getattr(controller, "record", None)
        self.bar.set_state(
            record["name"] if record else "",
            window.tabs.tabText(window.tabs.currentIndex()),
            status,
            getattr(controller, "dirty", False),
            "\n".join(f"{step['title']}: {step['status']} — {step.get('detail', '')}" for step in steps),
        )
        self.bar.complete_button.setEnabled(bool(record and keys))
        self.bar.next_button.setEnabled(window.tabs.currentIndex() < window.tabs.count() - 1)
        next_index = min(window.tabs.currentIndex() + 1, window.tabs.count() - 1)
        self.bar.next_button.setToolTip(
            f"Next: {window.tabs.tabText(next_index)}. Navigation only; no save, completion or computation."
        )
        source = None
        self._run_opens_analysis = group in {"sessions", "data_qc", "processing"}
        if self._run_opens_analysis:
            source = window.analysis_workspace.source_selector
        if group in {"analysis", "video"}:
            source = window.analysis_workspace.source_selector
        elif group == "methods":
            source = window.analysis_workspace.source_selector
        self.selector.bind(source)
        self.selector.setVisible(group != "model3d")
        self._size()

    def _run_selection_enabled(self, source):
        manager = getattr(self.window, "_deferred_workspace", None)
        if (source is self.window.analysis_workspace.source_selector
                and manager is not None
                and manager.states.get("analysis") in {"unloaded", "failed"}):
            # The hidden numerical owner is gated until a RUN is chosen.
            # Its metadata selector is the way to request that load, so do
            # not inherit the ancestor's disabled state. Explicit disabling
            # of the selector itself and an active load remain respected.
            return source.isEnabledTo(source.parentWidget())
        return source.isEnabled()

    def _open_selected_run(self, reference):
        if self.selector.source is self.window.analysis_workspace.source_selector and reference:
            self.window.display_selected_run()
        if self._run_opens_analysis and reference:
            self.window.tabs.setCurrentWidget(self.window.analysis_workspace)

    def _session_run_visible(self, reference):
        if not isinstance(reference, dict) or reference.get("kind") != "primary_run":
            return True  # Other workspaces own typed study/receipt inventories.
        # The result graph also retains references used by views/calibration.
        # Those are not automatically members of this session's RUN catalogue.
        retained = set(self.window._session_kept_preview_ids) & set(self.window._session_all_runs)
        retained.update(result.run_id for result in self.window.ledger.values())
        catalogue = getattr(self.window, "_session_run_catalogue", None)
        if catalogue is not None:
            retained.update(getattr(self.window, "_session_history_bindings", {}).get("ledger_ids", ()))
            retained.update(key for key in self.window._session_kept_preview_ids if key in catalogue)
        return reference.get("id") in retained

    def _size(self):
        window = self.window
        if getattr(self, "_workspace_suspended", False) or getattr(window, "chrome", self) is not self:
            return
        if self._defer_during_restore():
            return
        menu = window.menuBar()
        # Retain the previous row/text center while reducing only button padding.
        menu_height = max(round(26 * menu.font().pointSizeF() / 10), menu.sizeHint().height())
        menu.setFixedHeight(menu_height)
        # Give the menu its own natural width, independent of the status strip.
        style = menu.style()
        spacing = style.pixelMetric(QStyle.PixelMetric.PM_MenuBarItemSpacing, None, menu)
        last = 2 * (style.pixelMetric(QStyle.PixelMetric.PM_MenuBarHMargin, None, menu)
                    + style.pixelMetric(QStyle.PixelMetric.PM_MenuBarPanelWidth, None, menu))
        for action in menu.actions():
            if not action.isVisible():
                continue
            option = QStyleOptionMenuItem()
            option.initFrom(menu)
            option.text = action.text()
            text_size = menu.fontMetrics().size(Qt.TextFlag.TextShowMnemonic, action.text())
            item_size = style.sizeFromContents(QStyle.ContentsType.CT_MenuBarItem, option, text_size, menu)
            last += item_size.width() + spacing
        menu.setFixedWidth(last + 20)
        window._menu_row.setFixedHeight(menu_height)
        self.bar.setFixedHeight(menu_height)
        # Do not stretch or shrink the existing equal-width navigation tabs.
        tab_bar = window.tabs.tabBar()
        height = max(
            (tab_bar.tabSizeHint(index).height() for index in range(tab_bar.count())),
            default=tab_bar.sizeHint().height(),
        )
        tab_bar.setFixedHeight(height)
        if self.selector.isHidden():
            tab_bar.setFixedWidth(min(tab_bar.sizeHint().width(), window.tabs.width()))
            return
        minimum = max(170, self.selector.fontMetrics().horizontalAdvance("RUN-20260912-999") + 44)
        available = window.tabs.width() - tab_bar.sizeHint().width() - 6
        width = max(minimum, available)
        if (getattr(self.selector, "chrome_width", None), getattr(self.selector, "chrome_height", None)) != (
            width,
            height,
        ) or self.selector.minimumHeight() != height:
            self.selector.chrome_width, self.selector.chrome_height = width, height
            self.selector.setFixedSize(width, height)
            self.selector.updateGeometry()
        tab_bar.setFixedWidth(
            min(tab_bar.sizeHint().width(), window.tabs.width() - self.selector.width() - 6)
        )
        self.selector.move(window.tabs.width() - self.selector.width(), tab_bar.y())

    def eventFilter(self, watched, event):  # noqa: N802
        if (getattr(self, "_workspace_suspended", False)
                or getattr(self.window, "chrome", self) is not self):
            return False
        if self._defer_during_restore():
            return False
        if watched is self.selector and event.type() == QEvent.Type.Move:
            if self.selector.y() != self.window.tabs.tabBar().y():
                if not self._layout_timer.isActive():
                    self._layout_timer.start(0)
        if event.type() in (
            QEvent.Type.Resize,
            QEvent.Type.FontChange,
            QEvent.Type.StyleChange,
            QEvent.Type.LayoutRequest,
        ):
            if not self._layout_timer.isActive():
                self._layout_timer.start(0)
        return False
