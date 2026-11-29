"""Shared progress/run chrome: exact identities and navigation-only actions."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
from PySide6.QtCore import QCoreApplication, QEvent, QSettings, Qt
from PySide6.QtWidgets import QComboBox
from shiboken6 import isValid

from cervical_imu_lab.services import DemoWorkbenchAdapter
from cervical_imu_lab.services.session_workflow import create_workflow
from cervical_imu_lab.ui.interface_scale import InterfaceScaleController
from cervical_imu_lab.ui.run_selector import RunNames, RunSelector, RunSelectorProxy
from cervical_imu_lab.ui.session_controller import SessionController
from cervical_imu_lab.ui.sessions_tab import StepStatusBar
from cervical_imu_lab.ui.workbench import WorkbenchWindow


def test_restore_defers_corner_feedback_without_a_polling_timer(qtbot, tmp_path, monkeypatch):
    from cervical_imu_lab.ui.workspace_chrome import WorkspaceChrome

    sizes = []
    original = WorkspaceChrome._size

    def size(chrome):
        sizes.append(chrome)
        return original(chrome)

    monkeypatch.setattr(WorkspaceChrome, "_size", size)
    window = WorkbenchWindow(DemoWorkbenchAdapter(), tmp_path,
                             session_root=tmp_path / "library", restore_session=False)
    qtbot.addWidget(window)
    window.sessions.can_close = lambda: True
    window.sessions.timer.stop()
    window.sessions.recovery_timer.stop()
    try:
        window.show()
        chrome = window.chrome
        window._session_restoring = True
        chrome._layout_timer.start(0)  # A correction already queued before loading.
        chrome.sync()
        count = len(sizes)
        for _ in range(20):
            chrome.selector.move(0, chrome.selector.y() + 1)
            QCoreApplication.sendEvent(window.tabs, QEvent(QEvent.Type.LayoutRequest))
        qtbot.wait(35)
        assert chrome._layout_deferred and not chrome._layout_timer.isActive()
        assert len(sizes) == count
        # No source selection or numerical work is needed to release the batch.
        window._session_restoring = False
        chrome.sync()
        assert not chrome._layout_deferred
        assert sizes[-1] is chrome
        assert chrome.selector.y() == window.tabs.tabBar().y()
    finally:
        window._session_restoring = False
        window.close()


def test_run_aliases_are_unique_stable_and_do_not_rewrite_identity(qtbot):
    names = RunNames()
    a, b = RunSelector(), RunSelector()
    qtbot.addWidget(a)
    qtbot.addWidget(b)
    a.bind_names(names)
    b.bind_names(names)
    identity = "RUN-20260912-091547-96815dd15b"
    a.addItem("Long algorithm metadata", identity)
    b.addItem("Different description", {"kind": "primary_run", "id": identity, "sha256": "a" * 64})
    assert a.currentText() == b.currentText() == "RUN-20260912-1"
    assert a.currentData() == identity
    a.addItem("Another run", "RUN-20260912-091547-other")
    assert a.itemText(1) == "RUN-20260912-2"
    restored = RunNames()
    restored.restore(deepcopy(names.names))
    assert restored.label(identity) == "RUN-20260912-1"
    assert restored.label("RUN-20260912-new") == "RUN-20260912-3"


@pytest.mark.parametrize("bad", [{"a": "anything"}, {"a": "RUN-20260912-1", "b": "RUN-20260912-1"}, []])
def test_run_alias_preflight_rejects_invalid_or_ambiguous_display_names(bad):
    with pytest.raises(ValueError):
        RunNames.validate(bad)


def test_proxy_preserves_independent_selection_and_responds_to_inventory_updates(qtbot):
    first, second, proxy = RunSelector(), RunSelector(), RunSelectorProxy()
    for widget in (first, second, proxy):
        qtbot.addWidget(widget)
    first.addItem("A", "RUN-20260912-a")
    first.addItem("B", "RUN-20260912-b")
    second.addItem("C", "RUN-20260912-c")
    proxy.bind(first)
    proxy.activated.emit(1)
    assert first.currentIndex() == 1
    proxy.bind(second)
    assert proxy.currentData() == "RUN-20260912-c"
    assert first.currentIndex() == 1
    second.addItem("D", "RUN-20260912-d")
    qtbot.waitUntil(lambda: proxy.count() == 2)
    second.setCurrentIndex(1)
    qtbot.waitUntil(lambda: proxy.currentData() == "RUN-20260912-d")


def test_combined_tab_review_is_atomic_and_keeps_underlying_gates():
    workflow = create_workflow("imu")
    before = deepcopy(workflow)
    controller = SimpleNamespace(
        workflow=workflow,
        busy=lambda: False,
        dirty=False,
        facts=lambda **_: {
            "project": {"ready": True, "fingerprint": "a"},
            "calibration": {"ready": False, "detail": "Exact calibration review missing"},
        },
        save=lambda: pytest.fail("Invalid combined review must not save"),
        refresh=lambda: None,
    )
    with pytest.raises(ValueError, match="Exact calibration"):
        SessionController.mark_complete_group(controller, ("project", "calibration"))
    assert controller.workflow == before


@pytest.mark.parametrize("saved", [True, False])
def test_combined_tab_review_commits_only_when_saved(saved):
    workflow = create_workflow("imu")
    before = deepcopy(workflow)
    controller = SimpleNamespace(
        workflow=workflow,
        busy=lambda: False,
        dirty=False,
        facts=lambda **_: {key: {"ready": True, "fingerprint": key} for key in ("project", "calibration")},
        save=lambda: saved,
        refresh=lambda: None,
    )
    SessionController.mark_complete_group(controller, ("project", "calibration"))
    if saved:
        assert all(
            controller.workflow["steps"][key]["status"] == "complete" for key in ("project", "calibration")
        )
    else:
        assert controller.workflow == before


def test_global_chrome_placement_navigation_and_analysis_cleanup(qtbot, tmp_path, monkeypatch):
    window = WorkbenchWindow(
        DemoWorkbenchAdapter(), tmp_path, session_root=tmp_path / "library", restore_session=False
    )
    qtbot.addWidget(window)
    window.sessions.can_close = lambda: True
    window.sessions.timer.stop()
    window.sessions.recovery_timer.stop()
    try:
        window.hide_top_bar_action.setChecked(True)
        window.resize(1536, 900)
        window.show()
        qtbot.wait(30)
        assert window.tabs.tabText(1) == "Data"
        assert not window.sessions._bars
        assert window.menuBar().cornerWidget(Qt.Corner.TopRightCorner) is None
        assert window.chrome.bar.parentWidget() is window.menuWidget()
        assert window.tabs.cornerWidget(Qt.Corner.TopRightCorner) is window.chrome.selector
        widths = [window.tabs.tabBar().tabRect(i).width() for i in range(window.tabs.count())]
        assert max(widths) == min(widths)
        monkeypatch.setattr(window.sessions, "save", lambda: pytest.fail("Navigation saved"))
        monkeypatch.setattr(window.sessions, "mark_complete", lambda *_: pytest.fail("Navigation completed"))
        monkeypatch.setattr(window.adapter, "compute", lambda *_: pytest.fail("Navigation computed"))
        window.tabs.setCurrentWidget(window.data_qc_workspace)
        window.chrome.bar.next_button.click()
        assert window.tabs.currentWidget() is window.algorithm_tab
        window.navigate_view("model3d")
        assert window.tabs.currentWidget() is window.model3d_workspace
        assert window.chrome.current_group() == "model3d"
        assert window.chrome.selector.isHidden()
        assert window.chrome.review_keys == ("model3d",)
        assert not window.chrome.bar.complete_button.isEnabled()
        window.chrome.bar.next_button.click()
        assert window.tabs.currentWidget() is window.methods_workspace
        assert not window.chrome.selector.isHidden()
        window.tabs.setCurrentWidget(window.analysis_workspace)
        assert window.chrome.selector.source is window.analysis_workspace.source_selector
        assert window.analysis_workspace.source_selector.isHidden()
        assert window.analysis_workspace.scope_label.isHidden()
        assert window.analysis_workspace.analysis_heading.isHidden()
        assert window.analysis_workspace.view_mode.isHidden()
        assert not window.analysis_workspace.figure_message.text().startswith("Figure unavailable")
        assert window.tabs.currentWidget() is window.analysis_workspace
        assert not window.chrome.bar.next_button.isEnabled()
        window.chrome.bar.back_button.click()
        assert window.tabs.currentWidget() is window.sessions.page
        assert isinstance(window.chrome.selector, QComboBox)
    finally:
        window.close()


def test_session_reset_hides_old_menu_controls_before_deferred_deletion(qtbot, tmp_path, monkeypatch):
    window = WorkbenchWindow(
        DemoWorkbenchAdapter(), tmp_path, session_root=tmp_path / "library", restore_session=False
    )
    qtbot.addWidget(window)
    window.sessions.can_close = lambda: True
    window.sessions.timer.stop()
    window.sessions.recovery_timer.stop()
    try:
        window.show()
        previous = window.chrome.bar
        shutdown_order = []
        previous_model3d = window.model3d_workspace
        previous_video = window.video_tracking_tab
        for name, widget in (("model3d", previous_model3d), ("video", previous_video)):
            original_shutdown = widget.shutdown

            def record_shutdown(*args, name=name, original_shutdown=original_shutdown, **kwargs):
                shutdown_order.append(name)
                return original_shutdown(*args, **kwargs)

            monkeypatch.setattr(widget, "shutdown", record_shutdown)
        assert window.sessions.new("Fresh shell", "imu")
        assert shutdown_order[:2] == ["model3d", "video"]
        assert window.model3d_workspace is not previous_model3d
        assert window.chrome.bar is not previous
        assert not isValid(previous) or previous.isHidden()
        qtbot.wait(30)
        visible = [bar for bar in window.menuWidget().findChildren(StepStatusBar) if bar.isVisible()]
        assert visible == [window.chrome.bar]
    finally:
        window.close()


def test_global_chrome_fits_without_compounding_density(qtbot, tmp_path, monkeypatch):
    monkeypatch.setattr(InterfaceScaleController, "fit_to_screen", lambda *_args, **_kwargs: None)
    window = WorkbenchWindow(
        DemoWorkbenchAdapter(),
        tmp_path,
        session_root=tmp_path / "library",
        restore_session=False,
        interface_settings=QSettings(str(tmp_path / "appearance.ini"), QSettings.Format.IniFormat),
    )
    qtbot.addWidget(window)
    window.sessions.can_close = lambda: True
    window.sessions.timer.stop()
    window.sessions.recovery_timer.stop()
    try:
        window.hide_top_bar_action.setChecked(True)
        window.show()
        for width, height, density in (
            (1536, 900, 100),
            (1280, 800, 100),
            (1440, 1000, 130),
            (1536, 900, 100),
        ):
            window.interface_scale.set_percent(density)
            window.resize(width, height)
            qtbot.wait(30)
            selector, status = window.chrome.selector, window.chrome.bar
            qtbot.waitUntil(lambda selector=selector: selector.y() == window.tabs.tabBar().y())
            baseline = (selector.geometry(), status.geometry(), window.menuBar().height())
            for _ in range(3):
                window.interface_scale.apply()
                qtbot.wait(30)
                assert (selector.geometry(), status.geometry(), window.menuBar().height()) == baseline
            assert selector.geometry().right() < window.tabs.width()
            assert status.geometry().right() < window.menuWidget().width()
            last_menu = max(window.menuBar().actionGeometry(a).right() for a in window.menuBar().actions())
            assert status.x() > last_menu
            for action in window.menuBar().actions():
                rect = window.menuBar().actionGeometry(action)
                assert rect.isValid(), action.text()
                assert rect.left() >= 0 and rect.right() < status.x(), action.text()
                assert window.menuBar().actionAt(rect.center()) is action
            assert window.tabs.tabBar().geometry().right() < selector.x()
            assert status.next_button.geometry().right() < status.width()
            assert status.next_button.isVisible()
            assert window.menuBar().height() <= 40
            assert selector.height() == window.tabs.tabBar().height(), (
                density,
                selector.minimumHeight(),
                selector.maximumHeight(),
                selector.chrome_height,
                window.tabs.tabBar().minimumHeight(),
                window.tabs.tabBar().maximumHeight(),
                window.tabs.tabBar().sizeHint().height(),
                window.chrome._layout_timer.isActive(),
            )
            assert selector.y() == window.tabs.tabBar().y()
            assert selector.font().pointSizeF() == window.tabs.tabBar().font().pointSizeF()
            assert status.status_label.font().pointSizeF() == status.save_button.font().pointSizeF()
            assert status.save_button.font().pointSizeF() == window.menuBar().font().pointSizeF()
            assert status.status_label.alignment() == (
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
            )
            assert abs(status.geometry().center().y() - window.menuBar().rect().center().y()) <= 1
            widths = [window.tabs.tabBar().tabRect(i).width() for i in range(window.tabs.count())]
            assert max(widths) == min(widths)
    finally:
        window.close()
