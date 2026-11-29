"""Compact Overview layout retains history, library and exact saved-view routing."""

import json
import os
from pathlib import Path

import pytest
from PySide6.QtCore import QSettings
from PySide6.QtGui import QFont, QFontDatabase
from PySide6.QtWidgets import QApplication, QLabel, QPushButton

from cervical_imu_lab.services import DemoWorkbenchAdapter
from cervical_imu_lab.services.jobs import GenerationJobManager
from cervical_imu_lab.ui.interface_scale import InterfaceScaleController
from cervical_imu_lab.ui.session_bindings import capture_workspace, preflight_workspace, restore_workspace
from cervical_imu_lab.ui.session_widget_state import blocked_tree
from cervical_imu_lab.ui.workbench import WorkbenchWindow


@pytest.fixture
def window(qtbot, tmp_path, monkeypatch):
    app = QApplication.instance()
    original_font = app.font()
    if os.environ.get("SESSION_OVERVIEW_EVIDENCE"):
        for name in ("segoeui.ttf", "segoeuib.ttf", "segoeuii.ttf"):
            QFontDatabase.addApplicationFont(str(Path("C:/Windows/Fonts") / name))
        app.setFont(QFont("Segoe UI", 9))

    def forbidden(*_args, **_kwargs):
        pytest.fail("Overview layout must not dispatch calculations")

    monkeypatch.setattr(DemoWorkbenchAdapter, "compute", forbidden)
    monkeypatch.setattr(GenerationJobManager, "submit", forbidden)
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
    yield window
    window.close()
    app.setFont(original_font)


def test_overview_contains_compact_controls_and_no_extra_subtabs(window, qtbot):
    assert window.sessions.new("Compact overview", "imu")
    window.hide_top_bar_action.setChecked(True)
    window.show()
    page = window.sessions.page
    assert [page.views.tabText(i).replace("&&", "&") for i in range(page.views.count())] == [
        "Overview",
        "Runs & Results",
    ]
    assert not any("Completion records saved work" in label.text() for label in page.findChildren(QLabel))
    assert isinstance(page.workflow_group, QPushButton)
    evidence = []
    for width, height, density in ((1536, 900, 100), (1280, 800, 100), (1440, 1000, 130)):
        window.interface_scale.set_percent(density)
        window.resize(width, height)
        qtbot.wait(50)
        workflow, browse = page.workflow_group, page.browse_results_button
        assert workflow.isVisible() and browse.isVisible()
        assert abs(workflow.width() - browse.width()) <= 1
        assert workflow.height() == browse.height() == page.save_button.height()
        assert workflow.y() == browse.y()
        assert workflow.geometry().right() < browse.x()
        assert abs(workflow.width() - page.continue_button.width()) <= 1
        assert page.history_combo.isVisible() and window.sessions.library_button.isVisible()
        assert page.history_combo.y() > workflow.geometry().bottom()
        assert window.sessions.library_button.y() > page.history_combo.geometry().bottom()
        for old_key in ("history", "settings"):
            page.open_view("runs")
            page.open_view(old_key)
            assert page.views.currentIndex() == 0
        if output := os.environ.get("SESSION_OVERVIEW_EVIDENCE"):
            root = Path(output)
            root.mkdir(parents=True, exist_ok=True)
            QApplication.processEvents()
            filename = f"overview_{width}x{height}_density{density}.png"
            window.grab().save(str(root / filename))
            evidence.append(
                {
                    "file": filename,
                    "workflow": workflow.geometry().getRect(),
                    "browse_results": browse.geometry().getRect(),
                    "history": page.history_combo.geometry().getRect(),
                    "library": window.sessions.library_button.geometry().getRect(),
                }
            )
    if evidence:
        (Path(os.environ["SESSION_OVERVIEW_EVIDENCE"]) / "layout.json").write_text(
            json.dumps(evidence, indent=2), encoding="utf-8"
        )


def test_overview_history_and_browse_controls_keep_existing_actions(window, monkeypatch):
    sessions = window.sessions
    assert sessions.new("Compact overview", "imu")
    page = sessions.page
    revision = sessions.record["revision"]
    page.open_view("runs")
    page._selection_buttons["history"].click()
    assert page.views.currentIndex() == 0
    assert page.history_combo.count() > 0
    assert page.restore_revision_button.isEnabled()
    assert sessions.record["revision"] == revision
    calls = []
    monkeypatch.setattr(sessions, "browse_results", lambda: calls.append("results"))
    monkeypatch.setattr(sessions, "choose_library", lambda: calls.append("library"))
    page.browse_results_button.click()
    sessions.library_button.click()
    assert calls == ["results", "library"]


def test_old_history_settings_indices_restore_to_overview(window, tmp_path):
    root = tmp_path / "snapshot"
    window._session_restoring = True
    payload = capture_workspace(window, root)
    for old_index, expected in ((1, 1), (2, 0), (3, 0)):
        payload["domain"]["consolidated_views"]["sessions_view"] = old_index
        preflight_workspace(payload, root)
        window.sessions.page.open_view("runs")
        with blocked_tree(window):
            restore_workspace(window, payload, root)
        assert window.sessions.page.views.currentIndex() == expected
