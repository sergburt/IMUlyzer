"""Space-sharing diagnostics, compact buttons, and mouse-operated global runs."""

import pytest
from PySide6.QtCore import QSettings, Qt
from PySide6.QtWidgets import QWidget
from test_analysis_workspace import source
from test_data_qc_workspace import ReadOnlyAdapter

from cervical_imu_lab.services import DemoWorkbenchAdapter
from cervical_imu_lab.ui.data_qc_workspace import CalibrationReviewPanel
from cervical_imu_lab.ui.interface_scale import InterfaceScaleController
from cervical_imu_lab.ui.run_selector import RunSelector, RunSelectorProxy
from cervical_imu_lab.ui.style import workbench_stylesheet
from cervical_imu_lab.ui.workbench import WorkbenchWindow


@pytest.mark.parametrize("density", [100, 130])
def test_diagnostics_borrows_plots_area_and_restores_it(qtbot, tmp_path, density):
    panel = CalibrationReviewPanel(ReadOnlyAdapter())
    qtbot.addWidget(panel)
    panel.setStyleSheet(workbench_stylesheet())
    scaling = InterfaceScaleController(panel, QSettings(str(tmp_path / "scale.ini"), QSettings.IniFormat))
    panel.resize(1050, 800)
    panel.show()
    scaling.set_percent(density)
    qtbot.wait(30)
    before = panel.raw_plots.height()
    before_height = panel.height()
    panel.diagnostics_card.toggle_button.click()
    qtbot.wait(30)
    assert panel.raw_plots.isHidden()
    assert panel.sensor_table.height() > 225
    assert panel.diagnostics_card.height() >= before
    assert panel.height() == before_height
    panel.diagnostics_card.toggle_button.click()
    qtbot.wait(30)
    assert panel.raw_plots.isVisible()
    assert abs(panel.raw_plots.height() - before) <= 2


def test_popup_survives_refresh_and_resolves_identity_after_inventory_changes(qtbot):
    root = QWidget()
    qtbot.addWidget(root)
    source_combo, proxy = RunSelector(root), RunSelectorProxy(root)
    source_combo.addItem("A", "run-a")
    source_combo.addItem("B", "run-b")
    proxy.bind(source_combo)
    root.show()
    proxy.showPopup()
    proxy.refresh()
    assert proxy.view().isVisible()
    source_combo.insertItem(0, "Inserted", "new")
    proxy.refresh()
    assert proxy.itemData(1) == "run-b"
    proxy._activate(1)
    assert source_combo.currentData() == "run-b"
    proxy.hidePopup()

    opened = []
    proxy.runActivated.connect(opened.append)
    proxy.refresh()
    proxy.showPopup()
    removed_row = proxy.currentIndex()
    source_combo.removeItem(source_combo.currentIndex())
    proxy._activate(removed_row)
    assert not opened  # A removed row must not silently open a different RUN.


def test_processing_run_opens_by_mouse_without_computation(qtbot, tmp_path, monkeypatch):
    window = WorkbenchWindow(
        DemoWorkbenchAdapter(), tmp_path, session_root=tmp_path / "library", restore_session=False
    )
    qtbot.addWidget(window)
    window.sessions.can_close = lambda: True
    window.sessions.timer.stop()
    window.sessions.recovery_timer.stop()
    monkeypatch.setattr(window.adapter, "compute", lambda *_: pytest.fail("Run selection computed"))
    retained = source.__wrapped__()
    window.ledger.commit(retained)
    window.analysis_workspace.register_result(retained)
    window.hide_top_bar_action.setChecked(True)
    window.resize(1536, 900)
    window.show()
    for page in (window.algorithm_tab, window.data_qc_workspace, window.sessions_tab):
        window.tabs.setCurrentWidget(page)
        qtbot.wait(30)
        selector = window.chrome.selector
        assert selector.isEnabled() and selector.count() == 2
        qtbot.mouseClick(selector, Qt.MouseButton.LeftButton)
        window.chrome.sync()
        assert selector.view().isVisible()
        qtbot.wait(200)
        rect = selector.view().visualRect(selector.model().index(1, 0))
        qtbot.mouseMove(selector.view().viewport(), pos=rect.center())
        qtbot.mouseClick(selector.view().viewport(), Qt.MouseButton.LeftButton, pos=rect.center())
        assert window.tabs.currentWidget() is window.analysis_workspace
        assert window.analysis_workspace._result.run_id == "fixture-run"
    bar = window.chrome.bar
    assert bar.save_button.font().pointSizeF() == 10
    assert bar.save_button.height() == 22
    assert (
        abs(
            bar.save_button.mapTo(bar, bar.save_button.rect().center()).y()
            - bar.status_label.geometry().center().y()
        )
        <= 1
    )
    window.close()
