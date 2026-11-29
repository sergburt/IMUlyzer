"""Mouse-operated controls and evidence-backed per-trial calibration indicators."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
from PySide6.QtCore import QSettings, Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QDoubleSpinBox,
    QSpinBox,
    QStyle,
    QStyleOptionSpinBox,
    QStyleOptionViewItem,
    QVBoxLayout,
    QWidget,
)
from test_analysis_workspace import source
from test_data_qc_workspace import CONFIG, SOURCE, ReadOnlyAdapter, result_for, scope

from cervical_imu_lab.services import DemoWorkbenchAdapter
from cervical_imu_lab.ui.calibration_status import trial_calibration_status
from cervical_imu_lab.ui.data_qc_workspace import CalibrationReviewPanel
from cervical_imu_lab.ui.interface_scale import InterfaceScaleController
from cervical_imu_lab.ui.models import TrialTableModel
from cervical_imu_lab.ui.style import workbench_stylesheet
from cervical_imu_lab.ui.tabs import ProjectQCTab


@pytest.mark.parametrize("density", [70, 100, 130])
def test_spin_arrows_and_table_checks_respond_to_mouse(qtbot, tmp_path, density):
    root = QWidget()
    root.setStyleSheet(workbench_stylesheet())
    qtbot.addWidget(root)
    layout = QVBoxLayout(root)
    controls = [QSpinBox(), QDoubleSpinBox()]
    for widget in controls:
        widget.setRange(-10, 10)
        layout.addWidget(widget)
    project = ProjectQCTab(DemoWorkbenchAdapter().trial_records())
    layout.addWidget(project)
    settings = QSettings(str(tmp_path / "appearance.ini"), QSettings.Format.IniFormat)
    scaling = InterfaceScaleController(root, settings)
    root.resize(1200, 900)
    root.show()
    scaling.set_percent(density)
    qtbot.wait(30)
    for widget in controls:
        option = QStyleOptionSpinBox()
        widget.initStyleOption(option)
        for subcontrol, expected in (
            (QStyle.SubControl.SC_SpinBoxUp, 1),
            (QStyle.SubControl.SC_SpinBoxDown, 0),
        ):
            rect = widget.style().subControlRect(QStyle.ComplexControl.CC_SpinBox, option, subcontrol, widget)
            assert not rect.isEmpty()
            # The visible triangle must be inside the very same mouse hit area.
            pixels = widget.grab(rect.adjusted(3, 2, -3, -2)).toImage()
            assert any(
                pixels.pixelColor(x, y).lightness() < 140
                for x in range(pixels.width())
                for y in range(pixels.height())
            )
            qtbot.mouseClick(widget, Qt.MouseButton.LeftButton, pos=rect.center())
            assert widget.value() == expected
    table, model = project.table, project.trial_model
    index = model.index(0, 0)
    before = index.data(Qt.ItemDataRole.CheckStateRole)
    option = QStyleOptionViewItem()
    table.itemDelegate().initStyleOption(option, index)
    option.rect = table.visualRect(index)
    rect = table.itemDelegateForColumn(0).indicator_rect(option, index)
    assert rect.center() == table.visualRect(index).center()
    qtbot.mouseClick(table.viewport(), Qt.MouseButton.LeftButton, pos=rect.center())
    assert index.data(Qt.ItemDataRole.CheckStateRole) != before
    qtbot.mouseClick(table.viewport(), Qt.MouseButton.LeftButton, pos=rect.center())
    assert index.data(Qt.ItemDataRole.CheckStateRole) == before
    table.setCurrentIndex(index)
    qtbot.keyClick(table, Qt.Key.Key_Space)
    assert index.data(Qt.ItemDataRole.CheckStateRole) != before
    assert not model.flags(index) & Qt.ItemFlag.ItemIsEditable
    # Controls created later get the same fix, including controls on other tabs.
    later = QDoubleSpinBox(root)
    layout.addWidget(later)
    later.show()
    qtbot.waitUntil(lambda: bool(later.property("inputStyleInstalled")))


@pytest.mark.parametrize("state,color", [
    ("confirmed", "#15803D"), ("rejected", "#B91C1C"),
    ("automatic", "#2563EB"), ("pending", "#D97706"),
])
@pytest.mark.parametrize("density", [70, 100, 130])
def test_calibration_color_survives_selected_row(qtbot, qapp, tmp_path, state, color, density):
    project = ProjectQCTab(DemoWorkbenchAdapter().trial_records())
    qtbot.addWidget(project)
    project.setStyleSheet(workbench_stylesheet())
    project.trial_model.set_calibration_status({"E1_1": (state == "confirmed", "fixture", state)})
    scaling = InterfaceScaleController(project, QSettings(str(tmp_path / "scale.ini"), QSettings.IniFormat))
    scaling.set_percent(density)
    project.resize(1000, 700)
    project.show()
    project.table.selectRow(0)
    qtbot.wait(20)
    # This isolated renderer test must not retain an application-wide scale
    # filter while later tests construct unrelated graphics items.
    qapp.removeEventFilter(scaling)
    scaling._timer.stop()
    rect = project.table.visualRect(project.trial_model.index(0, 1))
    pixels = project.table.viewport().grab(rect).toImage()
    assert any(
        pixels.pixelColor(x, y) == QColor(color)
        for x in range(pixels.width())
        for y in range(pixels.height())
    )


@pytest.mark.parametrize("density", [100, 130])
def test_calibration_window_arrows_update_and_invalidate_review(calibrated, qtbot, tmp_path, density):
    window, panel, _, _ = calibrated
    panel.setStyleSheet(workbench_stylesheet())
    scaling = InterfaceScaleController(panel, QSettings(str(tmp_path / "scale.ini"), QSettings.IniFormat))
    panel.resize(1000, 800)
    panel.show()
    scaling.set_percent(density)
    qtbot.wait(20)
    widget = panel.end_s
    initial = widget.value()
    option = QStyleOptionSpinBox()
    widget.initStyleOption(option)
    for subcontrol, expected in (
        (QStyle.SubControl.SC_SpinBoxUp, initial + 0.01),
        (QStyle.SubControl.SC_SpinBoxDown, initial),
    ):
        rect = widget.style().subControlRect(QStyle.ComplexControl.CC_SpinBox, option, subcontrol, widget)
        qtbot.mouseClick(widget, Qt.MouseButton.LeftButton, pos=rect.center())
        assert widget.value() == pytest.approx(expected)
        assert not trial_calibration_status(window)["E1_1"][0]


@pytest.fixture
def calibrated(qtbot):
    panel = CalibrationReviewPanel(ReadOnlyAdapter())
    qtbot.addWidget(panel)
    scope(panel)
    panel._emit_window("reviewed_window")
    template = result_for(panel)
    result = replace(
        source.__wrapped__(),
        run_id="calibration-evidence",
        parameters={"x": 1},
        source_hashes={"E1_1": SOURCE},
        diagnostics=template.diagnostics,
        context=template.context,
    )
    panel.set_result(result)
    record = SimpleNamespace(trial_id="E1_1", source_sha256=SOURCE, source_path=None)
    window = SimpleNamespace(
        sessions=SimpleNamespace(record={"session_id": "session-1"}),
        calibration_tab=panel,
        algorithm_tab=SimpleNamespace(parameter_values=lambda: {"x": 1}),
        project_tab=SimpleNamespace(trial_model=SimpleNamespace(_trials=[record])),
        adapter=SimpleNamespace(name="fixture"),
        ledger=SimpleNamespace(values=lambda: []),
        _session_all_runs={},
        current_result=None,
        _session_facts_cache={},
    )
    return window, panel, result, record


def test_calibration_indicator_and_badge_are_presentation_only(calibrated):
    window, panel, result, _ = calibrated
    assert panel.current_review.acceptance is not None
    assert panel.status.text() == "ACCEPTED REVIEWED EXPLICIT"
    assert panel.status.toolTip() == "accepted_reviewed_explicit"
    assert result.diagnostics["calibration_status"] == "accepted_reviewed_explicit"
    assert trial_calibration_status(window)["E1_1"][0]
    model = TrialTableModel(DemoWorkbenchAdapter().trial_records())
    model.set_calibration_status(trial_calibration_status(window))
    assert model.COLUMNS[:3] == ("Use", "Calibration", "Trial")
    assert model.index(0, 1).data() == "✓"
    assert model.index(1, 1).data() == "A"
    before = panel.capture_reviews()
    assert trial_calibration_status(window)["E1_1"][0]
    assert panel.capture_reviews() == before


@pytest.mark.parametrize("change", ["config", "source", "session", "missing", "changed", "edit", "reject"])
def test_noncurrent_calibration_never_shows_green(calibrated, change):
    window, panel, result, record = calibrated
    if change == "config":
        window.algorithm_tab.parameter_values = lambda: {"x": 2}
    elif change == "source":
        record.source_sha256 = "b" * 64
    elif change == "session":
        window.sessions.record = {"session_id": "other"}
    elif change == "missing":
        panel._evidence_results.clear()
    elif change == "changed":
        panel._evidence_results[result.run_id] = replace(result, context={})
    elif change == "edit":
        panel.end_s.setValue(0.6)
    else:
        panel._reject_window()
    assert not trial_calibration_status(window)["E1_1"][0]
    state = trial_calibration_status(window)["E1_1"][2]
    assert (state == "rejected") == (change == "reject")
    assert state != "confirmed"


def test_calibration_status_restores_only_with_retained_evidence(calibrated, qtbot):
    window, panel, result, _ = calibrated
    restored = CalibrationReviewPanel(ReadOnlyAdapter())
    qtbot.addWidget(restored)
    restored.restore_reviews(panel.capture_reviews())
    restored.set_scope("session-1", "E1_1", SOURCE, CONFIG)
    window.calibration_tab = restored
    assert not trial_calibration_status(window)["E1_1"][0]
    restored.register_evidence_results({result.run_id: result})
    assert trial_calibration_status(window)["E1_1"][0]


def test_calibration_icons_follow_automatic_manual_and_explicit_rejection(calibrated):
    window, panel, _, _ = calibrated
    model = TrialTableModel(DemoWorkbenchAdapter().trial_records())

    def assert_icon(symbol, color, state):
        before = panel.capture_reviews()
        model.set_calibration_status(trial_calibration_status(window))
        index = model.index(0, 1)
        assert index.data() == symbol
        assert index.data(Qt.ItemDataRole.ForegroundRole) == QColor(color)
        assert state in index.data(Qt.ItemDataRole.AccessibleTextRole)
        assert panel.capture_reviews() == before

    assert_icon("✓", "#15803D", "confirmed")
    panel.reject_button.click()
    assert_icon("✕", "#B91C1C", "rejected")
    panel.end_s.setValue(0.6)
    assert panel.current_review.request == "not_requested"
    assert_icon("A", "#2563EB", "automatic")
    panel.use_window_button.click()
    assert_icon("–", "#D97706", "pending")
    panel.start_s.setValue(0.7)
    assert panel.current_review.request == "invalid"
    assert_icon("–", "#D97706", "pending")


def test_default_calibration_icon_is_blue_automatic():
    model = TrialTableModel(DemoWorkbenchAdapter().trial_records())
    for row in range(model.rowCount()):
        index = model.index(row, 1)
        assert index.data() == "A"
        assert index.data(Qt.ItemDataRole.ForegroundRole) == QColor("#2563EB")
        assert "Automatic calibration selected" in index.data(Qt.ItemDataRole.ToolTipRole)
