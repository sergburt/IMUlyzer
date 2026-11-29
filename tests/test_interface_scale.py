"""UI-only density, persistence and source-pixel invariants."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtCore import QEvent, QPointF, QSettings, QSize
from PySide6.QtWidgets import QApplication, QDialog, QGridLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from cervical_imu_lab.services import DemoWorkbenchAdapter
from cervical_imu_lab.ui.interface_scale import (
    SCALE_PRESETS,
    SETTINGS_KEY,
    InterfaceScaleController,
    read_scale,
    scaled_stylesheet,
)
from cervical_imu_lab.ui.video_canvas import VideoAnnotationCanvas
from cervical_imu_lab.ui.video_workbench import VideoTrackingWorkbench
from cervical_imu_lab.ui.workbench import WorkbenchWindow


@pytest.fixture
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def settings(tmp_path):
    return QSettings(str(tmp_path / "ui.ini"), QSettings.Format.IniFormat)


def settle(app):
    for _ in range(8):
        app.processEvents()


@pytest.mark.parametrize("value", [None, "bad", "80.5", 0, 50, 60, 140, 250])
def test_invalid_setting_defaults(settings, value):
    settings.setValue(SETTINGS_KEY, value)
    assert read_scale(settings) == 100


@pytest.mark.parametrize("percent", SCALE_PRESETS)
def test_exact_presets_persist(settings, percent):
    settings.setValue(SETTINGS_KEY, percent)
    settings.sync()
    assert read_scale(QSettings(settings.fileName(), QSettings.Format.IniFormat)) == percent


def test_stylesheet_dimensions_only():
    source = "QLabel#v80 {font-size:10pt; padding:4px 8px; color:#123456; font-weight:650;}"
    result = scaled_stylesheet(source, 0.5)
    assert "5pt" in result and "2px 4px" in result
    assert "#v80" in result and "#123456" in result and "650" in result
    assert scaled_stylesheet(source, 1) == source
    assert scaled_stylesheet("margin:-6px 0;", 0.5) == "margin:-3px 0;"


def test_scale_roundtrip_new_widgets_and_styles(app, settings):
    root = QWidget()
    layout = QVBoxLayout(root)
    layout.setContentsMargins(12, 14, 16, 18)
    layout.setSpacing(10)
    label = QLabel("Status", root)
    label.setMinimumWidth(200)
    label.setStyleSheet("font-size:18pt;padding:8px;color:#123456;")
    layout.addWidget(label)
    control = InterfaceScaleController(root, settings)
    root.show()
    settle(app)
    for percent in (*SCALE_PRESETS, 100):
        control.set_percent(percent)
        settle(app)
        assert label.minimumWidth() == round(200 * percent / 100)
        assert layout.spacing() == round(10 * percent / 100)
        assert layout.contentsMargins().left() == round(12 * percent / 100)
    assert label.styleSheet() == "font-size:18pt;padding:8px;color:#123456;"
    control.set_percent(70)
    later = QLabel("Later", root)
    later.setStyleSheet("font-size:16pt;")
    layout.addWidget(later)
    later.show()
    settle(app)
    assert "11.2pt" in later.styleSheet()
    later.setStyleSheet("font-size:20pt;color:red;")
    settle(app)
    assert "14pt" in later.styleSheet()
    control.set_percent(100)
    assert "20pt" in later.styleSheet()
    root.close()
    root.deleteLater()
    settle(app)


def test_loading_coalesces_scale_until_final_install(app, settings):
    root = QWidget()
    root._session_restoring = True
    label = QLabel("Saved control", root)
    label.setMinimumWidth(200)
    control = InterfaceScaleController(root, settings)
    control.set_percent(80)
    assert label.minimumWidth() == 200
    for _ in range(4):
        control.eventFilter(label, QEvent(QEvent.Type.PolishRequest))
        control.apply()
    assert not control._timer.isActive()
    assert label.minimumWidth() == 200
    control.apply(force=True)
    assert label.minimumWidth() == 160
    root._session_restoring = False
    control.set_percent(100)
    assert label.minimumWidth() == 200
    root.close()
    root.deleteLater()
    settle(app)


def test_stylesheet_minimum_does_not_compound(app, settings):
    root = QWidget()
    layout = QVBoxLayout(root)
    root.setStyleSheet("QPushButton {min-height:20px;font-size:10pt;padding:6px;}")
    button = QPushButton("Run", root)
    layout.addWidget(button)
    control = InterfaceScaleController(root, settings)
    root.show()
    settle(app)
    before = button.minimumSize()
    control.set_percent(70)
    settle(app)
    half = button.minimumSize()
    for _ in range(4):
        control.apply()
        settle(app)
        assert button.minimumSize() == half
    control.set_percent(100)
    settle(app)
    assert button.minimumSize() == before
    root.close()
    root.deleteLater()
    settle(app)


def test_inherited_fonts_dialogs_and_late_children(app, settings):
    root = QWidget()
    label = QLabel("Inherited text", root)
    label.setStyleSheet("color:blue;")
    control = InterfaceScaleController(root, settings)
    root.show()
    settle(app)
    original = label.font().pointSizeF()
    control.set_percent(70)
    settle(app)
    assert label.font().pointSizeF() == pytest.approx(original * 0.7)
    late = QLabel("Late child", label)
    late.show()
    dialog = QDialog(root)
    dialog_label = QLabel("Dialog text", dialog)
    dialog_original = dialog_label.font().pointSizeF()
    dialog.show()
    settle(app)
    assert late.font().pointSizeF() == pytest.approx(original * 0.7)
    assert dialog_label.font().pointSizeF() == pytest.approx(dialog_original * 0.7)
    control.set_percent(100)
    settle(app)
    assert label.font().pointSizeF() == pytest.approx(original)
    assert late.font().pointSizeF() == pytest.approx(original)
    dialog.close()
    root.close()
    root.deleteLater()
    settle(app)


def test_grid_spacing_and_invalid_preset(app, settings):
    root = QWidget()
    layout = QGridLayout(root)
    layout.setHorizontalSpacing(10)
    layout.setVerticalSpacing(4)
    control = InterfaceScaleController(root, settings)
    for percent in SCALE_PRESETS:
        control.set_percent(percent)
        assert layout.horizontalSpacing() == round(10 * percent / 100)
        assert layout.verticalSpacing() == round(4 * percent / 100)
    control.set_percent(100)
    for value in (140, 70.0, True):
        with pytest.raises(ValueError, match="unsupported"):
            control.set_percent(value)
        assert read_scale(settings) == 100
    root.deleteLater()
    settle(app)


def test_menu_settings_and_screen_fit(app, settings, tmp_path):
    settings.setValue(SETTINGS_KEY, 80)
    root = WorkbenchWindow(None, tmp_path, interface_settings=settings)
    root.show()
    settle(app)
    assert tuple(root.interface_scale_actions) == SCALE_PRESETS
    assert root.interface_scale_actions[80].isChecked()
    root.interface_scale_actions[130].trigger()
    settle(app)
    assert read_scale(settings) == 130
    assert root.interface_scale_actions[130].isChecked()
    assert sum(a.isChecked() for a in root.interface_scale_actions.values()) == 1
    available = root.screen().availableGeometry()
    assert root.minimumWidth() <= 1180
    assert root.minimumHeight() <= 720
    assert root.width() <= available.width()
    assert root.height() <= available.height()
    root.interface_scale_actions[100].trigger()
    settle(app)
    assert read_scale(settings) == 100
    assert root.width() <= available.width()
    assert root.height() <= available.height()
    root.close()
    root.deleteLater()
    settle(app)


def test_full_workbench_presets_keep_parameters_and_tabs(app, settings, tmp_path):
    root = WorkbenchWindow(DemoWorkbenchAdapter(), tmp_path, interface_settings=settings)
    root.show()
    settle(app)
    parameters = root.algorithm_tab.parameter_values()
    for percent in (*SCALE_PRESETS, 100):
        root.interface_scale_actions[percent].trigger()
        settle(app)
        assert root.algorithm_tab.parameter_values() == parameters
        assert root.tabs.count() == len(WorkbenchWindow.TAB_TITLES)
        assert root.interface_scale.percent == percent
        assert f"font-size: {10 * percent / 100:g}pt;" in root.styleSheet()
    root.close()
    root.deleteLater()
    settle(app)


def test_video_scene_coordinates_unchanged(app, settings):
    root = QWidget()
    layout = QVBoxLayout(root)
    canvas = VideoAnnotationCanvas(root)
    layout.addWidget(canvas)
    frame = np.zeros((270, 480, 3), dtype=np.uint8)
    canvas.set_frame(frame, fit=True)
    canvas.set_edge("S1", (120, 100), (125, 140))
    before = canvas.annotation_edges()
    control = InterfaceScaleController(root, settings)
    root.show()
    settle(app)
    for percent in SCALE_PRESETS:
        control.set_percent(percent)
        settle(app)
        after = canvas.annotation_edges()
        np.testing.assert_array_equal(after["S1"], before["S1"])
        scene_point = QPointF(120, 100)
        back = canvas.mapToScene(canvas.mapFromScene(scene_point))
        # Viewport coordinates round to integer pixels; scene data stays exact.
        tolerance = 1 / canvas.transform().m11()
        assert abs(back.x() - scene_point.x()) <= tolerance
        assert abs(back.y() - scene_point.y()) <= tolerance
        assert canvas._pixmap_item.pixmap().size() == QSize(480, 270)
    root.close()
    root.deleteLater()
    settle(app)


def test_video_toolbar_has_two_rows_and_collapses(app, tmp_path):
    tab = VideoTrackingWorkbench(tmp_path, DemoWorkbenchAdapter())
    tab.show()
    settle(app)
    header = tab.video_section.header_layout
    second = tab.video_model_toolbar.layout()
    for widget in (tab.fit_button, tab.show_edges, tab.ab_review_checkbox, tab.model3d_review_checkbox):
        assert header.indexOf(widget) >= 0
    for widget in (
        tab.prepare_model3d_button,
        tab.build_model3d_sidecar_button,
        tab.load_model3d_sidecar_button,
        tab.ab_result_combo,
    ):
        assert header.indexOf(widget) == -1
        assert second.indexOf(widget) >= 0
    # Each row fits a much narrower pane than the old combined toolbar.
    widths = (header.minimumSize().width(), second.minimumSize().width())
    assert max(widths) <= .65 * sum(widths)
    tab.video_section.set_collapsed(True)
    settle(app)
    assert not tab.video_model_toolbar.isVisible()
    assert tab.video_section.toggle_button.isVisible()
    tab.video_section.set_collapsed(False)
    settle(app)
    assert tab.video_model_toolbar.isVisible()
    tab.close()
    tab.deleteLater()
    settle(app)
