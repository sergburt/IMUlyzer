"""Run-details cleanup changes presentation, not retained Methods evidence."""

from PySide6.QtGui import QFont, QFontDatabase
from PySide6.QtWidgets import QApplication, QLabel, QPushButton
from test_imu_comparison_figures import _configuration, _matched_dataset

from cervical_imu_lab.estimation.comparison_specs import OrientationEstimator
from cervical_imu_lab.persistence.comparison_bundle import export_comparison_bundle, load_comparison_bundle
from cervical_imu_lab.services.models import TrialRecord
from cervical_imu_lab.ui.imu_comparison_workspace import ImuComparisonWorkspace
from cervical_imu_lab.ui.style import workbench_stylesheet


def test_run_details_removes_legacy_controls_without_losing_results(qtbot, tmp_path):
    QFontDatabase.addApplicationFont("C:/Windows/Fonts/segoeui.ttf")
    QApplication.instance().setFont(QFont("Segoe UI", 9))
    tab = ImuComparisonWorkspace(
        adapter=object(), trials=(TrialRecord("E1_1", "E1", "E-to-F", 1.0, 100.0),)
    )
    qtbot.addWidget(tab)
    tab.setStyleSheet(workbench_stylesheet())
    tab.resize(1280, 800)
    result = _matched_dataset(_configuration(OrientationEstimator.GYRO_ONLY, diagnostic_only=True)).result
    tab._manifest = result.manifest
    tab._result = result
    tab._populate_result()
    tab.result_views.setCurrentIndex(2)
    tab.show()
    qtbot.wait(50)
    rows = tab.attempt_table.rowCount()
    assert rows == len(result.records)
    assert tab.attempt_table.isVisible()
    assert tab.import_button.isHidden() and tab.export_button.isHidden()
    assert not hasattr(tab, "source_card")
    assert not any(label.text().startswith("Executed attempts") for label in tab.findChildren(QLabel))
    for control in tab.findChildren(QPushButton):
        if control.text() in ("Load bundle…", "Export bundle…", "Open selected source in Stage 14"):
            assert not control.isVisible()
    state = tab.capture_methods_state()
    tab.restore_methods_state(state)
    assert not hasattr(tab, "_toggle_source_panel")
    assert not hasattr(tab, "source_card")
    assert tab.attempt_table.rowCount() == rows
    assert tab._result is result
    output = export_comparison_bundle(result, tmp_path / "methods.zip")
    restored = load_comparison_bundle(output)
    assert restored.manifest.manifest_sha256 == result.manifest.manifest_sha256
    assert [record.status for record in restored.records] == [record.status for record in result.records]
    assert [record.output.output_sha256 for record in restored.records] == [
        record.output.output_sha256 for record in result.records
    ]
    tab.grab().save(str(tmp_path / "methods-run-details.png"))
    tab.shutdown()
