"""UI integration around read-only source inspection and calibration scope."""

from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtWidgets import QLabel

from cervical_imu_lab.services.calibration_review import CalibrationScope, configuration_sha256
from cervical_imu_lab.ui.data_qc_workspace import CalibrationReviewPanel, DataQCWorkspace
from cervical_imu_lab.ui.tabs import ProjectQCTab

SOURCE = "a" * 64
CONFIG = configuration_sha256({"x": 1})


class ReadOnlyAdapter:
    def __init__(self):
        self.inspections = []

    def inspect_calibration_input(self, trial_id):
        self.inspections.append(trial_id)
        valid = np.ones((101, 2), dtype=bool)
        valid[40, 0] = False
        return dict(
            trial_id=trial_id,
            source_sha256=SOURCE,
            native_time_s=np.linspace(0.2295, 2.2295, 101),
            sensor_ids=("S1", "S2"),
            acceleration_g=np.ones((101, 2, 3)),
            angular_velocity_deg_s=np.zeros((101, 2, 3)),
            valid_mask=valid,
            diagnostics={
                "padding_by_sensor": {
                    "S1": {"leading_samples": 10, "trailing_samples": 4, "internal_zero_samples": 1}
                }
            },
        )


@pytest.fixture
def panel(qtbot):
    widget = CalibrationReviewPanel(ReadOnlyAdapter())
    qtbot.addWidget(widget)
    return widget


def scope(panel, trial="E1_1", session="session-1", source=SOURCE, config=CONFIG):
    panel.set_scope(session, trial, source, config)


def test_inspecting_and_switching_views_do_not_dispatch_preview(panel, qtbot):
    preview = []
    panel.previewRequested.connect(lambda: preview.append(True))
    scope(panel)
    project = ProjectQCTab(())
    qtbot.addWidget(project)
    workspace = DataQCWorkspace(project, panel, panel.adapter, ())
    qtbot.addWidget(workspace)
    assert workspace.views.count() == 2
    assert workspace.splitter.widget(0).findChild(type(project.table)) is project.table
    workspace.open_view("calibration")
    workspace.open_view("qc")
    assert not preview
    assert panel.adapter.inspections == ["E1_1"]
    assert not panel.find_candidates_button.isEnabled()


def test_requested_annotations_are_hidden_without_changing_calibration_scope(panel, qtbot):
    project = ProjectQCTab(())
    qtbot.addWidget(project)
    workspace = DataQCWorkspace(project, panel, panel.adapter, ())
    qtbot.addWidget(workspace)
    scope(panel)
    workspace.open_view("calibration")
    workspace.show()
    assert panel.current_review.scope.source_sha256 == SOURCE
    assert SOURCE in panel.scope_label.text()
    assert panel.scope_label.isHidden() and panel.time_basis_label.isHidden()
    assert workspace.source_label.isHidden()
    assert panel.raw_qc_label.isVisible() and panel.status.isVisible()
    forbidden = (
        "Inspecting a trial, including it in a run",
        "Inclusion is explicit.",
        "Source SHA-256:",
        "Trial-relative seconds, matching plots",
        "Uncalibrated raw norms;",
    )
    assert not any(
        any(text in label.text() for text in forbidden)
        for label in workspace.findChildren(QLabel)
        if label.isVisible()
    )
    assert "Uncalibrated raw norms" in panel.sensor_selector.toolTip()
    assert panel.start_s.value() == 0 and panel.end_s.value() == 0.5
    assert panel.adapter.inspections == ["E1_1"]


def test_trial_switch_restores_window_rejection_without_leakage(panel):
    scope(panel)
    panel.start_s.setValue(0.04)
    panel.end_s.setValue(1.2)
    panel._emit_window("reviewed_window")
    assert panel.run_context()["window_s"] == pytest.approx([0.2695, 1.4295])
    scope(panel, "E1_2")
    assert panel._request_mode == "not_requested"
    assert panel.end_s.value() == 0.5
    panel._reject_window()
    scope(panel)
    assert panel.start_s.value() == 0.04 and panel.end_s.value() == 1.2
    assert panel._request_mode == "reviewed_window"
    scope(panel, "E1_2")
    assert panel._request_mode == "rejected"


def test_window_review_does_not_run_but_validate_explicitly_dispatches(panel):
    scope(panel)
    events = []
    panel.previewRequested.connect(lambda: events.append("preview"))
    panel._emit_window("reviewed_window")
    assert not events
    assert panel.current_review.acceptance is None
    panel.end_s.setValue(1.2)
    panel.preview_button.click()
    assert events == ["preview"]
    assert panel.current_review.request == "reviewed_window"
    assert panel.run_context()["window_s"] == pytest.approx([0.2295, 1.4295])


def test_out_of_bounds_window_kept_visible_but_rejected_and_no_preview(panel):
    scope(panel)
    events = []
    panel.previewRequested.connect(lambda: events.append(True))
    panel.end_s.setValue(3)
    panel.preview_button.click()
    assert panel.end_s.value() == 3  # Not silently clamped/reinterpreted.
    assert panel.current_review.request == "invalid"
    assert not events


def test_save_restore_exact_scopes_without_job_or_source_reload(panel):
    scope(panel)
    panel.end_s.setValue(1.2)
    panel._emit_window("reviewed_window")
    scope(panel, "E1_2")
    panel._reject_window()
    payload = panel.capture_reviews()
    events = []
    panel.previewRequested.connect(lambda: events.append(True))
    count = len(panel.adapter.inspections)
    panel.restore_reviews(payload)
    assert len(panel.adapter.inspections) == count and not events
    assert panel._request_mode == "rejected"
    scope(panel)
    assert panel._request_mode == "reviewed_window" and panel.end_s.value() == 1.2


def test_unavailable_source_clears_old_signals_and_does_not_inherit_review(panel):
    scope(panel)
    panel._reject_window()
    scope(panel, source="d" * 64)
    assert panel._raw is None
    assert panel._request_mode == "not_requested"
    assert panel.status.text() == "SOURCE UNAVAILABLE"
    assert not panel.use_window_button.isEnabled()


def test_current_review_does_not_override_another_active_trial(panel):
    scope(panel)
    panel._reject_window()
    assert panel.context_for_run("E1_2", {"x": 1}) == {"request": "not_requested"}
    assert panel.context_for_run("E1_1", {"x": 1})["request"] == "rejected"


def test_unknown_legacy_scope_retained_but_not_applied(panel):
    scope(panel)
    legacy = {"request": "rejected", "window_s": [0.27, 1.43]}
    assert panel.migrate_legacy(legacy) is None
    assert panel.current_review.request == "not_requested"
    assert panel.capture_reviews()["legacy_unbound"][0]["context"] == legacy


def test_proven_legacy_native_window_displayed_relative_without_double_conversion(panel):
    scope(panel)
    original = {"request": "reviewed_window", "window_s": [0.27, 1.43]}
    panel.migrate_legacy(
        original, proven_scope=CalibrationScope("session-1", "E1_1", SOURCE), config_sha256=CONFIG
    )
    assert panel.start_s.value() == pytest.approx(0.0405)
    assert panel.run_context()["window_s"] == [0.27, 1.43]
    panel.end_s.setValue(1.3)
    panel._emit_window("reviewed_window")
    assert panel.current_review.time_basis == "trial_relative"
    assert panel.run_context()["window_s"] == pytest.approx([0.27, 1.5295])


def test_legacy_restore_cannot_overwrite_explicit_edited_draft(panel):
    scope(panel)
    panel.start_s.setValue(0.2)
    panel.end_s.setValue(1.1)
    assert panel.current_review.request == "not_requested"
    legacy = {"request": "rejected", "window_s": [0.27, 1.43]}
    assert panel.migrate_legacy(legacy, proven_scope=panel.current_review.scope) is None
    assert panel.current_review.window_s == (0.2, 1.1)
    assert panel.current_review.request == "not_requested"


def result_for(panel):
    return SimpleNamespace(
        context={"calibration": panel.run_context()},
        source_hashes={"E1_1": SOURCE},
        run_id="run-1",
        sensor_count=2,
        diagnostics={
            "active_trial": "E1_1",
            "calibration_status": "accepted_reviewed_explicit",
            "calibration": {"corrected_gyro_rms_deg_s": [0.1, 0.2], "sensor_ids": ["S2", "S1"]},
        },
    )


def test_matching_core_result_accepts_then_config_and_window_changes_invalidate(panel, monkeypatch):
    monkeypatch.setattr(
        "cervical_imu_lab.services.run_result_bundle.run_result_semantic_sha256", lambda result: "c" * 64
    )
    scope(panel)
    panel._emit_window("reviewed_window")
    result = result_for(panel)
    panel.set_result(result)
    assert panel.current_review.acceptance is not None
    assert panel.sensor_table.item(0, 2).text() == "not exported by core"
    assert panel.sensor_table.item(0, 0).text() == "S2"
    assert panel.sensor_table.item(0, 3).text() == "0.1"
    scope(panel, config=configuration_sha256({"x": 2}))
    assert panel.current_review.acceptance is None
    panel.set_result(result)
    assert panel.current_review.acceptance is None


def test_late_result_for_other_trial_cannot_accept_current_review(panel, monkeypatch):
    monkeypatch.setattr(
        "cervical_imu_lab.services.run_result_bundle.run_result_semantic_sha256", lambda result: "c" * 64
    )
    scope(panel)
    panel._emit_window("reviewed_window")
    result = result_for(panel)
    scope(panel, "E1_2")
    panel.set_result(result)
    assert panel.current_review.acceptance is None
    assert panel.sensor_table.rowCount() == 0


def test_raw_plot_masks_and_units_are_explicit(panel):
    scope(panel)
    assert panel.quiet_plot._y_label == "Acceleration norm (g)"
    assert panel.gyro_plot._y_label == "Angular rate (deg/s)"
    assert panel.sensor_selector.count() == 2
    assert panel.accel_min.value() == 0.75
    assert panel.accel_max.value() == 1.25
    assert panel.gyro_gate.value() == 5
    assert "not the raw norm" in panel.gyro_gate.toolTip()
    if panel.quiet_plot.backend_name == "pyqtgraph":
        series = panel.quiet_plot._plot.listDataItems()[0]
        assert np.isnan(series.yData[40])
    assert "leading/trailing padding excluded: 10/4" in panel.raw_qc_label.text()


def test_legacy_core_diagnostics_never_guess_sensor_order(panel, monkeypatch):
    monkeypatch.setattr(
        "cervical_imu_lab.services.run_result_bundle.run_result_semantic_sha256", lambda result: "c" * 64
    )
    scope(panel)
    panel._emit_window("reviewed_window")
    result = result_for(panel)
    del result.diagnostics["calibration"]["sensor_ids"]
    panel.set_result(result)
    assert panel.current_review.acceptance is not None
    assert panel.sensor_table.rowCount() == 0
    assert "No mapping is inferred" in panel.diagnostic_origin.text()
