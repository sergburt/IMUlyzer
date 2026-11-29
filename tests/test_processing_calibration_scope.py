"""Processing must freeze Data calibration independently for every computed trial."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
from test_data_qc_workspace import CONFIG, SOURCE, ReadOnlyAdapter, scope

from cervical_imu_lab.calibration_thresholds import CalibrationThresholds
from cervical_imu_lab.core_adapter import CorpusWorkbenchAdapter
from cervical_imu_lab.services import PlaybackClock
from cervical_imu_lab.services.calibration_review import CalibrationReview, CalibrationScope
from cervical_imu_lab.ui.data_qc_workspace import CalibrationReviewPanel
from cervical_imu_lab.ui.tabs import AlgorithmLabTab


@pytest.fixture
def panel(qtbot):
    panel = CalibrationReviewPanel(ReadOnlyAdapter())
    qtbot.addWidget(panel)
    scope(panel)
    for trial, window, limits in (
        ("E1_1", (.04, .8), CalibrationThresholds(.8, 1.2, 2)),
        ("E1_2", (.2, 1.0), CalibrationThresholds(.9, 1.1, 3)),
    ):
        panel._reviews.set(CalibrationReview(
            CalibrationScope("session-1", trial, SOURCE), window_s=window,
            request="reviewed_window", config_sha256=CONFIG, native_time_origin_s=.2295,
            thresholds=limits,
        ))
    return panel


def adapter_and_parameters():
    adapter = CorpusWorkbenchAdapter.__new__(CorpusWorkbenchAdapter)
    adapter.get_geometry_provider = lambda: SimpleNamespace(source_kind="workbook")
    adapter._entries = {trial: {"source_csv": {"sha256": SOURCE}} for trial in ("E1_1", "E1_2", "E1_3")}
    values = dict(geometry_reference="trial start", reference_frame="C7 body-relative",
                  orientation_method="vqf", tau_acc_s=3, static_window_s=.5,
                  reverse_sensor_assignment=False, spatial_smoothness=.2, robust_huber_deg=3,
                  compute_uncertainty=False, uncertainty_stride=1)
    return adapter, values


def test_each_trial_uses_own_review_bounds_and_thresholds_without_switching_data(panel):
    original_scope = panel._scope
    contexts = panel.contexts_for_trials({trial: SOURCE for trial in ("E1_1", "E1_2", "E1_3")}, {"x": 1})
    assert panel._scope == original_scope
    assert contexts["E1_1"]["window_s"] == pytest.approx([.2695, 1.0295])
    assert contexts["E1_2"]["window_s"] == pytest.approx([.4295, 1.2295])
    assert contexts["E1_3"] == {"request": "not_requested"}
    adapter, values = adapter_and_parameters()
    request = SimpleNamespace(active_trial="E1_1", context={"calibration_by_trial": contexts})
    first = adapter._analysis_config("E1_1", request, values)
    second = adapter._analysis_config("E1_2", request, values)
    third = adapter._analysis_config("E1_3", request, values)
    assert first.static_window_start_s == pytest.approx(.2695)
    assert second.static_window_start_s == pytest.approx(.4295)
    assert second.static_window_end_s == pytest.approx(1.2295)
    assert first.calibration_thresholds.maximum_corrected_gyro_rms_deg_s == 2
    assert second.calibration_thresholds.maximum_corrected_gyro_rms_deg_s == 3
    assert third.static_window_start_s is None and third.static_window_s == .5


@pytest.mark.parametrize("mode", ["invalid", "rejected"])
def test_nonactive_invalid_review_blocks_batch_instead_of_falling_back(panel, mode):
    key = CalibrationScope("session-1", "E1_2", SOURCE)
    panel._reviews.set(replace(panel._reviews.get(key), request=mode))
    with pytest.raises(ValueError, match=f"E1_2: calibration is {mode}"):
        panel.contexts_for_trials({"E1_1": SOURCE, "E1_2": SOURCE}, {"x": 1})


def test_nonactive_review_requires_exact_inspected_source(panel, monkeypatch):
    inspect = panel.adapter.inspect_calibration_input
    monkeypatch.setattr(panel.adapter, "inspect_calibration_input",
                        lambda trial: {**inspect(trial), "source_sha256": "b" * 64})
    with pytest.raises(ValueError, match="E1_2: calibration source cannot be verified"):
        panel.contexts_for_trials({"E1_2": SOURCE}, {"x": 1})


def test_other_session_and_other_source_reviews_never_leak(panel):
    assert panel.contexts_for_trials({"E1_2": "b" * 64}, {"x": 1})["E1_2"]["request"] == "not_requested"
    scope(panel, session="another-session")
    assert panel.contexts_for_trials({"E1_2": SOURCE}, {"x": 1})["E1_2"]["request"] == "not_requested"


def test_adapter_rejects_missing_or_cross_trial_context(panel):
    adapter, values = adapter_and_parameters()
    contexts = panel.contexts_for_trials({"E1_1": SOURCE}, {"x": 1})
    request = SimpleNamespace(active_trial="E1_1", context={"calibration_by_trial": contexts})
    with pytest.raises(ValueError, match="missing per-trial"):
        adapter._analysis_config("E1_2", request, values)
    contexts["E1_2"] = contexts["E1_1"]
    with pytest.raises(ValueError, match="another trial/source"):
        adapter._analysis_config("E1_2", request, values)


def test_processing_default_is_fixed_and_control_absent_even_after_legacy_restore(qtbot, tmp_path):
    # Obtain declarations without loading recordings or creating any output.
    specs = CorpusWorkbenchAdapter._parameter_specs()
    tab = AlgorithmLabTab(specs, (), PlaybackClock(), tmp_path)
    qtbot.addWidget(tab)
    editor = tab.parameter_panel._widgets["static_window_s"]
    editor.setValue(1.2)  # A historical saved control must not replace the Data default.
    assert not hasattr(tab.parameter_panel, "advanced_toggle")
    assert not editor.isEnabled() and not editor.isVisibleTo(tab)
    assert tab.parameter_values()["static_window_s"] == .5
    tab.set_calibration_context({"request": "reviewed_window", "window_s": [.2, .9]})
    assert "Data reviewed window" in tab.calibration_source.text()
    assert "0.2–0.9" in tab.calibration_source.text()
