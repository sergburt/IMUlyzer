"""Editor visibility follows selected tracking without rewriting frozen comparisons."""

from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from test_shared_video_measurement_invariants import dataset_fixture, retained_run, tracked_evidence
from test_shared_video_workbench_integration import shared_window  # noqa: F401

from cervical_imu_lab.ui.shared_video_controller import (
    editor_tracking_diagnostics,
    refresh_shared_measurements,
)
from cervical_imu_lab.ui.shared_video_views import SharedVideoPlots
from cervical_imu_lab.video.shared_comparison import compare_trial


@pytest.fixture
def plots_factory(qtbot):
    # pytest-qt stores weak widget references. Keep these unparented plot widgets
    # alive through its post-call event drain, then destroy them while their
    # Python graphics-item attributes are still intact.
    from PySide6.QtCore import QCoreApplication, QEvent
    from shiboken6 import isValid

    created = []

    def create():
        widget = SharedVideoPlots()
        created.append(widget)
        qtbot.addWidget(widget)
        return widget

    yield create
    for widget in created:
        if isValid(widget):
            widget.close()
            widget.deleteLater()
            QCoreApplication.sendPostedEvents(widget, QEvent.Type.DeferredDelete)


def diagnostic(missing=True):
    return {"tracking": dataset_fixture(missing=missing)["tracking"],
            "source_label": "Selected Video revision: corrected"}


def with_validity(result, valid):
    sources = np.asarray(result.observation_source, dtype="U64").copy()
    sources[~valid] = "missing"
    return replace(result, valid=valid, observation_source=sources, endpoint_observed=None)


def test_editor_quality_is_separate_and_survives_branch_filter(plots_factory):
    dataset = dataset_fixture()
    records = [compare_trial(retained_run(), "E1_1", dataset)]
    before = deepcopy((dataset, records))
    view = plots_factory()
    current = diagnostic()
    view.set_measurements(dataset, records, tracking_diagnostics=current)
    assert view.plots[3].row_labels[0] == "S1 (1/5)"
    assert np.isnan(view._series[3][0].y[2])
    assert "corrected" in view.plots[3].source_note.text()
    current["tracking"]["valid"][2][0] = True  # Detached from caller.
    view.set_visible_branches([])
    assert view.plots[3].row_labels[0] == "S1 (1/5)"
    assert (view.dataset, view.records) == before == (dataset, records)
    view.set_measurements(dataset, records)  # Default Analysis remains RUN-bound.
    assert view.plots[3].row_labels[0] == "S1 (0/5)"


def test_no_editor_result_does_not_fall_back_to_run_quality(plots_factory):
    view = plots_factory()
    view.set_measurements(dataset_fixture(), [], tracking_diagnostics={
        "tracking": None, "source_label": "Selected Video result unavailable"})
    assert view.dataset is not None
    assert view.plots[3].row_labels == []
    assert view._series[3] == []
    view.set_visible_branches([])
    assert view.plots[3].row_labels == []


def test_quality_specification_roundtrip_and_render_preserve_source(plots_factory):
    dataset = dataset_fixture()
    records = [compare_trial(retained_run(), "E1_1", dataset)]
    view, restored = plots_factory(), plots_factory()
    view.set_measurements(dataset, records, tracking_diagnostics=diagnostic())
    view.tabs.setCurrentIndex(3)
    specification = view.specification()
    restored.restore_specification(specification)
    assert restored.plots[3].row_labels[0] == "S1 (1/5)"
    assert restored.specification() == specification
    figure = restored.render_figure()
    assert np.isnan(figure.axes[0].lines[0].get_ydata()[2])
    assert any("corrected" in text.get_text() for text in figure.texts)
    view.tabs.setCurrentIndex(1)
    assert "tracking_diagnostics" not in view.specification()


def test_selected_baseline_and_corrected_representation_are_respected():
    corrected = tracked_evidence()
    valid = corrected.valid.copy()
    valid[2, 0] = False
    baseline = with_validity(corrected, valid)
    tab = SimpleNamespace(
        _tracking_result=corrected,
        _analysis_tracking_result=lambda: baseline,
        _tapnext_has_corrections=lambda: True,
        tapnext_representation_combo=SimpleNamespace(currentText=lambda: "Original baseline"),
    )
    selected = editor_tracking_diagnostics(tab)
    assert not selected["tracking"]["valid"][2, 0]
    assert "Original baseline" in selected["source_label"]
    tab._analysis_tracking_result = lambda: corrected
    assert editor_tracking_diagnostics(tab)["tracking"]["valid"][2, 0]
    tab._tracking_result = None
    assert editor_tracking_diagnostics(tab)["tracking"] is None


def test_rerun_updates_quality_but_retains_exact_run_binding(shared_window):  # noqa: F811
    window, run, _ = shared_window
    tab = window.video_tracking_tab
    before_dataset = deepcopy(tab.shared_plots.dataset)
    before_records = deepcopy(tab.shared_plots.records)
    before_bindings = deepcopy(window.shared_video_registry.runs)
    # The same frozen-selection contract used by current Processing RUNs.
    tab._imu_run = replace(run, context={**run.context, "processing_tracking_selections": {"E1": "old"}})
    valid = tab._tracking_result.valid.copy()
    valid[:, 0] = False
    tab._tracking_result = with_validity(tab._tracking_result, valid)
    refresh_shared_measurements(tab)
    assert tab.shared_plots.plots[3].row_labels[0] == "S1 (5/5)"
    assert tab.shared_plots.dataset == before_dataset
    assert tab.shared_plots.records == before_records
    assert window.shared_video_registry.runs == before_bindings
    # Selecting an unloaded/missing editor revision cannot show the old quality lanes.
    tab._tracking_result = None
    refresh_shared_measurements(tab)
    assert tab.shared_plots.plots[3].row_labels == []
    assert tab.shared_plots.records == before_records


def test_comparison_failure_still_shows_selected_tracking(shared_window, monkeypatch):  # noqa: F811
    window, _run, _ = shared_window
    tab = window.video_tracking_tab

    def fail(_tab):
        raise ValueError("comparison unavailable")

    monkeypatch.setattr("cervical_imu_lab.ui.shared_video_controller.refresh_shared_measurements", fail)
    tab._refresh_comparison()
    assert tab.shared_plots.records == []
    assert len(tab.shared_plots.plots[3].row_labels) == 8
    assert "comparison unavailable" in tab.shared_plots.message.text()
