"""Visible saved-run comparisons, explicit sweep sources and honest data export."""

from dataclasses import replace
from threading import Event

import numpy as np
import pytest

from cervical_imu_lab.services import DemoWorkbenchAdapter, RunMode, RunRequest, ScientificExportService
from cervical_imu_lab.ui.imu_comparison_workspace import ImuComparisonWorkspace
from cervical_imu_lab.ui.methods_workspace import MethodsWorkspace
from cervical_imu_lab.ui.tabs import RunsTab
from cervical_imu_lab.ui.workbench import WorkbenchWindow


@pytest.fixture
def source():
    adapter = DemoWorkbenchAdapter()
    trials = tuple(item.trial_id for item in adapter.trial_records())
    return adapter.compute(
        RunRequest(1, RunMode.COMMITTED, {p.key: p.default for p in adapter.parameter_specs()},
                   trials, trials[0]), Event(), lambda *_: None,
    )


def test_visible_saved_run_comparison_missing_is_not_zero_and_units_guard(qtbot, source):
    adapter = DemoWorkbenchAdapter()
    comparison = ImuComparisonWorkspace(adapter=adapter, trials=adapter.trial_records())
    runs = RunsTab()
    workspace = MethodsWorkspace(comparison, runs)
    qtbot.addWidget(workspace)
    qtbot.addWidget(runs)
    a = replace(source, run_id="a", metrics={"repeatability_rms_deg": 2., "missing_in_b": 9.})
    b = replace(source, run_id="b", metrics={"repeatability_rms_deg": 5.})
    runs.set_runs((a, b))
    runs.run_a.setCurrentIndex(runs.run_a.findData("a"))
    runs.run_b.setCurrentIndex(runs.run_b.findData("b"))

    def cells():
        return {workspace.comparison_table.item(row, 0).text():
                workspace.comparison_table.item(row, 3).text()
                for row in range(workspace.comparison_table.rowCount())}

    assert cells()["metrics · repeatability_rms_deg"] == "+3"
    assert cells()["metrics · missing_in_b"] == "missing (not zero)"
    runs.set_runs((a, replace(b, angle_unit="rad")))
    workspace.refresh_saved_comparison()
    assert "INCOMPATIBLE" in workspace.comparison_scope.text()
    assert cells()["metrics · repeatability_rms_deg"] != "+3"


def test_stored_smoothing_sweep_selection_is_explicit_and_stable(qtbot, source):
    runs = RunsTab()
    qtbot.addWidget(runs)
    sweep = replace(source, run_id="stored-sweep", arrays={**source.arrays,
        "sweep_spatial_smoothness": np.array([0.1, 0.2]),
        "sweep_repeatability_rms_deg": np.array([1., 2.]),
        "sweep_baseline_difference_deg": np.array([2., 3.]),
    })
    runs.set_runs((sweep,))
    assert runs.sensitivity_source.currentData() == "__historical__"
    runs.sensitivity_source.setCurrentIndex(runs.sensitivity_source.findData(sweep.run_id))
    assert sweep.run_id in runs.sensitivity_plot._title
    runs.set_runs((sweep, replace(source, run_id="newer-nonsweep")))
    assert runs.sensitivity_source.currentData() == sweep.run_id
    assert sweep.run_id in runs.sensitivity_plot._title


def test_data_export_never_calls_figure_renderer(source, tmp_path, monkeypatch):
    service = ScientificExportService()
    monkeypatch.setattr(service, "_export_matplotlib_figures",
                        lambda *_: pytest.fail("Data-only export rendered figures"))
    receipt = service.export_bundle(source, tmp_path, include_figures=False)
    assert receipt.files
    assert any(path.suffix == ".csv" for path in receipt.files)
    assert any(path.name.endswith("_provenance.json") for path in receipt.files)
    assert not any(path.suffix in {".png", ".svg", ".pdf"} for path in receipt.files)


def test_methods_parent_selection_uses_binding_without_hidden_source_replicas(qtbot):
    from cervical_imu_lab.estimation.comparison_specs import EvidenceDigest

    adapter = DemoWorkbenchAdapter()
    workspace = ImuComparisonWorkspace(adapter=adapter, trials=adapter.trial_records())
    qtbot.addWidget(workspace)
    parent = [EvidenceDigest("RUN-A", "a" * 64)]
    workspace.bind_parent_run(lambda: parent[0])
    assert workspace.current_parent_run() == parent[0]
    parent[0] = EvidenceDigest("RUN-B", "b" * 64)
    workspace.sync_parent_run()
    assert workspace.current_parent_run() == parent[0]
    assert not hasattr(workspace, "source_combo")
    assert not hasattr(workspace, "_source_results")
    assert not hasattr(workspace, "set_primary_result")


def test_moved_method_controls_are_dirty_and_recovered(qtbot, source, tmp_path):
    window = WorkbenchWindow(DemoWorkbenchAdapter(), tmp_path,
                             session_root=tmp_path / "library", restore_session=False)
    qtbot.addWidget(window)
    window.sessions.can_close = lambda: True
    try:
        assert window.sessions.new("Moved controls recovery", "imu")
        window.algorithm_tab.auto_preview.setChecked(False)
        window.ledger.commit(source)
        window.runs_tab.set_runs(window.ledger.values())
        assert window.sessions.save()
        window.runs_tab.run_a.setCurrentIndex(window.runs_tab.run_a.findData(source.run_id))
        window.runs_tab.run_b.setCurrentIndex(window.runs_tab.run_b.findData(source.run_id))
        window.sessions.poll()
        assert window.sessions.dirty
        window.sessions.save_recovery()
        window.runs_tab.run_a.setCurrentIndex(0)
        window.runs_tab.run_b.setCurrentIndex(0)
        window.sessions.restore_draft()
        assert window.runs_tab.run_a.currentData() == source.run_id
        assert window.runs_tab.run_b.currentData() == source.run_id
        assert window.methods_workspace.comparison_table.rowCount() > 3
        assert not window.jobs.is_busy and not window._preview_timer.isActive()
    finally:
        window.close()
