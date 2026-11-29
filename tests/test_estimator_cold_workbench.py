"""Independent cold-workbench roundtrip, using only disposable synthetic state."""

from dataclasses import replace
from threading import Event

from cervical_imu_lab.services import DemoWorkbenchAdapter, RunMode, RunRequest
from cervical_imu_lab.services.estimator_branches import (
    iter_estimator_branches,
    pack_estimator_branches,
)
from cervical_imu_lab.services.jobs import GenerationJobManager
from cervical_imu_lab.services.run_result_bundle import run_result_semantic_sha256
from cervical_imu_lab.ui.workbench import WorkbenchWindow


def test_cold_restore_keeps_branch_controls_methods_target_and_selected_video_run(
    qtbot, tmp_path, monkeypatch,
):
    adapter = DemoWorkbenchAdapter()
    trials = tuple(item.trial_id for item in adapter.trial_records())[:3]
    parameters = {item.key: item.default for item in adapter.parameter_specs()}
    demo = adapter.compute(RunRequest(1, RunMode.COMMITTED, parameters, trials, trials[0]),
                           Event(), lambda *_: None)
    primary = replace(demo, run_id="SELECTED-RUN", parameters={**demo.parameters,
                      "orientation_method": "vqf", "tau_acc_s": 3.0})
    comparator = replace(primary, algorithm_name="Gyro-only diagnostic", parameters={
        **primary.parameters, "orientation_method": "gyro_only",
    }, positions=primary.positions + 0.125)
    selected = pack_estimator_branches("causal_vqf", {
        "causal_vqf": primary, "gyro_only": comparator,
    })
    latest = replace(selected, run_id="LATEST-PROCESSING-RUN", generation_id=2)
    expected_digests = {run.run_id: run_result_semantic_sha256(run) for run in (selected, latest)}
    windows = []

    def create(restore):
        window = WorkbenchWindow(DemoWorkbenchAdapter(), tmp_path,
                                 session_root=tmp_path / "cold-library", restore_session=restore)
        qtbot.addWidget(window)
        window.sessions.can_close = lambda: True
        window.sessions.can_leave = lambda: True
        window.sessions.timer.stop()
        window.sessions.recovery_timer.stop()
        windows.append(window)
        return window

    try:
        original = create(False)
        assert original.sessions.new("Estimator cold restore", "imu")
        original.algorithm_tab.auto_preview.setChecked(False)
        original._preview_timer.stop()
        for run in (selected, latest):
            original.ledger.commit(run)
            original.analysis_workspace.register_result(run)
        original._session_all_runs = {run.run_id: run for run in (selected, latest)}
        original.current_result = latest
        original.algorithm_tab.set_result(latest)
        original.runs_tab.set_runs(original.ledger.values())
        original.analysis_workspace.select_result(selected.run_id)
        assert original.video_tracking_tab._imu_run.run_id == selected.run_id
        controls = original.algorithm_tab.estimator_controls
        controls.selected._toggle(controls.selected.model().index(3, 0))
        controls.primary.setCurrentIndex(controls.primary.findData("gyro_only"))
        original.imu_comparison_tab.target_branch_combo.setCurrentIndex(
            original.imu_comparison_tab.target_branch_combo.findData("gyro_only"))
        expected_parent = original.imu_comparison_tab.current_parent_run()
        assert expected_parent.name == "SELECTED-RUN::gyro_only"
        expected_controls = controls.run_context()
        video_selector = original.video_tracking_tab.imu_estimator_selector
        video_selector._toggle_item(video_selector.model().index(0, 0))
        assert video_selector.checked_data() == ("gyro_only",)
        original._preview_timer.stop()
        assert original.sessions.save()
        session_id = original.sessions.record["session_id"]
        original.close()

        def forbidden(*_args, **_kwargs):
            raise AssertionError("Cold restore must not launch model computation")

        monkeypatch.setattr(DemoWorkbenchAdapter, "compute", forbidden)
        monkeypatch.setattr(GenerationJobManager, "submit", forbidden)
        restored = create(True)
        assert restored.sessions.record["session_id"] == session_id
        assert restored.current_result.run_id == latest.run_id
        assert restored.analysis_workspace.result.run_id == selected.run_id
        assert restored.video_tracking_tab._imu_run.run_id == selected.run_id
        assert restored.video_tracking_tab.imu_estimator_selector.checked_data() == ("gyro_only",)
        assert restored.algorithm_tab.estimator_controls.run_context() == expected_controls
        assert restored.imu_comparison_tab.target_branch_combo.currentData() == "gyro_only"
        assert restored.imu_comparison_tab.current_parent_run() == expected_parent
        assert not restored.jobs.is_busy
        assert not restored._preview_timer.isActive()
        for run_id, digest in expected_digests.items():
            retained = restored._session_all_runs[run_id]
            assert run_result_semantic_sha256(retained) == digest
            assert set(iter_estimator_branches(retained)) == {"causal_vqf", "gyro_only"}
        restored.analysis_workspace.select_result(latest.run_id)
        assert restored.video_tracking_tab._imu_run.run_id == latest.run_id
        restored.analysis_workspace.select_result(selected.run_id)
        assert restored.video_tracking_tab._imu_run.run_id == selected.run_id
    finally:
        for window in windows:
            window.sessions.can_close = lambda: True
            window.close()
