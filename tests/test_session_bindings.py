from dataclasses import replace
from pathlib import Path
from threading import Event

import numpy as np
import pytest

from cervical_imu_lab.persistence.tracking_bundle import save_tracking_bundle
from cervical_imu_lab.services import DemoWorkbenchAdapter, RunMode, RunRequest
from cervical_imu_lab.ui.session_bindings import (
    PreparedWorkspace,
    capture_workspace,
    preflight_workspace,
    restore_workspace,
)
from cervical_imu_lab.ui.session_widget_state import blocked_tree
from cervical_imu_lab.ui.workbench import WorkbenchWindow


@pytest.fixture
def windows(qtbot, tmp_path):
    created = []

    def build(adapter=None):
        window = WorkbenchWindow(
            adapter or DemoWorkbenchAdapter(),
            tmp_path,
            session_root=tmp_path / f"library_{len(created)}",
            restore_session=False,
        )
        qtbot.addWidget(window)
        window._session_restoring = True
        window.sessions.timer.stop()
        window.sessions.recovery_timer.stop()
        window.sessions.can_close = lambda: True
        created.append(window)
        return window

    yield build
    for window in created:
        window.close()


@pytest.fixture
def result():
    adapter = DemoWorkbenchAdapter()
    trials = tuple(row.trial_id for row in adapter.trial_records())
    return adapter.compute(
        RunRequest(
            generation_id=1,
            mode=RunMode.COMMITTED,
            parameters={s.key: s.default for s in adapter.parameter_specs()},
            selected_trials=trials,
            active_trial=trials[0],
        ),
        Event(),
        lambda *_: None,
    )


def test_prepared_files_reject_change_and_clear_verified_state(tmp_path):
    artifact = tmp_path / "artifact.bin"
    artifact.write_bytes(b"original")
    prepared = PreparedWorkspace()
    prepared.begin(tmp_path)
    prepared.ready = True
    prepared.verify_files()
    assert prepared.verified
    artifact.write_bytes(b"modified")
    with pytest.raises(ValueError, match="changed during loading"):
        prepared.verify_files()
    assert not prepared.verified
    with pytest.raises(ValueError, match="not been verified"):
        prepared.require_verified(tmp_path)


@pytest.mark.parametrize("missing_sensor", [False, True])
def test_dependent_saved_choices_restore_after_domain_inventories(
    windows, result, tmp_path, missing_sensor
):
    from test_data_qc_workspace import ReadOnlyAdapter
    from cervical_imu_lab.ui.calibration_status import trial_source_hash

    class InspectionAdapter(DemoWorkbenchAdapter):
        def inspect_calibration_input(self, trial_id):
            raw = ReadOnlyAdapter().inspect_calibration_input(trial_id)
            record = next(row for row in self.trial_records() if row.trial_id == trial_id)
            raw["source_sha256"] = trial_source_hash(self, record)
            return raw

    source = windows(InspectionAdapter())
    source.current_result = result
    source.ledger.commit(result)
    source.analysis_workspace.register_result(result, select=True)
    source._sync_calibration_scope(restoring=True)
    source.calibration_tab.sensor_selector.setCurrentText("S2")
    source.imu_comparison_tab.sync_parent_run(force=True)
    expected_trials = tuple(source.imu_comparison_tab.scope_detail_combo.currentData())
    assert expected_trials
    root = tmp_path / "dependent_choices"
    payload = capture_workspace(source, root)
    if missing_sensor:
        for state, key in (
            (payload["settings"]["calibration"], "sensor_selector"),
            (payload["settings"]["_consolidated_controls"]["data_qc"],
             "calibration_panel.sensor_selector"),
        ):
            state[key]["text"] = "S404"
    target = windows(InspectionAdapter())
    # A transactional candidate has not inspected its source yet.
    target.calibration_tab._scope = None
    target.calibration_tab._raw = None
    target.calibration_tab.sensor_selector.clear()
    with blocked_tree(target):
        warnings = restore_workspace(target, payload, root, replay_comparisons=False)
    choices = [warning for warning in warnings if "Saved choice is unavailable" in warning]
    if missing_sensor:
        assert len(choices) == 2 and all("S404" in warning for warning in choices)
        assert target.calibration_tab.sensor_selector.currentIndex() == -1
    else:
        assert not choices
        assert target.calibration_tab.sensor_selector.currentText() == "S2"
    assert tuple(target.imu_comparison_tab.scope_detail_combo.currentData()) == expected_trials
    assert target.imu_comparison_tab._selected_trial_snapshot == expected_trials


def test_prepared_restore_decodes_once_and_binds_exact_analysis_run_once(
    windows, result, tmp_path, monkeypatch
):
    import cervical_imu_lab.ui.session_bindings as bindings
    import cervical_imu_lab.ui.session_video as video_bindings

    source = windows()
    historical = replace(result, run_id="exact-historical")
    preview = replace(result, run_id="processing-preview", mode=RunMode.PREVIEW)
    source.ledger.commit(historical)
    source.current_result = preview
    source._session_kept_preview_ids = {preview.run_id}
    source.analysis_workspace.register_result(historical, select=True)
    root = tmp_path / "prepared_snapshot"
    payload = capture_workspace(source, root)
    # Empty branch visibility is intentional view state, not "select all".
    assert payload["video"]["imu_selection"]["run_id"] == historical.run_id
    payload["video"]["imu_selection"]["selected_branch_ids"] = []
    prepared = PreparedWorkspace()
    preflight_workspace(payload, root, prepared=prepared)
    prepared.verify_files()

    def unexpected_read(*args, **kwargs):
        pytest.fail("verified prepared artifacts must not be decoded again")

    monkeypatch.setattr(bindings, "load_session_graph", unexpected_read)
    monkeypatch.setattr(video_bindings, "load_video_results", unexpected_read)
    monkeypatch.setattr(video_bindings, "load_shared_video_state", unexpected_read)
    target = windows()
    bound = []
    original = target.video_tracking_tab.set_imu_run

    def bind(run):
        bound.append(run.run_id)
        original(run)

    monkeypatch.setattr(target.video_tracking_tab, "set_imu_run", bind)
    refresh_states = []
    alignment = target.video_tracking_tab._alignment_for_display

    def refresh():
        refresh_states.append(target.video_tracking_tab._restoring_shared_evidence)
        return alignment()

    monkeypatch.setattr(target.video_tracking_tab, "_alignment_for_display", refresh)
    with blocked_tree(target):
        restore_workspace(target, payload, root, prepared=prepared)
    assert bound == [historical.run_id]
    assert target.current_result.run_id == preview.run_id
    assert target.video_tracking_tab._imu_run.run_id == historical.run_id
    assert not target.video_tracking_tab.imu_estimator_selector.checked_data()
    assert refresh_states == [True]
    assert not target.video_tracking_tab._defer_comparison_refresh
    assert not target.video_tracking_tab._restoring_shared_evidence


def test_workspace_roundtrip_results_settings_and_paused_clock(windows, result, tmp_path):
    source = windows()
    preview = replace(result, run_id="saved-preview", mode=RunMode.PREVIEW)
    older = replace(result, run_id="older-retained")
    source.ledger.commit(result)
    source.current_result = preview
    source._session_kept_preview_ids = {preview.run_id}
    source._session_all_runs = {older.run_id: older}
    source.calibration_tab.start_s.setValue(1.25)
    source.calibration_tab._request_mode = "reviewed_window"
    source._selected_trials = tuple(source._selected_trials[:2])
    source.clock.set_range(0, 10)
    source.clock.seek(3.5)
    source.clock.set_speed(2)
    source.clock.play()
    video = source.algorithm_tab.video
    video.load_video(tmp_path / "shared-experiment.MOV")
    video.segment_end.setValue(12)
    video.segment_start.setValue(2)
    video.set_trial("E1_2")
    video.segment_end.setValue(48)
    video.segment_start.setValue(31)
    video.set_trial("E1_1")
    source.algorithm_tab.video._proxy_time = np.array([0.0, 1.0])
    source.algorithm_tab.video._proxy_angle = np.array([4.0, 8.0])
    root = tmp_path / "snapshot"
    payload = capture_workspace(source, root)
    assert set(payload["settings"]) >= {
        "project",
        "calibration",
        "algorithm",
        "overlay",
        "differences",
        "runs",
        "imu_comparison",
        "video_tracking",
    }
    preflight_workspace(payload, root)
    target = windows()
    target._job_result = lambda *_: pytest.fail("restore must not invoke result completion callbacks")
    target.adapter.compute = lambda *_: pytest.fail("restore must not launch compute")
    with blocked_tree(target):
        warnings = restore_workspace(target, payload, root)
    assert target.current_result.mode is RunMode.PREVIEW
    assert target.current_result.run_id == "saved-preview"
    assert target._session_run_catalogue.descriptor(result.run_id).mode is RunMode.COMMITTED
    assert set(target._session_run_catalogue) == {older.run_id, result.run_id, preview.run_id}
    assert result.run_id not in target._session_all_runs  # Unvisited history remains lazy.
    np.testing.assert_array_equal(target.current_result.positions, preview.positions)
    assert target.calibration_tab.start_s.value() == 1.25
    # A reversed draft (1.25..0.5) cannot retain a manually assigned valid flag.
    assert target.calibration_tab._request_mode == "invalid"
    assert target._selected_trials == source._selected_trials
    comparison = target.imu_comparison_tab
    # Methods is parent-RUN bound: an unbound historical shortcut must not be
    # restored as if it were current Methods evidence. Its saved result remains
    # available in the session graph.
    assert not hasattr(comparison, "source_combo")
    assert not any("source_combo" in warning or "result_source_combo" in warning for warning in warnings)
    assert target.clock.time == 3.5 and target.clock.speed == 2
    assert not target.clock.is_playing and not target._preview_timer.isActive()
    np.testing.assert_array_equal(target.algorithm_tab.video._proxy_angle, [4.0, 8.0])
    assert not any("unsupported" in warning.lower() for warning in warnings)
    video = target.algorithm_tab.video
    assert video.segment_start.value() == 2 and video.segment_end.isHidden()
    video.set_trial("E1_2")
    assert video.segment_start.value() == 31 and video.segment_end.isHidden()
    video.set_trial("E1_1")
    assert video.segment_start.value() == 2 and video.segment_end.isHidden()


def test_preflight_rejects_preview_ledger_before_live_state_changes(windows, result, tmp_path):
    from cervical_imu_lab.persistence.session_history import load_session_graph

    source = windows()
    source.current_result = replace(result, mode=RunMode.PREVIEW)
    root = tmp_path / "snapshot"
    payload = capture_workspace(source, root)
    graph = load_session_graph(root / payload["result_graph"])
    graph["runs"] = dict(graph["runs"])
    graph["ledger_ids"] = [result.run_id]
    payload["result_graph"] = "workspace/malicious_legacy_graph.zip"
    save_tracking_bundle(graph, root / payload["result_graph"])
    with pytest.raises(ValueError, match="preview"):
        preflight_workspace(payload, root)
    assert source.current_result.mode is RunMode.PREVIEW


def test_settings_only_template_restores_without_results(windows):
    source = windows()
    payload = {
        "settings_only": True,
        "settings": {
            "calibration": {"start_s": {"kind": "value", "value": 2.5}},
            "_domain": {"calibration_request_mode": "reviewed_window", "selected_trials": []},
        },
    }
    preflight_workspace(payload, Path("unused"))
    with blocked_tree(source):
        restore_workspace(source, payload, Path("unused"))
    assert source.calibration_tab.start_s.value() == 2.5
    assert source.calibration_tab._request_mode == "not_requested"
    assert source.current_result is None
    assert source._selected_trials == ()


def test_missing_external_sources_keep_saved_results(windows, result, tmp_path):
    source = windows()
    source.current_result = result
    source.algorithm_tab.video._video_path = tmp_path / "missing.mov"
    root = tmp_path / "snapshot"
    payload = capture_workspace(source, root)
    target = windows()
    with blocked_tree(target):
        warnings = restore_workspace(target, payload, root)
    assert target.current_result.run_id == result.run_id
    assert any("Context video is missing" in warning for warning in warnings)
    assert target.algorithm_tab.video._video_path is None


def test_geometry_exact_snapshot_prevents_cross_session_leak(windows, tmp_path):
    from cervical_imu_lab.domain.models import SensorCoordinate, SensorGeometry
    from cervical_imu_lab.ui.session_bindings import _SavedGeometryProvider

    geometry = SensorGeometry(
        tuple(
            SensorCoordinate(index, f"S{index}", "", float(index), float(index * 2)) for index in range(1, 9)
        ),
        "S8",
        source_sha256="a" * 64,
    )
    provider = _SavedGeometryProvider(
        geometry,
        "video_holder_geometry",
        "original-identity",
        {"units": "mm", "video_role": "non-ground-truth"},
        {"geometry": "a" * 64},
    )
    adapter = DemoWorkbenchAdapter()
    adapter.get_geometry_provider = lambda: provider
    source = windows(adapter)
    root = tmp_path / "snapshot"
    payload = capture_workspace(source, root)
    target_adapter = DemoWorkbenchAdapter()
    restored = []
    target_adapter.set_geometry_provider = restored.append
    target = windows(target_adapter)
    with blocked_tree(target):
        restore_workspace(target, payload, root)
    assert len(restored) == 1
    assert restored[0].cache_identity == "original-identity"
    assert restored[0].get_geometry() == geometry
    assert restored[0].source_hashes() == {"geometry": "a" * 64}


def test_processing_geometry_choice_mapping_and_sensor_label_setting_roundtrip(windows, tmp_path):
    from types import SimpleNamespace

    from test_processing_geometry import GeometryAdapter, mapping_provider

    def adapter():
        demo, geometry = DemoWorkbenchAdapter(), GeometryAdapter()
        for name in ("get_geometry_provider", "set_geometry_provider", "reset_geometry_provider",
                     "current_geometry_metadata"):
            setattr(demo, name, getattr(geometry, name))
        return demo

    source = windows(adapter())
    controls = source.algorithm_tab.geometry_controls
    mapping = mapping_provider()
    controls.video = SimpleNamespace(video_geometry_provider=lambda: mapping)
    controls.refresh(offer_draft=True)
    controls.source.setCurrentIndex(1)
    video_snapshot = controls.request_snapshot()
    controls.source.setCurrentIndex(0)  # Retain valid mapping while Workbook is the next-run choice.
    source.algorithm_tab.show_sensor_names.setChecked(True)
    root = tmp_path / "geometry-options"
    payload = capture_workspace(source, root)
    preflight_workspace(payload, root)
    target = windows(adapter())
    target.adapter.compute = lambda *_: pytest.fail("restore must not compute")
    with blocked_tree(target):
        restore_workspace(target, payload, root)
    restored = target.algorithm_tab.geometry_controls
    assert restored.source.currentText() == "Workbook coordinates"
    assert restored.source.model().item(1).isEnabled()
    assert target.algorithm_tab.show_sensor_names.isChecked()
    restored.source.setCurrentIndex(1)
    assert restored.request_snapshot() == video_snapshot
    assert not target.ledger.values()


def test_preflight_rejects_external_artifact_paths(windows, tmp_path):
    source = windows()
    payload = capture_workspace(source, tmp_path / "snapshot")
    payload["result_graph"] = "../outside.zip"
    with pytest.raises(ValueError, match="escapes"):
        preflight_workspace(payload, tmp_path / "snapshot")
