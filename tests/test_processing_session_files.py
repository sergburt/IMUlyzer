"""Portable Processing drafts retain timing without changing saved evidence."""

from copy import deepcopy
import json
import shutil
import threading

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QGroupBox, QMessageBox
from test_shared_video_workbench_integration import shared_window

from cervical_imu_lab.persistence.hashing import hash_object
from cervical_imu_lab.services import processing_setup as files
from cervical_imu_lab.ui.processing_setup import apply_state, capture_state


def timing(trial):
    return {"native_time_s": np.array([2., 2.1, 2.2]), "source_sha256": "a" * 64}


def prepared(window):
    tab = window.algorithm_tab
    tab.video.bind_trial_timing(timing)
    tab.set_active_trial("E1_1")
    tab.video.segment_start.setValue(.08)
    tab.set_active_trial("E1_2")
    tab.video.segment_start.setValue(.16)
    tab.show_sensor_names.setChecked(True)
    tab.geometry_controls.allow_fallback.setChecked(True)
    assert not hasattr(tab.parameter_panel, "advanced_toggle")
    combo = tab.estimator_controls.selected
    combo.model().item(1).setCheckState(Qt.CheckState.Checked)
    combo._update_summary()
    return capture_state(window)


@pytest.mark.parametrize("name,expected", [
    ("draft", "draft.processingsetup.json"),
    ("draft.json", "draft.processingsetup.json"),
    ("draft.processingsetup", "draft.processingsetup.json"),
    ("draft.processingsetup.json", "draft.processingsetup.json"),
])
def test_filename(name, expected):
    assert files.setup_path(name).name == expected


def test_cross_session_roundtrip_and_shared_video_alignment(shared_window, tmp_path):
    window, run, build = shared_window
    state = prepared(window)
    path = files.save_setup(state, tmp_path / "draft.json", timing)
    target = build()
    target.algorithm_tab.video.bind_trial_timing(timing)
    target.video_tracking_tab.shared_alignment_provider = target.algorithm_tab.video.alignment_for_trial
    frozen = deepcopy(run.context)
    loaded, warnings = files.read_setup(path, capture_state(target), target.algorithm_tab.parameter_panel.specs, timing)
    assert not warnings
    target._session_restoring = False
    apply_state(target, loaded)
    result = capture_state(target)
    for key in ("parameters", "estimators", "views", "active_trial", "video_segments", "allow_workbook_fallback"):
        assert result[key] == state[key]
    video = files.inspect_video(target.algorithm_tab.video._video_path)
    for trial, start in (("E1_1", .08), ("E1_2", .16)):
        record = target.video_tracking_tab.shared_alignment_provider(trial, video)
        assert record["segment_start_s"] == pytest.approx(start)
        assert record["segment_end_s"] == pytest.approx(start + .2)
    assert run.context == frozen and window.current_result is run
    assert not target._preview_timer.isActive()
    assert not target.clock.is_playing
    assert target.sessions.dirty
    block = target.algorithm_tab.findChild(QGroupBox, "processingSessionBlock")
    assert block.title() == "Session"
    assert target.algorithm_tab.save_setup_button.text() == "Save Session…"


@pytest.mark.parametrize("mismatch", ["source", "timeline", "video"])
def test_identity_mismatch_leaves_controls_untouched(shared_window, tmp_path, monkeypatch, mismatch):
    window, _, _ = shared_window
    state = prepared(window)
    path = files.save_setup(state, tmp_path / "draft", timing)
    def changed(trial):
        raw = timing(trial)
        if mismatch == "source":
            raw["source_sha256"] = "b" * 64
        elif mismatch == "timeline":
            raw["native_time_s"] = np.array([2., 2.15, 2.2])
        return raw
    if mismatch == "video":
        original = files.inspect_video
        monkeypatch.setattr(files, "inspect_video", lambda path: {**original(path), "sha256": "b" * 64})
    before = capture_state(window)
    with pytest.raises(ValueError, match="differs|unavailable"):
        files.read_setup(path, before, window.algorithm_tab.parameter_panel.specs, changed)
    assert capture_state(window) == before


def test_identical_relocated_video_allowed(shared_window, tmp_path):
    window, _, _ = shared_window
    state = prepared(window)
    path = files.save_setup(state, tmp_path / "draft", timing)
    current = deepcopy(state)
    original = state["video_segments"]["sources"]["E1"]
    relocated = tmp_path / "relocated.mp4"
    shutil.copyfile(original, relocated)
    current["video_segments"]["sources"]["E1"] = str(relocated)
    loaded, _ = files.read_setup(path, current, window.algorithm_tab.parameter_panel.specs, timing)
    assert loaded["video_segments"]["sources"]["E1"] == str(relocated)
    for trial in ("E1_1", "E1_2"):
        assert files.path_key(relocated) in loaded["video_segments"]["segments"][trial]


def test_uncovered_segment_is_explicit_warning(shared_window, tmp_path):
    window, _, _ = shared_window
    state = prepared(window)
    key = next(iter(state["video_segments"]["segments"]["E1_2"]))
    state["video_segments"]["segments"]["E1_2"][key]["start_s"] = 100.
    path = files.save_setup(state, tmp_path / "draft", timing)
    loaded, warnings = files.read_setup(path, state, window.algorithm_tab.parameter_panel.specs, timing)
    assert warnings == ["E1_2: video does not cover the full trial"]
    assert loaded["video_segments"]["segments"]["E1_2"][key]["start_s"] == 100.


def test_background_save_load_and_busy_guard(shared_window, tmp_path, qtbot, monkeypatch):
    window, _, _ = shared_window
    prepared(window)
    ids, errors = [], []
    original = files.inspect_video
    def inspect(path):
        ids.append(threading.get_ident())
        return original(path)
    monkeypatch.setattr(files, "inspect_video", inspect)
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: errors.append(args[-1]))
    actions = window.processing_setup_actions
    actions.start(tmp_path / "async", loading=False)
    assert window.sessions.busy()
    assert not window.algorithm_tab.load_setup_button.isEnabled()
    qtbot.waitUntil(lambda: actions.worker is None, timeout=30000)
    assert not errors
    assert ids and all(i != threading.get_ident() for i in ids)
    window.algorithm_tab.show_sensor_names.setChecked(False)
    actions.start(tmp_path / "async.processingsetup.json", loading=True)
    qtbot.waitUntil(lambda: actions.worker is None, timeout=30000)
    assert not errors
    assert window.algorithm_tab.show_sensor_names.isChecked()
    assert window.algorithm_tab.load_setup_button.isEnabled()
    assert not window._preview_timer.isActive()


def test_bad_digest_and_wrong_file_type_rejected(shared_window, tmp_path):
    window, _, _ = shared_window
    state = prepared(window)
    path = files.save_setup(state, tmp_path / "draft", timing)
    data = json.loads(path.read_text())
    data["state"]["views"]["sensor_names"] = False
    # Test fixture only; production writes go through the atomic saver.
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="identity mismatch"):
        files.read_setup(path, state, window.algorithm_tab.parameter_panel.specs, timing)
    data["schema"] = "video_setup"
    data["setup_sha256"] = hash_object({k: v for k, v in data.items() if k != "setup_sha256"})
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="not a Video setup"):
        files.read_setup(path, state, window.algorithm_tab.parameter_panel.specs, timing)


def test_parameter_values_and_geometry_snapshot_roundtrip(shared_window, tmp_path, monkeypatch):
    from test_processing_geometry import GeometryAdapter, mapping_provider
    window, run, _ = shared_window
    geometry = GeometryAdapter()
    for name in ("get_geometry_provider", "set_geometry_provider", "current_geometry_metadata"):
        monkeypatch.setattr(window.adapter, name, getattr(geometry, name), raising=False)
    window.algorithm_tab.geometry_controls.bind(window.adapter, window.video_tracking_tab)
    state = prepared(window)
    specs = window.algorithm_tab.parameter_panel.specs
    spec = next(spec for spec in specs if spec.kind == "float" and spec.key not in ("static_window_s",))
    old_value = state["parameters"][spec.key]
    editor = window.algorithm_tab.parameter_panel._widgets[spec.key]
    editor.setValue(editor.maximum() if old_value != editor.maximum() else editor.minimum())
    geometry.set_geometry_provider(mapping_provider())
    expected = capture_state(window)
    path = files.save_setup(expected, tmp_path / "geometry", timing)
    geometry.reset_geometry_provider()
    editor.setValue(old_value)
    restored, _ = files.read_setup(path, capture_state(window), specs, timing)
    apply_state(window, restored)
    actual = capture_state(window)
    assert actual["parameters"] == expected["parameters"]
    assert hash_object(actual["geometry"]) == hash_object(expected["geometry"])
    assert geometry.provider.source_kind == "video_holder_geometry"
    assert window.current_result is run


def test_unlinked_draft_and_invalid_parameter_types(shared_window, tmp_path):
    window, _, _ = shared_window
    state = prepared(window)
    state["video_segments"] = {"schema": 2, "sources": {}, "segments": {"E1_2": {"": {"start_s": 2.5}}}}
    path = files.save_setup(state, tmp_path / "unlinked", None)
    specs = window.algorithm_tab.parameter_panel.specs
    loaded, warnings = files.read_setup(path, state, specs, None)
    assert loaded["video_segments"] == state["video_segments"] and not warnings
    original = json.loads(path.read_text())
    numeric = next(spec.key for spec in specs if spec.kind == "float")
    for value in (True, "1.5", None):
        data = deepcopy(original)
        data["state"]["parameters"][numeric] = value
        data["setup_sha256"] = hash_object({k: v for k, v in data.items() if k != "setup_sha256"})
        path.write_text(json.dumps(data))
        with pytest.raises(ValueError, match="Invalid Processing parameter"):
            files.read_setup(path, state, specs, None)


def test_import_aborts_if_draft_changes_during_check(shared_window, tmp_path, qtbot, monkeypatch):
    window, _, _ = shared_window
    state = prepared(window)
    path = files.save_setup(state, tmp_path / "draft", timing)
    errors = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: errors.append(args[-1]))
    actions = window.processing_setup_actions
    actions.start(path, loading=True)
    # Programmatic change emulates a draft update arriving from another workspace.
    window.algorithm_tab.show_sensor_names.setChecked(False)
    qtbot.waitUntil(lambda: actions.worker is None, timeout=30000)
    assert len(errors) == 1 and "changed during verification" in errors[0]
    assert not window.algorithm_tab.show_sensor_names.isChecked()


def test_dialog_cancellation_does_not_change_setup(shared_window, monkeypatch):
    from PySide6.QtWidgets import QFileDialog
    window, _, _ = shared_window
    before = prepared(window)
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args: ("", ""))
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args: ("", ""))
    window.processing_setup_actions.save_dialog()
    window.processing_setup_actions.load_dialog()
    assert capture_state(window) == before
    assert window.processing_setup_actions.worker is None


def all_series_drafts(window):
    from dataclasses import replace
    from cervical_imu_lab.calibration_thresholds import CalibrationThresholds
    from cervical_imu_lab.services.calibration_review import (
        CalibrationAcceptance, CalibrationReview, CalibrationScope, configuration_sha256,
    )
    from cervical_imu_lab.ui.calibration_status import trial_source_hash
    from cervical_imu_lab.ui.data_setup import session_id

    config = configuration_sha256(window.algorithm_tab.parameter_values())
    for i, record in enumerate(window.adapter.trial_records()):
        scope = CalibrationScope(session_id(window), record.trial_id,
                                 trial_source_hash(window.adapter, record))
        review = CalibrationReview(scope, window_s=(.01 * i, .5 + .01 * i),
                                   request="rejected" if i == 8 else "reviewed_window",
                                   config_sha256=config, native_time_origin_s=2.,
                                   thresholds=CalibrationThresholds(.7, 1.3, 4. + i))
        if i == 0:
            review = replace(review, acceptance=CalibrationAcceptance(
                "evidence-not-to-export", "c" * 64, review.request_sha256(), config,
                "accepted_reviewed_explicit"))
        window.calibration_tab._reviews.set(review)
    model = window.project_tab.trial_model
    model._included = {"E1_1", "E2_2", "E3_8"}
    window._selected_trials = model.included_trial_ids()
    window.data_qc_workspace.views.setCurrentIndex(1)


def test_all_series_data_and_processing_roundtrip_without_results(shared_window, tmp_path, monkeypatch):
    from cervical_imu_lab.services.calibration_review import CalibrationScope
    window, run, build = shared_window
    prepared(window)
    monkeypatch.setattr(window.sessions, "record", {"session_id": "source-session"})
    all_series_drafts(window)
    expected = capture_state(window)
    assert len(expected["data_setup"]["trials"]) == 22
    path = files.save_setup(expected, tmp_path / "all_series", timing)
    text = path.read_text()
    assert "evidence-not-to-export" not in text
    assert '"acceptance"' not in text
    assert '"source-session"' not in text
    target = build()
    monkeypatch.setattr(target.sessions, "record", {"session_id": "destination-session"})
    monkeypatch.setattr(target.sessions, "refresh", lambda: None)
    all_series_drafts(target)
    # Keep another session's review untouched when importing into this one.
    original = next(iter(target.calibration_tab._reviews._reviews.values()))
    from dataclasses import replace
    foreign = replace(original, scope=replace(original.scope, session_id="other-session"), acceptance=None)
    target.calibration_tab._reviews.set(foreign)
    frozen = deepcopy(run.context)
    loaded, _ = files.read_setup(path, capture_state(target), target.algorithm_tab.parameter_panel.specs, timing)
    apply_state(target, loaded)
    actual = capture_state(target)
    assert actual["data_setup"] == expected["data_setup"]
    assert actual["parameters"] == expected["parameters"]
    assert target._selected_trials == ("E1_1", "E2_2", "E3_8")
    for trial, row in actual["data_setup"]["trials"].items():
        scope = CalibrationScope("destination-session", trial, row["source_sha256"])
        assert target.calibration_tab._reviews.get(scope).acceptance is None
    assert target.calibration_tab._reviews.get(foreign.scope) == foreign
    assert run.context == frozen and window.current_result is run
    assert not target._preview_timer.isActive()
    assert not target.clock.is_playing
    # Non-active series are available when the user visits them later.
    target.algorithm_tab.set_active_trial("E3_8")
    target._sync_calibration_scope(restoring=True)
    assert target.calibration_tab.start_s.value() == pytest.approx(.21)
    assert target.calibration_tab.gyro_gate.value() == pytest.approx(25.)


@pytest.mark.parametrize("change", ["source", "trial", "thresholds", "acceptance", "inclusion"])
def test_data_setup_invalid_import_is_atomic(shared_window, tmp_path, change):
    window, _, _ = shared_window
    prepared(window)
    all_series_drafts(window)
    before = capture_state(window)
    path = files.save_setup(before, tmp_path / "data", timing)
    payload = json.loads(path.read_text())
    data = payload["state"]["data_setup"]
    if change == "source":
        data["trials"]["E3_8"]["source_sha256"] = "f" * 64
    elif change == "trial":
        data["trials"].pop("E3_7")
    elif change == "thresholds":
        data["trials"]["E2_1"]["calibration"]["thresholds"]["minimum_acc_norm_g"] = -1
    elif change == "acceptance":
        data["trials"]["E2_1"]["calibration"]["acceptance"] = {"result_id": "fake"}
    else:
        data["selected_trials"].append("E9_1")
    payload["setup_sha256"] = hash_object({k: v for k, v in payload.items() if k != "setup_sha256"})
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError):
        files.read_setup(path, before, window.algorithm_tab.parameter_panel.specs, timing)
    assert capture_state(window) == before


def test_legacy_processing_setup_preserves_data_choices(shared_window, tmp_path):
    window, _, _ = shared_window
    prepared(window)
    all_series_drafts(window)
    before = capture_state(window)
    path = files.save_setup(before, tmp_path / "legacy", timing)
    payload = json.loads(path.read_text())
    payload["schema"] = files.LEGACY_SCHEMA
    del payload["state"]["data_setup"]
    payload["setup_sha256"] = hash_object({k: v for k, v in payload.items() if k != "setup_sha256"})
    path.write_text(json.dumps(payload))
    loaded, warnings = files.read_setup(path, before, window.algorithm_tab.parameter_panel.specs, timing)
    apply_state(window, loaded)
    assert capture_state(window)["data_setup"] == before["data_setup"]
    assert any("Data setup was not included" in warning for warning in warnings)


def test_data_edit_during_import_aborts(shared_window, tmp_path, qtbot, monkeypatch):
    window, _, _ = shared_window
    before = prepared(window)
    path = files.save_setup(before, tmp_path / "draft", timing)
    errors = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: errors.append(args[-1]))
    actions = window.processing_setup_actions
    actions.start(path, loading=True)
    model = window.project_tab.trial_model
    model.setData(model.index(0, 0), Qt.CheckState.Unchecked, Qt.ItemDataRole.CheckStateRole)
    qtbot.waitUntil(lambda: actions.worker is None, timeout=30000)
    assert len(errors) == 1 and "changed during verification" in errors[0]
    assert "E1_1" not in model.included_trial_ids()


def test_apply_failure_restores_data_drafts_and_acceptance(shared_window, monkeypatch):
    from cervical_imu_lab.ui import processing_setup as ui
    window, _, _ = shared_window
    prepared(window)
    all_series_drafts(window)
    window._sync_calibration_scope(restoring=True)
    before = capture_state(window)
    reviews = window.calibration_tab.capture_reviews()
    imported = deepcopy(before)
    imported["data_setup"]["selected_trials"] = []
    original = ui.restore_data_setup
    count = 0
    def fail_once(window, data):
        nonlocal count
        original(window, data)
        count += 1
        if count == 1:
            raise ValueError("simulated apply failure")
    monkeypatch.setattr(ui, "restore_data_setup", fail_once)
    with pytest.raises(ValueError, match="simulated apply failure"):
        ui.apply_state(window, imported)
    assert capture_state(window) == before
    # Order is not meaningful, but all original evidence must survive rollback.
    actual = window.calibration_tab.capture_reviews()
    assert sorted(actual["reviews"], key=lambda r: str(r["scope"])) == sorted(
        reviews["reviews"], key=lambda r: str(r["scope"]))
