"""Video setup identity, navigation, display-only selection, and shared exports."""

import json
from copy import deepcopy
from dataclasses import replace
from types import MappingProxyType

import numpy as np
import pytest
from PySide6.QtWidgets import QFileDialog, QGroupBox, QMessageBox, QPushButton
from test_shared_video_measurement_invariants import dataset_fixture, tracked_evidence
from test_shared_video_workbench_integration import shared_window as _shared_window
from test_video_processing_handoff import mapped_tab as _mapped_tab

from cervical_imu_lab.services.processing_geometry import capture_geometry
from cervical_imu_lab.services.shared_video_export import export_shared_video
from cervical_imu_lab.services.shared_video_registry import SharedVideoRegistry, identity
from cervical_imu_lab.ui.video_setup import load_video_setup, save_video_setup, video_setup_path
from cervical_imu_lab.video.measurement_dataset import json_safe
from cervical_imu_lab.video.trial_alignment import capture_alignment, timeline_identity

mapped_tab = _mapped_tab
shared_window = _shared_window


@pytest.mark.parametrize("entered, expected", [
    ("E1_holder_annotation.json", "E1_holder_annotation.videosetup.json"),
    ("mapping", "mapping.videosetup.json"),
    ("mapping.videosetup", "mapping.videosetup.json"),
    ("mapping.videosetup.json", "mapping.videosetup.json"),
    ("mapping.JSON", "mapping.videosetup.json"),
    ("mapping.VIDEOSETUP.JSON", "mapping.VIDEOSETUP.JSON"),
])
def test_video_setup_suffix(tmp_path, entered, expected):
    assert video_setup_path(tmp_path / entered) == tmp_path / expected


def test_setup_save_dialog_suggests_and_writes_dedicated_suffix(mapped_tab, tmp_path, monkeypatch):
    tab = mapped_tab
    entered = tmp_path / "mapping.json"
    entered.write_text("Existing legacy annotation; keep unchanged")
    calls = []

    def choose(*args):
        calls.append(args)
        return str(entered), "Video setup (*.videosetup.json)"

    monkeypatch.setattr(QFileDialog, "getSaveFileName", choose)
    tab.save_session_button.click()
    assert calls[0][2].endswith("Video_3D_all_series.videosetup.json")
    assert entered.read_text() == "Existing legacy annotation; keep unchanged"
    assert json.loads((tmp_path / "mapping.videosetup.json").read_text())["schema"] == (
        "cervical_imu_lab.video_setup_collection.v2")


def test_setup_normalized_existing_destination_requires_confirmation(mapped_tab, tmp_path, monkeypatch):
    tab = mapped_tab
    destination = tmp_path / "mapping.videosetup.json"
    destination.write_text("Existing setup; keep unchanged")
    monkeypatch.setattr(QFileDialog, "getSaveFileName",
                        lambda *_args: (str(tmp_path / "mapping.json"), ""))
    questions = []

    def decline(*args):
        questions.append(args)
        return QMessageBox.StandardButton.No

    monkeypatch.setattr(QMessageBox, "question", decline)
    tab.save_session_button.click()
    assert len(questions) == 1
    assert destination.read_text() == "Existing setup; keep unchanged"


def configure_clock(tab, *, start=0.):
    if tab.trial_combo.findData("E1_1") < 0:
        tab.trial_combo.addItem("E1_1", "E1_1")
    tab.trial_combo.setCurrentIndex(tab.trial_combo.findData("E1_1"))
    tab.use_current_reference_frame()
    video = {"path": str(tab.video_path), "sha256": tab._video_sha256,
             "timeline": timeline_identity(tab._timestamps)}
    records = {"E1_1": capture_alignment("E1_1", [0., .1, .2], "a" * 64, start, video)}
    tab.shared_alignment_provider = lambda trial, _video: records.get(trial)
    tab.shared_alignment_restorer = lambda record: records.update({record["trial_id"]: record})
    return records


def test_video_setup_card_order_and_hidden_legacy_alignment(mapped_tab):
    tab = mapped_tab
    tab.set_shared_video_registry(SharedVideoRegistry())
    session = tab.save_session_button.parentWidget()
    layout = session.parentWidget().layout()
    cards = [layout.itemAt(index).widget() for index in range(layout.count())
             if isinstance(layout.itemAt(index).widget(), QGroupBox)]
    assert [card.title() for card in cards] == [
        "Video preparation",
        "Holder geometry",
        "Holders edges mapping",
        "Tracking input",
        "Tracking backend",
        "A/B Comparison",
        "Session",
    ]
    assert not any(card.title() == "Shared trial alignment" for card in tab.findChildren(QGroupBox))
    assert tab._legacy_alignment_controls.isHidden()
    assert layout.indexOf(tab._legacy_alignment_controls) == -1
    assert tab.sync_status.parentWidget() is tab._legacy_alignment_controls
    assert tab.sync_offset_s.parentWidget() is tab._legacy_alignment_controls
    assert tab.imu_estimator_selector.parentWidget() is not tab._legacy_alignment_controls


def test_video_session_block_and_header_placement(shared_window, qtbot, tmp_path):
    window, _run, _ = shared_window
    tab = window.video_tracking_tab
    group = tab.save_session_button.parentWidget()
    assert group.title() == "Session"
    assert [button.text() for button in group.findChildren(QPushButton) if not button.isHidden()] == [
        "Save session…", "Load session…"]
    header = tab.analysis_section.header_layout
    toggle_index = header.indexOf(tab.analysis_section.toggle_button)
    assert header.indexOf(tab.imu_estimator_selector) == toggle_index - 1
    assert header.indexOf(tab.analysis_section.title_label) < header.indexOf(tab.imu_estimator_selector)
    assert tab.shared_plots.message.parentWidget() is tab.shared_plots
    assert not tab.imu_estimator_selector.isHidden()
    window.resize(1536, 900)
    window.tabs.setCurrentWidget(window._workspace_widgets["video"])
    window.show()
    qtbot.wait(60)
    assert tab.analysis_section.grab().save(str(tmp_path / "video-session-layout.png"))
    assert tab.imu_estimator_selector.geometry().right() < tab.analysis_section.toggle_button.x(), (
        tab.analysis_section.size(), tab.isVisible(), window.tabs.currentIndex(),
        tab.analysis_section.header_layout.minimumSize(), tab.imu_estimator_selector.parentWidget())
    # Test the card's wide layout independently of offscreen window-manager constraints.
    tab.analysis_section.setParent(None)
    qtbot.addWidget(tab.analysis_section)
    tab.analysis_section.resize(1100, 500)
    tab.analysis_section.show()
    qtbot.wait(60)
    assert tab.analysis_section.grab().save(str(tmp_path / "video-session-layout-wide.png"))
    assert tab.analysis_section.title_label.text() == "Tracking Analysis"


def test_setup_roundtrip_restores_matching_timing_not_geometry_selection(mapped_tab, tmp_path):
    tab = mapped_tab
    records = configure_clock(tab)
    frozen = deepcopy(records["E1_1"])
    expected = capture_geometry(tab.video_geometry_provider())
    tab.show_labels.setChecked(False)
    tab.loop_checkbox.setChecked(False)
    path = save_video_setup(tab, tmp_path / "setup.videosetup.json")
    saved = json.loads(path.read_text())
    assert "not a full experiment" in saved["file_kind"]
    assert "paired_ab" not in saved["state"]
    assert "temporal" not in saved["state"]["video_selection"]
    records["E1_1"] = capture_alignment("E1_1", [0., .1, .2], "a" * 64, .1, frozen["video_source"])
    tab.show_frame(9)
    tab.show_labels.setChecked(True)
    tab.loop_checkbox.setChecked(True)
    outcome = load_video_setup(tab, path)
    assert outcome["timing_restored"]
    assert records["E1_1"] == frozen
    assert capture_geometry(tab.video_geometry_provider()) == expected
    assert tab.adapter.centers is None  # No Apply action and no implicit geometry selection.
    assert not tab._play_timer.isActive()
    assert not tab.show_labels.isChecked()
    assert not tab.loop_checkbox.isChecked()


def test_setup_save_button_preserves_nested_frozen_tracking_provenance(mapped_tab, tmp_path, monkeypatch):
    tab = mapped_tab
    configure_clock(tab)
    result = replace(
        tracked_evidence(), backend_id=tab.backend_combo.currentData()["id"],
        metadata={"runtime": {"backend": "test-runtime", "checkpoint": {
            "sha256": "c" * 64, "input_size": np.array([256, 256]),
            "details": {"visibility_threshold": .5},
        }}},
    )
    tab._tracking_result = result
    assert isinstance(result.metadata["runtime"]["checkpoint"], MappingProxyType)
    # Include both a reviewed correction and an unreviewed draft: saving must not
    # silently promote, drop, or mutate either kind of investigator annotation.
    lower, upper = tab._reference_holder_edges()["S1"]
    for frame, reviewed in ((6, True), (9, False)):
        tab._corrections[frame] = {"S1": {
            "lower_xy": lower.tolist(), "upper_xy": upper.tolist(), "visible": True,
            "source": "investigator_reviewed_keyframe" if reviewed else "investigator_manual_keyframe_draft",
            "reviewed_keyframe": reviewed,
        }}
    before = json_safe(tab.session_payload())
    path = tmp_path / "mapping.videosetup.json"
    errors = []
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_a, **_kw: (str(path), ""))
    monkeypatch.setattr(QMessageBox, "critical", lambda *args: errors.append(args[-1]))
    tab.save_session_button.click()
    assert not errors, errors
    saved = json.loads(path.read_text())["sources"][tab._video_sha256]
    expected_backend = dict(before["tracking_backend_identity"])
    expected_backend.pop("saved_result_runtime", None)
    assert saved["state"]["tracking_backend_identity"] == expected_backend
    assert saved["state"]["manual_corrections"] == before["manual_corrections"]
    assert saved["state"]["reference_frame_index"] == before["reference_frame_index"]
    assert json_safe(tab.session_payload()) == before
    assert tab._tracking_result is result
    assert isinstance(result.metadata["runtime"]["checkpoint"], MappingProxyType)
    assert load_video_setup(tab, path)["timing_restored"]
    assert tab._corrections[6]["S1"]["reviewed_keyframe"]
    assert not tab._corrections[9]["S1"]["reviewed_keyframe"]
    assert tab._tracking_result is result


def test_setup_timing_restores_through_real_processing_control(mapped_tab, qtbot, tmp_path):
    from cervical_imu_lab.services import PlaybackClock
    from cervical_imu_lab.ui.tabs import VideoContextPanel

    tab = mapped_tab
    configure_clock(tab)
    panel = VideoContextPanel(PlaybackClock(), tmp_path)
    qtbot.addWidget(panel)
    panel.bind_trial_timing(lambda _trial: {"native_time_s": np.array([0., .1, .2]),
                                          "source_sha256": "a" * 64})
    panel.set_trial("E1_1")
    panel.load_video(tab.video_path)
    panel.segment_start.setValue(0.)
    tab.shared_alignment_provider = panel.alignment_for_trial
    tab.shared_alignment_restorer = panel.restore_trial_alignment
    path = save_video_setup(tab, tmp_path / "processing-timing.videosetup.json")
    panel.segment_start.setValue(.1)
    assert load_video_setup(tab, path)["timing_restored"]
    assert panel.segment_start.value() == 0.
    assert tab._draft_trial_alignment()["segment_start_s"] == 0.
    panel._player.stop()


def test_legacy_video_annotation_setup_still_loads(mapped_tab, tmp_path):
    tab = mapped_tab
    configure_clock(tab)
    path = tab.save_session(tmp_path / "legacy-annotation.json")
    assert load_video_setup(tab, path)["timing_restored"]
    assert tab.adapter.centers is None


def test_setup_rejects_another_video_before_applying_coordinates(mapped_tab, tmp_path):
    tab = mapped_tab
    configure_clock(tab)
    path = save_video_setup(tab, tmp_path / "wrong-video.videosetup.json")
    payload = json.loads(path.read_text())
    payload["video_identity"]["sha256"] = payload["state"]["source_video_sha256"] = "b" * 64
    payload["setup_sha256"] = identity({k: v for k, v in payload.items() if k != "setup_sha256"})
    path.write_text(json.dumps(payload))
    before = capture_geometry(tab.video_geometry_provider())
    with pytest.raises(ValueError, match="different video"):
        load_video_setup(tab, path)
    assert capture_geometry(tab.video_geometry_provider()) == before


def test_setup_other_trial_requires_review_without_importing_timing(mapped_tab, tmp_path):
    tab = mapped_tab
    records = configure_clock(tab)
    path = save_video_setup(tab, tmp_path / "other-trial.videosetup.json")
    records["E1_2"] = capture_alignment("E1_2", [0., .1, .2], "c" * 64, .2,
                                        records["E1_1"]["video_source"])
    tab.trial_combo.addItem("E1_2", "E1_2")
    tab.trial_combo.setCurrentIndex(tab.trial_combo.findData("E1_2"))
    before = deepcopy(records)
    result = load_video_setup(tab, path)
    assert not result["timing_restored"]
    assert "another trial" in result["reason"]
    assert records == before
    assert tab.alignment_badge.text() == "Not Aligned"
    # Preparation mapping is video-owned, independent of trial timing review.
    assert tab.video_geometry_provider().describe()["reference_role"] == "tracking_initialization_mapping"


def test_setup_rejects_changed_imu_identity_for_timing(mapped_tab, tmp_path):
    tab = mapped_tab
    records = configure_clock(tab)
    path = save_video_setup(tab, tmp_path / "imu-changed.videosetup.json")
    records["E1_1"] = capture_alignment("E1_1", [0., .1, .2], "c" * 64, .1,
                                        records["E1_1"]["video_source"])
    before = deepcopy(records)
    result = load_video_setup(tab, path)
    assert not result["timing_restored"]
    assert records == before
    assert tab.alignment_badge.text() == "Not Aligned"


def test_valid_mapping_is_shared_without_apply_or_tracked_motion(mapped_tab, qtbot):
    tab = mapped_tab
    configure_clock(tab)
    registry = SharedVideoRegistry()
    tab.set_shared_video_registry(registry)
    tab.show_frame(9)
    tab._publish_video_mapping()
    assert len(registry.geometry_mappings) == 1
    assert not registry.datasets  # Single-frame initial geometry is not a tracked dataset.
    assert tab.adapter.centers is None
    saved = registry.to_dict()
    cold = SharedVideoRegistry()
    cold.restore(saved)
    assert cold.to_dict() == saved


def test_estimator_selection_only_filters_plots_never_recalculates(shared_window, monkeypatch):
    window, run, _ = shared_window
    tab = window.video_tracking_tab
    tab._imu_branches = {"causal_vqf": run, "offline_vqf": run}
    tab.imu_estimator_selector.add_check_item("OfflineVQF", "offline_vqf", checked=True)
    tab._refresh_comparison()
    before = deepcopy(window.shared_video_registry.to_dict())
    records = deepcopy(tab._shared_comparison_records)
    assert len(records) == 2
    monkeypatch.setattr(window.shared_video_registry, "compare",
                        lambda *_a, **_kw: pytest.fail("Visibility calculated comparisons"))
    tab.imu_estimator_selector._toggle_item(tab.imu_estimator_selector.model().index(1, 0))
    assert tab._shared_comparison_records == records
    assert window.shared_video_registry.to_dict() == before
    assert tab.shared_plots.records == records
    assert len(tab.shared_plots._visible_records()) == 1
    assert len(tab.shared_plots._series[3]) == 8  # Confidence is dataset-owned.
    assert all("OfflineVQF" not in series.name for series in tab.shared_plots._series[1])


def test_shared_export_preserves_original_samples_and_missingness(tmp_path):
    dataset = dataset_fixture(missing=True)
    target = export_shared_video(dataset, [], tmp_path)
    payload = json.loads((target / "shared_video_measurements.json").read_text())
    assert payload["dataset"] == dataset
    with np.load(target / "holder_tracking.npz", allow_pickle=False) as arrays:
        np.testing.assert_array_equal(arrays["valid"], dataset["tracking"]["valid"])
        np.testing.assert_allclose(arrays["timestamps_s"], dataset["tracking"]["timestamps_s"])
        assert all(arrays[key].dtype.kind != "O" for key in arrays.files)
    assert len((target / "holder_tracking.csv").read_text().splitlines()) == 41
