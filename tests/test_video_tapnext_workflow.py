"""Reviewed TAPNext workflow contracts without CUDA or external checkpoints."""

from __future__ import annotations

import hashlib
import json
from dataclasses import fields, replace
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest
from test_video_prepared_tracking import _Reader, _result
from test_video_workbench import _matched_tracking_tab, _synthetic_video

from cervical_imu_lab.services import DemoWorkbenchAdapter
from cervical_imu_lab.ui.video_workbench import VideoTrackingWorkbench, _TrackingWorker
from cervical_imu_lab.video.models import HolderEdge, HolderGeometryProfile
from cervical_imu_lab.video.prepared_tracking import PreparedTrackingReader, map_tracking_result_to_upright
from cervical_imu_lab.video.preprocessing import PreprocessingConfig, PreprocessingProfile


def _select_backend(tab: VideoTrackingWorkbench, backend_id: str) -> None:
    index = next(
        index for index in range(tab.backend_combo.count())
        if (tab.backend_combo.itemData(index) or {}).get("id") == backend_id
    )
    # Runtime availability is independent of this UI contract. No model is run.
    info = dict(tab.backend_combo.itemData(index))
    info["available"] = True
    tab.backend_combo.setItemData(index, info)
    tab.backend_combo.setCurrentIndex(index)


@pytest.fixture
def tapnext_tab(qtbot, tmp_path):
    tab, edges, _trial = _matched_tracking_tab(qtbot, tmp_path)
    original_tracking = tab.tracking_result
    _select_backend(tab, "tapnext")
    tab._tracking_result = replace(original_tracking, backend_id="tapnext")
    tab.show_frame(6)
    yield tab, edges
    tab.shutdown()


def test_tapnext_later_edit_requires_explicit_review_and_preserves_reference(tapnext_tab):
    tab, edges = tapnext_tab
    original_edges = tuple(tab._initial_tracking_edges())
    original_bounds = (tab.start_frame_spin.value(), tab.stop_frame_spin.value())
    assert tab._reviewed_keyframes_selected()
    assert not tab._reviewed_klt_selected()
    assert tab.add_keyframe_button.isEnabled()
    assert not tab.patch_feature_spin.isEnabled()
    assert not tab.use_temporal_smoothing_checkbox.isEnabled()

    lower, upper = edges["S3"]
    tab.canvas.set_edge("S3", lower + (7.0, 1.0), upper + (7.0, 1.0))

    assert tab.annotation_frame_index == 0
    assert (tab.start_frame_spin.value(), tab.stop_frame_spin.value()) == original_bounds
    entry = tab._corrections[6]["S3"]
    assert entry["source"] == "investigator_manual_keyframe_draft"
    assert entry["reviewed_keyframe"] is False
    assert 6 not in tab._reviewed_tracking_keyframes()
    assert not tab.track_button.isEnabled()
    for original, current in zip(original_edges, tab._initial_tracking_edges(), strict=True):
        np.testing.assert_array_equal(original.endpoints_xy, current.endpoints_xy)

    tab.add_keyframe_button.click()
    assert entry["source"] == "investigator_reviewed_keyframe"
    assert entry["reviewed_keyframe"] is True
    reviewed = tab._reviewed_tracking_keyframes()[6]
    assert tuple(edge.sensor_id for edge in reviewed) == ("S3",)
    np.testing.assert_array_equal(reviewed[0].endpoints_xy, (lower + (7, 1), upper + (7, 1)))
    assert tab.track_button.isEnabled()
    assert tab.remove_keyframe_button.isEnabled()
    tab.remove_keyframe_button.click()
    assert 6 not in tab._reviewed_tracking_keyframes()
    assert tab.annotation_frame_index == 0


def test_tapnext_review_never_promotes_automatic_overlay(tapnext_tab):
    tab, edges = tapnext_tab
    lower, upper = edges["S1"]
    tab.canvas.set_edge("S1", lower + (8, 0), upper + (8, 0))
    tab._corrections[6]["S2"] = {
        "lower_xy": [120.0, 60.0], "upper_xy": [120.0, 45.0],
        "visible": True, "source": "tracker_prediction", "reviewed_keyframe": False,
    }
    tab._store_reviewed_keyframe()
    assert tuple(edge.sensor_id for edge in tab._reviewed_tracking_keyframes()[6]) == ("S1",)
    assert tab._corrections[6]["S2"]["source"] == "tracker_prediction"
    assert tab._corrections[6]["S2"]["reviewed_keyframe"] is False


def test_tapnext_plus_plus_multiple_reviewed_frames_enter_one_retrack(tapnext_tab, monkeypatch):
    tab, edges = tapnext_tab
    seed = tuple(tab._initial_tracking_edges())
    for frame, sensor, offset in ((6, "S1", (7, 0)), (9, "S3", (9, 1))):
        tab.show_frame(frame)
        lower, upper = edges[sensor]
        tab.canvas.set_edge(sensor, lower + offset, upper + offset)
        tab.add_keyframe_button.click()
    reviewed = tab._reviewed_tracking_keyframes()
    assert tuple(reviewed) == (6, 9)
    assert reviewed[6][0].sensor_id == "S1"
    assert reviewed[9][0].sensor_id == "S3"
    assert tab.annotation_frame_index == 0
    for original, current in zip(seed, tab._initial_tracking_edges(), strict=True):
        np.testing.assert_array_equal(original.endpoints_xy, current.endpoints_xy)
    jobs = []
    monkeypatch.setattr(tab._pool, "start", jobs.append)
    assert tab.track_button.isEnabled()
    tab.track_button.click()
    assert len(jobs) == 1
    worker = jobs[0]
    assert worker.backend_id == "tapnext"  # The UI's TAPNext++ backend.
    assert tuple(worker.reviewed_keyframes) == (6, 9)
    assert (worker.start_frame, worker.stop_frame) == (0, 12)
    # No GPU job is launched by this UI dispatch regression.
    tab._tracking_finished()


def test_tapnext_pending_edit_elsewhere_explains_block_and_review_unblocks(tapnext_tab, monkeypatch):
    tab, edges = tapnext_tab
    lower, upper = edges["S2"]
    tab.canvas.set_edge("S2", lower + (7, 0), upper + (7, 0))
    # Leave frame 6 as a draft, then review a different frame: the reported bug.
    tab.show_frame(9)
    tab.canvas.set_edge("S2", lower + (9, 0), upper + (9, 0))
    tab.add_keyframe_button.click()
    jobs = []
    monkeypatch.setattr(tab._pool, "start", jobs.append)
    assert not tab.track_button.isEnabled()
    assert not tab.tracking_block_reason.isHidden()
    assert "Unreviewed edits at frame(s) 6" in tab.tracking_block_reason.text()
    tab.track_button.click()
    assert jobs == []
    tab.show_frame(6)
    tab.add_keyframe_button.click()
    assert tab.track_button.isEnabled()
    assert tab.tracking_block_reason.isHidden()
    tab.track_button.click()
    assert len(jobs) == 1
    assert tuple(jobs[0].reviewed_keyframes) == (6, 9)
    tab._tracking_finished()


def test_tapnext_launch_exception_is_shown_not_silently_lost(tapnext_tab, monkeypatch):
    tab, _edges = tapnext_tab

    def fail():
        raise ValueError("test preparation failure")

    monkeypatch.setattr(tab, "_tracking_config_for_prepared_input", fail)
    tab.track_button.click()
    assert tab._active_worker is None
    assert "Tracking failed: test preparation failure" in tab.tracking_status.text()
    assert "ValueError" in tab.tracking_status.toolTip()


def test_tapnext_editing_a_reviewed_anchor_requires_a_new_explicit_review(tapnext_tab):
    tab, edges = tapnext_tab
    lower, upper = edges["S1"]
    tab.canvas.set_edge("S1", lower + (8, 0), upper + (8, 0))
    tab._store_reviewed_keyframe()
    assert tab.track_button.isEnabled()
    tab.canvas.set_edge("S1", lower + (9, 0), upper + (9, 0))
    assert not tab._corrections[6]["S1"]["reviewed_keyframe"]
    assert not tab.track_button.isEnabled()
    assert 6 not in tab._reviewed_tracking_keyframes()
    tab._store_reviewed_keyframe()
    assert tab.track_button.isEnabled()
    np.testing.assert_array_equal(
        tab._reviewed_tracking_keyframes()[6][0].endpoints_xy,
        (lower + (9, 0), upper + (9, 0)),
    )


def test_tapnext_reviewed_correction_automatically_uses_offline_execution(tapnext_tab):
    tab, edges = tapnext_tab
    lower, upper = edges["S1"]
    tab.canvas.set_edge("S1", lower + (8, 0), upper + (8, 0))
    tab._store_reviewed_keyframe()
    assert tab.track_button.isEnabled()
    assert not hasattr(tab, "processing_mode_combo")
    assert tab._preprocessing_config().mode.value == "offline_full_sequence"
    assert "reviewed correction passes" in tab.processing_mode_status.text()
    assert tab.track_button.isEnabled()


@pytest.mark.parametrize("backend_id", ("tapir", "cotracker3", "spatialtrackerv2"))
def test_other_neural_backends_do_not_offer_reviewed_keyframes(tapnext_tab, backend_id):
    tab, _edges = tapnext_tab
    _select_backend(tab, backend_id)
    assert not tab._reviewed_keyframes_selected()
    assert not tab.add_keyframe_button.isEnabled()
    assert not tab.remove_keyframe_button.isEnabled()


def test_tapnext_session_preserves_original_mapping_and_reviewed_corrections(
    tapnext_tab, qtbot, tmp_path: Path,
):
    tab, edges = tapnext_tab
    lower, upper = edges["S3"]
    tab.canvas.set_edge("S3", lower + (9, 0), upper + (9, 0))
    tab._store_reviewed_keyframe()
    saved = tab.save_session(tmp_path / "tapnext-reviewed.json")
    restored = VideoTrackingWorkbench(tmp_path, DemoWorkbenchAdapter())
    qtbot.addWidget(restored)
    try:
        restored.load_session(saved)
        assert restored.annotation_frame_index == 0
        assert (restored.start_frame_spin.value(), restored.stop_frame_spin.value()) == (0, 12)
        assert (restored.backend_combo.currentData() or {})["id"] == "tapnext"
        assert "TAPNext++ runs" in restored.backend_note.text()
        for edge in restored._initial_tracking_edges():
            np.testing.assert_array_equal(edge.endpoints_xy, edges[edge.sensor_id])
        reviewed = restored._reviewed_tracking_keyframes()[6]
        assert tuple(edge.sensor_id for edge in reviewed) == ("S3",)
        np.testing.assert_array_equal(reviewed[0].endpoints_xy, (lower + (9, 0), upper + (9, 0)))
        assert restored._corrections[6]["S3"]["source"] == "investigator_reviewed_keyframe"
    finally:
        restored.shutdown()


def test_tapnext_baseline_selector_changes_display_without_overwriting_corrected_result(tapnext_tab):
    from cervical_imu_lab.video.backends.tapnext_corrections import BASELINE_FIELDS

    tab, _edges = tapnext_tab
    baseline = tab.tracking_result
    endpoints = baseline.endpoints_xy.copy()
    centers = baseline.centers_xy.copy()
    endpoints[6, 0] += (12.0, 0.0)
    centers[6, 0] += (12.0, 0.0)
    corrected = replace(
        baseline,
        endpoints_xy=endpoints,
        centers_xy=centers,
        metadata=dict(
            baseline.metadata,
            tapnext_baseline_result={name: getattr(baseline, name) for name in BASELINE_FIELDS},
            tapnext_representation="corrected",
        ),
    )
    tab._tracking_result = corrected
    tab._update_action_state()
    tab.show_frame(6)
    assert tab.tapnext_representation_combo.isEnabled()
    assert tab.tapnext_representation_combo.currentData() == "corrected"
    np.testing.assert_array_equal(tab.canvas.annotation_edges()["S1"], endpoints[6, 0])

    tab.tapnext_representation_combo.setCurrentIndex(
        tab.tapnext_representation_combo.findData("baseline")
    )
    assert tab._tapnext_baseline_selected()
    assert tab._video_representation_id() == "tapnext_baseline"
    np.testing.assert_array_equal(
        tab.canvas.annotation_edges()["S1"], baseline.endpoints_xy[6, 0]
    )
    assert not tab.add_keyframe_button.isEnabled()
    assert not tab.track_button.isEnabled()
    assert not tab.export_video_button.isEnabled()
    assert not tab.reference_frame_button.isEnabled()
    assert not tab.snap_edge_button.isEnabled()
    assert not tab.clear_annotations_button.isEnabled()
    before_corrections = dict(tab._corrections)
    tab.use_current_reference_frame()
    tab._edge_edited("S1", (99, 99), (99, 89))
    tab._store_reviewed_keyframe()
    assert tab.annotation_frame_index == 0
    assert tab._corrections == before_corrections
    assert tab.tracking_result is corrected
    np.testing.assert_array_equal(tab.tracking_result.endpoints_xy, endpoints)

    tab.tapnext_representation_combo.setCurrentIndex(
        tab.tapnext_representation_combo.findData("corrected")
    )
    assert not tab._tapnext_baseline_selected()
    assert tab._analysis_tracking_result() is corrected
    np.testing.assert_array_equal(tab.canvas.annotation_edges()["S1"], endpoints[6, 0])


def test_tapnext_manual_overlay_survives_seeking_but_never_changes_baseline_or_model_result(tapnext_tab):
    from cervical_imu_lab.video.backends.tapnext_corrections import BASELINE_FIELDS

    tab, _edges = tapnext_tab
    model_result = tab.tracking_result
    tab._tracking_result = replace(
        model_result,
        metadata=dict(
            model_result.metadata,
            tapnext_baseline_result={name: getattr(model_result, name) for name in BASELINE_FIELDS},
            tapnext_representation="corrected",
        ),
    )
    pending_result = tab.tracking_result
    unchanged_endpoints = pending_result.endpoints_xy.copy()
    edited_edge = unchanged_endpoints[6, 0] + (12.0, 2.0)
    tab.canvas.set_edge("S1", *edited_edge)
    assert not tab._corrections[6]["S1"]["reviewed_keyframe"]
    tab.show_frame(4)
    tab.show_frame(6)
    np.testing.assert_array_equal(tab.canvas.annotation_edges()["S1"], edited_edge)
    tab._store_reviewed_keyframe()
    tab.show_frame(4)
    tab.show_frame(6)
    np.testing.assert_array_equal(tab.canvas.annotation_edges()["S1"], edited_edge)

    tab.tapnext_representation_combo.setCurrentIndex(
        tab.tapnext_representation_combo.findData("baseline")
    )
    np.testing.assert_array_equal(tab.canvas.annotation_edges()["S1"], unchanged_endpoints[6, 0])
    tab.tapnext_representation_combo.setCurrentIndex(
        tab.tapnext_representation_combo.findData("corrected")
    )
    np.testing.assert_array_equal(tab.canvas.annotation_edges()["S1"], edited_edge)
    assert tab.tracking_result is pending_result
    np.testing.assert_array_equal(tab.tracking_result.endpoints_xy, unchanged_endpoints)


def test_tapnext_export_never_labels_training_corrections_as_held_out(
    tapnext_tab, monkeypatch, tmp_path,
):
    from cervical_imu_lab.video.backends.tapnext_corrections import BASELINE_FIELDS

    tab, edges = tapnext_tab
    lower, upper = edges["S1"]
    tab.canvas.set_edge("S1", lower + (8, 0), upper + (8, 0))
    tab._store_reviewed_keyframe()
    result = tab.tracking_result
    previous_revision = replace(result, metadata=dict(result.metadata, accepted_revision="previous"))
    tab._tapnext_result_revisions = [previous_revision]
    tab._tracking_result = replace(
        result,
        metadata=dict(
            result.metadata,
            tapnext_baseline_result={name: getattr(result, name) for name in BASELINE_FIELDS},
            tapnext_representation="corrected",
            tapnext_corrections={"anchors": [{"frame_index": 6, "holder_index": 0}]},
        ),
    )
    calls = []

    def record_export(*args, **kwargs):
        calls.append(kwargs)
        raise RuntimeError("Stop after capturing the scientific export contract")

    monkeypatch.setattr("cervical_imu_lab.video.persistence.export_tracking_results", record_export)
    monkeypatch.setattr(
        "cervical_imu_lab.ui.video_workbench.QFileDialog.getExistingDirectory",
        lambda *_args: str(tmp_path / "captured-export"),
    )
    monkeypatch.setattr("cervical_imu_lab.ui.video_workbench.QMessageBox.critical", lambda *_args: None)
    tab._choose_export()
    assert len(calls) == 1
    assert calls[0]["reviewed_edges"][6]["S1"]["reviewed_keyframe"] is True
    assert calls[0]["tapnext_previous_revisions"] == (previous_revision,)
    assert calls[0]["reviewed_comparison_role"] == (
        "manual_review_disagreement_not_independent_if_used_for_tracking"
    )


def test_tapnext_rejects_segment_splicing_that_would_misalign_baseline_evidence(tapnext_tab):
    tab, _edges = tapnext_tab
    previous = tab.tracking_result
    row = 6
    segment = replace(
        previous,
        **{
            field.name: value[row:]
            for field in fields(previous)
            if isinstance(value := getattr(previous, field.name), np.ndarray)
            and value.shape[0] == previous.frame_indices.size
        },
    )
    tab.use_current_reference_frame()
    assert tab.annotation_frame_index == row
    tab._active_worker = SimpleNamespace(
        path=tab.video_path, start_frame=row, profile=segment.profile, backend_id="tapnext",
    )
    try:
        tab._install_tracking_result(segment)
        assert tab.tracking_result is previous
        assert not tab._tapnext_result_revisions
        assert "cannot be segment-spliced" in tab.tracking_status.text()
    finally:
        tab._active_worker = None


def test_tapnext_archives_previous_backend_result_even_after_another_backend_was_active(
    tapnext_tab,
):
    tab, _edges = tapnext_tab
    previous_tapnext = tab.tracking_result
    tab._tracking_results_by_backend["tapnext"] = previous_tapnext
    tab._tracking_result = replace(previous_tapnext, backend_id="tapir")
    new_tapnext = replace(previous_tapnext, metadata=dict(previous_tapnext.metadata, revision="new"))
    tab._active_worker = SimpleNamespace(
        path=tab.video_path, start_frame=0, profile=new_tapnext.profile, backend_id="tapnext",
        geometry_assisted_tracking=None, offline_multipass_result=None,
    )
    try:
        tab._install_tracking_result(new_tapnext)
        assert tab.tracking_result is new_tapnext
        assert len(tab._tapnext_result_revisions) == 1
        assert tab._tapnext_result_revisions[0] is previous_tapnext
    finally:
        tab._active_worker = None


@pytest.mark.parametrize("backend_id", ("tapnext", "tapir", "cotracker3"))
@pytest.mark.parametrize("with_reviews", (False, True))
def test_neural_worker_passes_prepared_reviewed_edges_only_to_tapnext(
    qtbot, monkeypatch, tmp_path: Path, backend_id: str, with_reviews,
):
    source = _Reader()
    source.assert_source_unchanged = lambda **_kwargs: None
    source.close = lambda: None
    monkeypatch.setattr("cervical_imu_lab.video.io.VideoReader", lambda _path: source)
    config = PreprocessingConfig.preset(
        PreprocessingProfile.LEARNED_RGB_IDENTITY,
        roi_upright_xywh=(2, 1, 10, 8), output_size_wh=(20, 16),
    )
    initial = HolderEdge("S1", (4.0, 3.0), (4.0, 7.0), frame_index=0)
    reviewed = HolderEdge("S1", (5.0, 3.0), (5.0, 7.0), frame_index=1)
    profile = HolderGeometryProfile("holder", 10.0, sensor_ids=("S1",))
    calls = []

    class RecordingTracker:
        def track(self, frames, edges, profile, **kwargs):
            calls.append((tuple(frames), edges, kwargs))
            endpoints = np.repeat(np.asarray(edges[0].endpoints_xy)[None, None], 2, axis=0)
            return replace(_result(profile, endpoints), backend_id=backend_id)

    monkeypatch.setattr(
        "cervical_imu_lab.video.backends.registry.get_backend",
        lambda *_args, **_kwargs: RecordingTracker(),
    )
    worker = _TrackingWorker(
        path=tmp_path / "immutable.MOV", edges=(initial,), profile=profile,
        backend_id=backend_id, start_frame=0, stop_frame=1, cancel_event=Event(),
        reviewed_keyframes={1: (reviewed,)} if with_reviews else {}, preprocessing_config=config,
        use_prepared_cache=False, processing_mode="native",
    )
    results, failures = [], []
    worker.signals.result.connect(results.append)
    worker.signals.failed.connect(lambda message, trace: failures.append((message, trace)))
    worker.run()
    if with_reviews and backend_id != "tapnext":
        assert not results and not calls
        assert len(failures) == 1
        assert "cannot use later reviewed frames" in failures[0][0]
        return
    assert not failures, failures
    assert len(results) == len(calls) == 1
    frames, prepared_edges, kwargs = calls[0]
    assert [frame.index for frame in frames] == [0, 1]
    # Resize follows the pixel-centre convention, not an origin-only scale.
    np.testing.assert_allclose(prepared_edges[0].endpoints_xy, ((4.5, 4.5), (4.5, 12.5)))
    if backend_id == "tapnext" and with_reviews:
        passed = kwargs["reviewed_keyframes"][1][0]
        assert passed.frame_index == 1
        np.testing.assert_allclose(passed.endpoints_xy, ((6.5, 4.5), (6.5, 12.5)))
    elif backend_id != "tapnext":
        assert "reviewed_keyframes" not in kwargs
    provenance = results[0].metadata["offline_workbench_run"]
    assert provenance["execution_plan"]["reviewed_frames_used"] == ((1,) if with_reviews else ())
    assert provenance["processing_mode"] == worker.processing_mode
    np.testing.assert_allclose(results[0].endpoints_xy[0, 0], initial.endpoints_xy)
    np.testing.assert_array_equal(results[0].frame_indices, (0, 1))
    np.testing.assert_array_equal(results[0].timestamps_s, (0.0, 0.04))


def test_unsupported_worker_rejects_reviewed_corrections_before_loading_model(
    qtbot, monkeypatch, tmp_path: Path,
):
    source = _Reader()
    closed = []
    source.close = lambda: closed.append(True)
    monkeypatch.setattr("cervical_imu_lab.video.io.VideoReader", lambda _path: source)
    model_loads = []

    def forbidden_backend(*args, **kwargs):
        model_loads.append(True)
        raise AssertionError("causal reviewed correction must fail before model loading")

    monkeypatch.setattr("cervical_imu_lab.video.backends.registry.get_backend", forbidden_backend)
    worker = _TrackingWorker(
        path=tmp_path / "immutable.MOV",
        edges=(HolderEdge("S1", (4, 3), (4, 7), frame_index=0),),
        profile=HolderGeometryProfile("holder", 10.0, sensor_ids=("S1",)),
        backend_id="tapir_online", start_frame=0, stop_frame=1, cancel_event=Event(),
        reviewed_keyframes={1: (HolderEdge("S1", (5, 3), (5, 7), frame_index=1),)},
        processing_mode="native", use_prepared_cache=False,
    )
    results, failures = [], []
    worker.signals.result.connect(results.append)
    worker.signals.failed.connect(lambda message, _trace: failures.append(message))
    worker.run()
    assert not results
    assert not model_loads
    assert len(failures) == 1
    assert "cannot use later reviewed frames" in failures[0].lower()
    assert closed == [True]


def _prepared_tapnext_correction_fixture():
    from cervical_imu_lab.video.backends.tapnext_corrections import BASELINE_FIELDS

    reader = PreparedTrackingReader(
        _Reader(),
        PreprocessingConfig.preset(
            PreprocessingProfile.LEARNED_RGB_IDENTITY,
            roi_upright_xywh=(2, 1, 10, 8), output_size_wh=(20, 16),
        ),
    )
    source_endpoints = np.asarray([[[[4., 3.], [4., 7.]]], [[[5., 3.], [5., 7.]]]])
    prepared = reader.coordinate_transform.upright_to_prepared(source_endpoints)
    raw = prepared[:, 0].copy()
    baseline_endpoints = prepared.copy()
    baseline_endpoints[1] = np.nan
    profile = HolderGeometryProfile(
        "holder", 10.0, center_offset_parallel_mm=2.0, sensor_ids=("S1",),
    )
    complete = _result(profile, prepared)
    baseline_centers = complete.centers_xy.copy()
    baseline_angles = complete.orientation_rad.copy()
    baseline_centers[1] = np.nan
    baseline_angles[1] = np.nan
    baseline = replace(
        complete, backend_id="tapnext", endpoints_xy=baseline_endpoints,
        centers_xy=baseline_centers, orientation_rad=baseline_angles,
        valid=np.asarray([[True], [False]]), confidence=np.asarray([[1.0], [0.0]]),
        endpoint_observed=np.asarray([[[True, True]], [[False, False]]]),
        observation_source=np.asarray([["investigator_reviewed_initial_keyframe"], ["missing"]]),
        edge_length_ratio=np.asarray([[1.0], [np.nan]]),
    )
    corrected = replace(
        _result(profile, prepared), backend_id="tapnext",
        endpoint_observed=np.ones((2, 1, 2), dtype=bool),
        observation_source=np.asarray([
            ["investigator_reviewed_initial_keyframe"], ["investigator_reviewed_correction_keyframe"],
        ]),
        edge_length_ratio=np.ones((2, 1)),
        metadata={
            "tapnext_representation": "corrected",
            "tapnext_baseline_result": {name: getattr(baseline, name) for name in BASELINE_FIELDS},
            "raw_model_tracks_xy": raw,
            "model_point_visibility": np.asarray([[True, True], [False, False]]),
            "model_point_confidence": np.asarray([[1., 1.], [.2, .3]]),
            "tapnext_corrections": {
                "version": "test-fixture", "agreement_threshold_px": 8.0,
                "anchors": [{"frame_index": 1, "holder_index": 0, "endpoints_xy": prepared[1, 0]}],
            },
            "tapnext_correction_passes": ({
                "holder_index": 0, "point_indices": [0, 1], "anchor_frame_index": 1,
                "direction": "reverse", "frame_indices": [1, 0],
                "raw_model_tracks_xy": raw[::-1].copy(),
                "model_point_visibility": np.ones((2, 2), dtype=bool),
                "model_point_confidence": np.full((2, 2), .75),
            },),
        },
    )
    return reader, corrected, source_endpoints


def test_tapnext_prepared_mapping_preserves_raw_evidence_and_maps_all_display_coordinates():
    reader, prepared, source_endpoints = _prepared_tapnext_correction_fixture()
    mapped = map_tracking_result_to_upright(prepared, reader)
    baseline = mapped.metadata["tapnext_baseline_result"]
    np.testing.assert_allclose(mapped.endpoints_xy, source_endpoints)
    np.testing.assert_allclose(baseline["endpoints_xy"][0], source_endpoints[0])
    np.testing.assert_allclose(baseline["centers_xy"][0, 0], (4.0, 5.8))
    assert np.isnan(baseline["endpoints_xy"][1]).all()
    assert np.isnan(baseline["centers_xy"][1]).all()
    for name in ("valid", "endpoint_observed", "confidence", "observation_source", "edge_length_ratio"):
        np.testing.assert_array_equal(baseline[name], prepared.metadata["tapnext_baseline_result"][name])
    np.testing.assert_array_equal(mapped.valid, prepared.valid)
    np.testing.assert_array_equal(mapped.frame_indices, prepared.frame_indices)
    np.testing.assert_array_equal(mapped.timestamps_s, prepared.timestamps_s)
    np.testing.assert_array_equal(
        mapped.metadata["raw_model_tracks_xy"], prepared.metadata["raw_model_tracks_xy"]
    )
    np.testing.assert_allclose(mapped.metadata["raw_model_tracks_upright_xy"], source_endpoints[:, 0])
    assert mapped.metadata["raw_model_coordinate_space"] == "prepared_tracker_input_pixels"
    correction = mapped.metadata["tapnext_corrections"]
    assert correction["anchor_coordinate_space"] == "upright_source_video_pixels"
    assert correction["agreement_threshold_coordinate_space"] == "prepared_tracker_input_pixels"
    assert correction["agreement_threshold_px"] == 8.0
    anchor = correction["anchors"][0]
    np.testing.assert_allclose(anchor["endpoints_xy"], source_endpoints[1, 0])
    np.testing.assert_array_equal(anchor["endpoints_prepared_xy"], prepared.endpoints_xy[1, 0])
    original_pass = prepared.metadata["tapnext_correction_passes"][0]
    mapped_pass = mapped.metadata["tapnext_correction_passes"][0]
    for name in ("raw_model_tracks_xy", "model_point_visibility", "model_point_confidence", "frame_indices"):
        np.testing.assert_array_equal(mapped_pass[name], original_pass[name])
    np.testing.assert_allclose(mapped_pass["raw_model_tracks_upright_xy"], source_endpoints[::-1, 0])
    assert mapped_pass["raw_model_coordinate_space"] == "prepared_tracker_input_pixels"
    # Mapping adds evidence views without changing the original prepared result.
    assert "endpoints_prepared_xy" not in prepared.metadata["tapnext_corrections"]["anchors"][0]
    assert "raw_model_tracks_upright_xy" not in original_pass


def test_tapnext_export_roundtrip_retains_original_arrays_correction_passes_and_provenance(tmp_path):
    from cervical_imu_lab.video.persistence import export_tracking_results

    reader, prepared, _source_endpoints = _prepared_tapnext_correction_fixture()
    mapped = map_tracking_result_to_upright(prepared, reader)
    outputs = export_tracking_results(tmp_path / "export", mapped, include_figures=False)
    with np.load(outputs["arrays"], allow_pickle=False) as corrected:
        np.testing.assert_array_equal(corrected["endpoints_xy_px"], mapped.endpoints_xy)
        np.testing.assert_array_equal(corrected["valid"], mapped.valid)
    with np.load(outputs["tapnext_original_arrays"], allow_pickle=False) as baseline:
        for name, expected in mapped.metadata["tapnext_baseline_result"].items():
            exported_name = {
                "endpoints_xy": "endpoints_xy_px", "centers_xy": "centers_xy_px",
                "orientation_rad": "orientation_rad_image",
            }.get(name, name)
            np.testing.assert_array_equal(baseline[exported_name], expected)
        np.testing.assert_array_equal(baseline["frame_indices"], mapped.frame_indices)
        np.testing.assert_array_equal(baseline["timestamps_s"], mapped.timestamps_s)
    with np.load(outputs["tapnext_correction_evidence"], allow_pickle=False) as evidence:
        for name in ("raw_model_tracks_xy", "raw_model_tracks_upright_xy", "model_point_visibility",
                     "model_point_confidence"):
            np.testing.assert_array_equal(evidence[f"baseline__{name}"], mapped.metadata[name])
        for name in ("raw_model_tracks_xy", "raw_model_tracks_upright_xy", "model_point_visibility",
                     "model_point_confidence", "frame_indices", "point_indices"):
            np.testing.assert_array_equal(
                evidence[f"pass_0__{name}"], mapped.metadata["tapnext_correction_passes"][0][name]
            )
    payload = json.loads(outputs["provenance"].read_text(encoding="utf-8"))
    metadata = payload["tracking_metadata"]
    assert metadata["raw_model_coordinate_space"] == "prepared_tracker_input_pixels"
    assert metadata["tracker_input_preprocessing"]["source_video_rewritten"] is False
    assert metadata["tracker_input_preprocessing"]["result_coordinate_space"] == "upright_source_video_pixels"
    assert metadata["tapnext_corrections"]["anchor_coordinate_space"] == "upright_source_video_pixels"
    assert metadata["tapnext_correction_passes"][0]["frame_indices"] == [1, 0]
    assert metadata["tapnext_baseline_result"]["endpoints_xy"][1] == [[[None, None], [None, None]]]
    assert outputs["tapnext_original_observations"].is_file()


def _source_bound_revision_fixture(tmp_path):
    source = tmp_path / "source.mp4"
    _synthetic_video(source, frames=2)
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    reader, prepared, _endpoints = _prepared_tapnext_correction_fixture()
    mapped = map_tracking_result_to_upright(prepared, reader)
    metadata = dict(mapped.metadata)
    metadata["tracker_input_preprocessing"] = dict(
        metadata["tracker_input_preprocessing"], source_sha256=digest
    )
    current = replace(mapped, metadata=metadata)
    previous = replace(
        current, endpoints_xy=current.endpoints_xy + (1.0, 0.0),
        centers_xy=current.centers_xy + (1.0, 0.0),
        metadata=dict(current.metadata, accepted_revision="actual_previous_output"),
    )
    return source, digest, current, previous


def test_tapnext_previous_accepted_revision_exports_exactly_not_recomputed_baseline(tmp_path):
    from cervical_imu_lab.video.persistence import export_tracking_results

    source, digest, current, previous = _source_bound_revision_fixture(tmp_path)
    outputs = export_tracking_results(
        tmp_path / "export", current, include_figures=False,
        video_metadata={"source_path": str(source)}, source_video_sha256=digest,
        tapnext_previous_revisions=(previous,),
    )
    with np.load(outputs["tapnext_previous_revision_001_arrays"], allow_pickle=False) as arrays:
        for name, expected in {
            "endpoints_xy_px": previous.endpoints_xy, "centers_xy_px": previous.centers_xy,
            "orientation_rad_image": previous.orientation_rad, "valid": previous.valid,
            "confidence": previous.confidence, "frame_indices": previous.frame_indices,
            "timestamps_s": previous.timestamps_s, "observation_source": previous.observation_source,
        }.items():
            np.testing.assert_array_equal(arrays[name], expected)
        assert not np.allclose(arrays["endpoints_xy_px"], current.endpoints_xy)
        np.testing.assert_array_equal(
            arrays["baseline__raw_model_tracks_xy"], previous.metadata["raw_model_tracks_xy"]
        )
        np.testing.assert_array_equal(
            arrays["pass_0__raw_model_tracks_upright_xy"],
            previous.metadata["tapnext_correction_passes"][0]["raw_model_tracks_upright_xy"],
        )
    payload = json.loads(outputs["tapnext_previous_revision_001_provenance"].read_text(encoding="utf-8"))
    assert payload["schema"] == "cervical_imu_lab.tapnext_accepted_revision.v1"
    assert payload["source_video_sha256"] == digest
    assert payload["metadata"]["accepted_revision"] == "actual_previous_output"
    assert "not the current run's recomputed baseline" in payload["meaning"]


@pytest.mark.parametrize("violation", ("backend", "source", "unbound_source"))
def test_tapnext_previous_revision_export_rejects_other_backends_and_unbound_sources(tmp_path, violation):
    from cervical_imu_lab.video.persistence import export_tracking_results

    source, digest, current, previous = _source_bound_revision_fixture(tmp_path)
    if violation == "backend":
        previous = replace(previous, backend_id="tapir")
        expected = "another backend"
    else:
        metadata = dict(previous.metadata)
        metadata["tracker_input_preprocessing"] = (
            {"source_sha256": "b" * 64} if violation == "source" else {}
        )
        previous = replace(previous, metadata=metadata)
        expected = "another or unbound source"
    with pytest.raises(ValueError, match=expected):
        export_tracking_results(
            tmp_path / "export", current, include_figures=False,
            video_metadata={"source_path": str(source)}, source_video_sha256=digest,
            tapnext_previous_revisions=(previous,),
        )
    assert not (tmp_path / "export" / "holder_tapnext_previous_revision_001.npz").exists()
