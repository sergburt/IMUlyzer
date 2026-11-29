"""Incremental work must produce exactly the full rebuild's evidence and identity."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from test_model3d_multi_model import inputs

from cervical_imu_lab.video.model3d import (
    load_model3d_bundle_zip,
    overlap,
    poses,
    run_model3d_diagnostic_workflow,
    save_model3d_bundle_zip,
)


@pytest.fixture
def example(tmp_path):
    tracking, multi = inputs(tmp_path)
    return tracking, next(iter(multi.models.values())), multi


def moved(tracking, row=1):
    edges, centers = tracking.endpoints_xy.copy(), tracking.centers_xy.copy()
    edges[row, 0, :, 0] += 1
    centers[row, 0, 0] += 1
    return replace(tracking, endpoints_xy=edges, centers_xy=centers)


@pytest.mark.parametrize("multi", [False, True])
@pytest.mark.parametrize("change", [False, True])
def test_incremental_equal_full_after_disk_roundtrip(example, tmp_path, monkeypatch, multi, change):
    tracking, single, multiple = example
    request = multiple if multi else single
    before = run_model3d_diagnostic_workflow(tracking, request)
    path = save_model3d_bundle_zip(before, tmp_path / "baseline.zip")
    baseline = load_model3d_bundle_zip(path, require_real_step_mesh=False)
    old_hash = baseline.bundle_sha256
    tracking = moved(tracking) if change else tracking
    full = run_model3d_diagnostic_workflow(tracking, request)
    calls, matrices, events = [], [], []
    rasterize = overlap._rasterize_contour_pair
    align = poses.planar_alignment_matrix
    monkeypatch.setattr(overlap, "_rasterize_contour_pair", lambda *a, **kw: (
        calls.append(True), rasterize(*a, **kw))[1])
    monkeypatch.setattr(poses, "planar_alignment_matrix", lambda *a, **kw: (
        matrices.append(True), align(*a, **kw))[1])
    result = run_model3d_diagnostic_workflow(
        tracking, request, previous_bundle=baseline,
        progress=lambda *args: events.append(args),
    )
    assert result.bundle_sha256 == full.bundle_sha256
    assert result.overlap.events == full.overlap.events
    assert result.overlap.trial_summaries == full.overlap.trial_summaries
    assert len(calls) == int(change)
    if not multi:
        assert len(matrices) == int(change)  # Only one holder's pose changed.
    assert next(e[1:3] for e in events if e[0] == "reuse") == (2 if change else 3, 3)
    assert baseline.bundle_sha256 == old_hash
    assert np.isnan(result.overlap.intersection_area_px2[2, 0])


@pytest.mark.parametrize("change", ["valid", "evidence", "pts", "scope", "sensitivity", "thresholds",
                                    "image", "scale", "geometry", "video", "assignments"])
def test_dependencies_and_missingness_match_full_rebuild(example, change):
    tracking, request, multi = example
    request = multi if change == "assignments" else request
    baseline = run_model3d_diagnostic_workflow(tracking, request)
    expected_reuse = 0
    if change == "valid":
        valid = tracking.valid.copy()
        valid[1, 0] = False
        source = tracking.observation_source.copy()
        source[1, 0] = "missing"
        tracking = replace(tracking, valid=valid, observation_source=source)
        expected_reuse = 2
    elif change == "evidence":
        source = tracking.observation_source.copy()
        source[1, 0] = "manual_reviewed"
        tracking = replace(tracking, observation_source=source)
        expected_reuse = 2
    elif change == "pts":
        tracking = replace(tracking, timestamps_s=np.array([0., .1, .3]))
        request = replace(request, presentation_pts=(0, 1, 3))
        expected_reuse = 2
    elif change == "scope":
        # Remove the final missing frame; summaries must use the NEW denominator.
        names = ("frame_indices", "timestamps_s", "endpoints_xy", "centers_xy", "orientation_rad",
                 "confidence", "valid", "endpoint_observed", "observation_source")
        tracking = replace(tracking, **{name: getattr(tracking, name)[:2] for name in names})
        request = replace(request, presentation_pts=(0, 1))
        expected_reuse = 2
    elif change == "sensitivity":
        request = replace(request, sensitivity=replace(request.sensitivity, enabled=True, sample_count=8))
    elif change == "thresholds":
        request = replace(request, overlap_thresholds=replace(request.overlap_thresholds,
                                                            high_covered_edge_fraction=.7))
    elif change == "image":
        request = replace(request, acquisition_image_size_px=(80, 80))
    elif change == "scale":
        tracking = replace(tracking, profile=replace(tracking.profile, reference_edge_length_px=22))
    elif change == "geometry":
        request = replace(request, planar_configuration=replace(request.planar_configuration,
                                                               rotation_offset_deg=12))
    elif change == "video":
        request = replace(request, source_video_sha256="b" * 64,
                          planar_configuration=replace(request.planar_configuration,
                                                       reference_video_sha256="b" * 64))
    elif change == "assignments":
        request = replace(request, assignments=dict(zip(
            request.assignments, reversed(list(request.assignments.values())), strict=True,
        )))
    full = run_model3d_diagnostic_workflow(tracking, request)
    progress = []
    incremental = run_model3d_diagnostic_workflow(tracking, request, previous_bundle=baseline,
                                                progress=lambda *args: progress.append(args))
    assert incremental.bundle_sha256 == full.bundle_sha256
    assert next(e[1] for e in progress if e[0] == "reuse") == expected_reuse


def test_legacy_cache_is_not_reused_and_cancellation_still_applies(example):
    tracking, request, _ = example
    baseline = run_model3d_diagnostic_workflow(tracking, request)
    legacy = replace(baseline, overlap=replace(baseline.overlap, metadata={}))
    progress = []
    rebuilt = run_model3d_diagnostic_workflow(tracking, request, previous_bundle=legacy,
                                            progress=lambda *args: progress.append(args))
    assert rebuilt.bundle_sha256 == baseline.bundle_sha256
    assert next(e[1] for e in progress if e[0] == "reuse") == 0
    with pytest.raises(RuntimeError, match="cancelled"):
        overlap.build_model_overlap_report(baseline.poses, baseline.mesh, previous=baseline,
                                           cancelled=lambda: True)


def test_changed_frame_joins_events_across_reused_boundary(example):
    tracking, request, _ = example
    baseline = run_model3d_diagnostic_workflow(tracking, request)
    edges, centers = tracking.endpoints_xy.copy(), tracking.centers_xy.copy()
    edges[1], centers[1] = edges[0], centers[0]
    changed = replace(tracking, endpoints_xy=edges, centers_xy=centers)
    full = run_model3d_diagnostic_workflow(changed, request)
    result = run_model3d_diagnostic_workflow(changed, request, previous_bundle=baseline)
    assert result.bundle_sha256 == full.bundle_sha256
    assert any(event.start_frame_index == 0 and event.end_frame_index == 1 for event in result.overlap.events)


def test_worker_bad_baseline_falls_back_without_modifying_it(tmp_path, monkeypatch):
    from threading import Event

    from cervical_imu_lab.ui.video_workbench import _Model3DDiagnosticWorker
    from cervical_imu_lab.video import model3d

    path = tmp_path / "bad.zip"
    path.write_bytes(b"not a valid archive")
    seen, errors, messages = [], [], []
    monkeypatch.setattr(model3d, "tracking_result_sha256", lambda _: "a" * 64)
    def workflow(*args, **kwargs):
        seen.append(kwargs["previous_bundle"])
        return object()
    monkeypatch.setattr(model3d, "run_model3d_diagnostic_workflow", workflow)
    monkeypatch.setattr(model3d, "save_model3d_bundle_zip", lambda *a, **kw: tmp_path / "new.zip")
    worker = _Model3DDiagnosticWorker(tracking_result=object(),
        workflow_request=SimpleNamespace(request_sha256="b" * 64), archive_path=tmp_path / "new.zip",
        cancel_event=Event(), previous_sidecar=(path, "c" * 64))
    worker.signals.failed.connect(lambda *args: errors.append(args))
    worker.signals.progress.connect(lambda _, message: messages.append(message))
    worker.run()
    assert not errors
    assert seen == [None]
    assert any("full rebuild" in message for message in messages)
    assert path.read_bytes() == b"not a valid archive"


@pytest.mark.parametrize("multi", [False, True])
def test_sensitivity_incremental_matches_full_with_same_random_samples(example, multi):
    tracking, single, multiple = example
    def configure(item):
        return replace(item, sensitivity=replace(item.sensitivity, enabled=True, sample_count=3))

    request = (replace(multiple, models={key: configure(item) for key, item in multiple.models.items()})
               if multi else configure(single))
    baseline = run_model3d_diagnostic_workflow(tracking, request)
    changed = moved(tracking)
    full = run_model3d_diagnostic_workflow(changed, request)
    progress = []
    result = run_model3d_diagnostic_workflow(changed, request, previous_bundle=baseline,
                                           progress=lambda *args: progress.append(args))
    assert next(e[1] for e in progress if e[0] == "reuse") == 2
    assert result.bundle_sha256 == full.bundle_sha256


def test_engine_change_recomputes_all_frames(example, monkeypatch):
    from cervical_imu_lab.video.model3d import incremental

    tracking, request, _ = example
    baseline = run_model3d_diagnostic_workflow(tracking, request)
    monkeypatch.setattr(incremental, "ENGINE", "future-engine")
    progress = []
    result = run_model3d_diagnostic_workflow(tracking, request, previous_bundle=baseline,
                                           progress=lambda *args: progress.append(args))
    assert next(e[1] for e in progress if e[0] == "reuse") == 0
    assert result.bundle_sha256 == run_model3d_diagnostic_workflow(tracking, request).bundle_sha256


def test_invalidating_view_retains_only_source_bound_file_candidate(qtbot, tmp_path, example):
    from cervical_imu_lab.ui.video_workbench import VideoTrackingWorkbench

    tracking, request, _ = example
    bundle = run_model3d_diagnostic_workflow(tracking, request)
    path = save_model3d_bundle_zip(bundle, tmp_path / "prior.zip")
    video = VideoTrackingWorkbench(repo_root=tmp_path)
    qtbot.addWidget(video)
    try:
        video._model3d_bundle, video._model3d_bundle_path = bundle, path
        video._invalidate_model3d_result("Tracking changed")
        assert video._model3d_bundle is None
        assert video._model3d_bundle_path is None
        assert video._model3d_incremental_baselines == {
            bundle.source_video_sha256: (path, bundle.bundle_sha256),
        }
        video.clear_model3d_context()
        assert video._model3d_incremental_baselines[bundle.source_video_sha256][0] == path
    finally:
        video.shutdown()


@pytest.mark.parametrize("matches", [False, True])
def test_worker_verifies_baseline_hash_and_reports_reuse(tmp_path, monkeypatch, matches):
    from threading import Event

    from cervical_imu_lab.ui.video_workbench import _Model3DDiagnosticWorker
    from cervical_imu_lab.video import model3d

    baseline = SimpleNamespace(bundle_sha256="a" * 64)
    seen, results, errors = [], [], []
    monkeypatch.setattr(model3d, "load_model3d_bundle_zip", lambda _: baseline)
    monkeypatch.setattr(model3d, "tracking_result_sha256", lambda _: "b" * 64)
    monkeypatch.setattr(model3d, "save_model3d_bundle_zip", lambda *a, **kw: tmp_path / "new.zip")

    def workflow(*args, **kwargs):
        seen.append(kwargs["previous_bundle"])
        kwargs["progress"]("reuse", 2 if matches else 0, 3, "")
        return object()

    monkeypatch.setattr(model3d, "run_model3d_diagnostic_workflow", workflow)
    worker = _Model3DDiagnosticWorker(
        tracking_result=object(), workflow_request=SimpleNamespace(request_sha256="c" * 64),
        archive_path=tmp_path / "new.zip", cancel_event=Event(),
        previous_sidecar=(tmp_path / "prior.zip", "a" * 64 if matches else "d" * 64),
    )
    worker.signals.result.connect(results.append)
    worker.signals.failed.connect(lambda *args: errors.append(args))
    worker.run()
    assert not errors
    assert seen == [baseline if matches else None]
    expected = "2 reused / 1 recalculated" if matches else "0 reused / 3 recalculated"
    if not matches:
        expected += " · previous model could not be read or verified"
    assert results[0].reuse_summary == expected


@pytest.mark.parametrize("fail_save", [False, True])
def test_session_capture_cleanup_preserves_model_for_changed_pass(
        example, tmp_path, qtbot, monkeypatch, fail_save):
    import json
    from pathlib import Path
    from tempfile import TemporaryDirectory

    from cervical_imu_lab.ui.session_video import capture_video
    from cervical_imu_lab.ui.video_workbench import VideoTrackingWorkbench
    from cervical_imu_lab.video import persistence

    tracking, request, _ = example
    bundle = run_model3d_diagnostic_workflow(tracking, request)
    durable = save_model3d_bundle_zip(bundle, tmp_path / "prior.zip")
    original_bytes = durable.read_bytes()
    video = VideoTrackingWorkbench(repo_root=tmp_path)
    qtbot.addWidget(video)
    video._video_path = tmp_path / "clip.mov"
    video._video_sha256 = bundle.source_video_sha256
    video._model3d_bundle, video._model3d_bundle_path = bundle, durable
    if fail_save:
        def fail(*args, **kwargs):
            raise OSError("disk full after sidecar capture")
        monkeypatch.setattr(persistence, "save_annotation_session", fail)
    try:
        with TemporaryDirectory(dir=tmp_path) as temporary:
            capture = Path(temporary)
            if fail_save:
                with pytest.raises(OSError, match="disk full"):
                    capture_video(video, capture)
            else:
                payload = capture_video(video, capture)
                annotation = json.loads((capture / payload["annotation"]).read_text(encoding="utf-8"))
                artifact = annotation["ui_state"]["model3d_diagnostic"]["artifact"]
                saved = load_model3d_bundle_zip(capture / artifact["path"], require_real_step_mesh=False)
                assert saved.bundle_sha256 == bundle.bundle_sha256
            assert video._model3d_bundle_path == durable
        assert not capture.exists()
        video._invalidate_model3d_result("New video pass")
        path, digest = video._model3d_incremental_baselines[bundle.source_video_sha256]
        previous = load_model3d_bundle_zip(path, require_real_step_mesh=False)
        assert previous.bundle_sha256 == digest
        events = []
        changed = moved(tracking)
        incremental = run_model3d_diagnostic_workflow(
            changed, request, previous_bundle=previous, progress=lambda *args: events.append(args))
        full = run_model3d_diagnostic_workflow(changed, request)
        assert next(event[1:3] for event in events if event[0] == "reuse") == (2, 3)
        assert incremental.bundle_sha256 == full.bundle_sha256
        assert durable.read_bytes() == original_bytes
    finally:
        video.shutdown()


@pytest.mark.parametrize("missing", [False, True])
def test_worker_keeps_unavailable_baseline_reason_in_progress_and_result(tmp_path, monkeypatch, missing):
    from threading import Event

    from cervical_imu_lab.ui.video_workbench import _Model3DDiagnosticWorker
    from cervical_imu_lab.video import model3d

    monkeypatch.setattr(model3d, "tracking_result_sha256", lambda _: "a" * 64)
    monkeypatch.setattr(model3d, "save_model3d_bundle_zip", lambda *a, **kw: tmp_path / "new.zip")

    def workflow(*args, **kwargs):
        assert kwargs["previous_bundle"] is None
        kwargs["progress"]("reuse", 0, 3, "")
        kwargs["progress"]("overlap_frames", 1, 3, "")
        return object()

    monkeypatch.setattr(model3d, "run_model3d_diagnostic_workflow", workflow)
    worker = _Model3DDiagnosticWorker(
        tracking_result=object(), workflow_request=SimpleNamespace(request_sha256="b" * 64),
        archive_path=tmp_path / "new.zip", cancel_event=Event(),
        previous_sidecar=(tmp_path / "missing.zip", "c" * 64) if missing else None,
    )
    messages, results, errors = [], [], []
    worker.signals.progress.connect(lambda _, message: messages.append(message))
    worker.signals.result.connect(results.append)
    worker.signals.failed.connect(lambda *args: errors.append(args))
    worker.run()
    assert not errors
    reason = "previous model file missing" if missing else "no previous model"
    assert reason in next(message for message in messages if "1/3 frames" in message)
    assert reason in messages[-1]
    assert reason in results[0].reuse_summary


def test_new_revision_reuses_numbers_but_rebinds_provenance(example):
    tracking, request, _ = example
    baseline = run_model3d_diagnostic_workflow(tracking, request)
    revised = replace(tracking, metadata={**tracking.metadata, "tracking_revision": {
        "id": "new-reviewed-revision", "mode": "forward_only", "inputs_sha256": "e" * 64,
    }})
    progress = []
    result = run_model3d_diagnostic_workflow(revised, request, previous_bundle=baseline,
                                           progress=lambda *args: progress.append(args))
    assert next(e[1] for e in progress if e[0] == "reuse") == 3
    assert result.poses.metadata["tracking_revision_id"] == "new-reviewed-revision"
    assert result.bundle_sha256 != baseline.bundle_sha256
    assert result.bundle_sha256 == run_model3d_diagnostic_workflow(revised, request).bundle_sha256


def test_extended_interval_recalculates_new_rows(example):
    tracking, request, _ = example
    names = ("frame_indices", "timestamps_s", "endpoints_xy", "centers_xy", "orientation_rad",
             "confidence", "valid", "endpoint_observed", "observation_source")
    shortened = replace(tracking, **{name: getattr(tracking, name)[:1] for name in names})
    baseline = run_model3d_diagnostic_workflow(shortened, replace(request, presentation_pts=(0,)))
    progress = []
    result = run_model3d_diagnostic_workflow(tracking, request, previous_bundle=baseline,
                                           progress=lambda *args: progress.append(args))
    assert next(e[1] for e in progress if e[0] == "reuse") == 1
    assert result.bundle_sha256 == run_model3d_diagnostic_workflow(tracking, request).bundle_sha256
