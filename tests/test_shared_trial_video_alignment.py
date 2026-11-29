"""Unit-rate clocks, exact endpoint sampling, frozen RUNs and separate geometry frames."""

from copy import deepcopy
from dataclasses import replace
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest

from cervical_imu_lab.video.trial_alignment import (
    capture_alignment,
    draft_segment,
    synchronization,
    timeline_identity,
    trial_tracking_view,
    validate_alignment,
)


def record(start=11., times=(2.25, 2.35, 2.45), trial="E1_1"):
    return capture_alignment(trial, times, "a" * 64, start, {
        "path": "E1.MOV", "sha256": "b" * 64, "timeline": timeline_identity([0., 20.])})


def test_nonzero_native_origin_and_duration_without_time_scaling():
    value = record()
    assert value["segment_end_s"] == pytest.approx(11.2)
    np.testing.assert_allclose(synchronization(value, native=True).imu_to_video([2.25, 2.35, 2.45]),
                               [11, 11.1, 11.2])
    np.testing.assert_allclose(synchronization(value).imu_to_video([0., .1, .2]), [11, 11.1, 11.2])
    assert synchronization(value).scale == 1


@pytest.mark.parametrize("times", [[0], [1, 1], [2, 1], [0, np.nan], [0, np.inf]])
def test_invalid_timing_rejected(times):
    with pytest.raises(ValueError):
        record(times=times)


def test_insufficient_video_coverage_retains_requested_end_and_missingness():
    value = record(start=19.95)
    assert value["segment_end_s"] == pytest.approx(20.15)
    assert value["scale"] == 1 and value["status"] == "unavailable"
    validate_alignment(value, require_coverage=False)  # IMU-only processing remains possible.
    with pytest.raises(ValueError, match="cover"):
        synchronization(value)


def test_source_mismatch_and_record_mutation_rejected():
    value = record()
    with pytest.raises(ValueError, match="Video source"):
        validate_alignment(value, video_sha256="c" * 64)
    with pytest.raises(ValueError, match="IMU source"):
        validate_alignment(value, source_sha256="c" * 64)
    with pytest.raises(ValueError, match="timeline"):
        validate_alignment(value, native_times=[2.25, 2.36, 2.45])
    value["segment_start_s"] = 12
    with pytest.raises(ValueError, match="digest"):
        validate_alignment(value)


def test_source_scoped_trial_drafts_and_capture_copy(tmp_path):
    path = str((tmp_path / "E1.MOV").resolve())
    draft = {"sources": {"E1": path}, "segments": {
        "E1_1": {path.casefold(): {"start_s": 1}},
        "E1_2": {path.casefold(): {"start_s": 8}}}}
    assert draft_segment(draft, "E1_1")[1] == 1
    assert draft_segment(draft, "E1_2")[1] == 8
    video = {"path": path, "sha256": "b" * 64, "timeline": timeline_identity([0., 20.])}
    frozen = capture_alignment("E1_1", [5., 6.], "a" * 64, 1, video)
    before = deepcopy(frozen)
    video["timeline"]["last_s"] = 99
    draft["segments"]["E1_1"][path.casefold()]["start_s"] = 7
    assert frozen == before


@pytest.mark.parametrize("trial", [None, "", "   "])
def test_unselected_trial_has_no_draft_segment(trial):
    draft = {"sources": {"E1": "E1.MOV"}, "segments": {"E1_1": {}}}
    original = deepcopy(draft)
    assert draft_segment(draft, trial) is None
    assert draft == original


def tracking_fixture():
    times = np.array([0., .1, .2, .3, .4])
    edges = np.zeros((5, 2, 2, 2))
    edges[..., 1, 1] = 10
    edges[:, :, :, 0] = times[:, None, None] * 10
    profile = SimpleNamespace(edge_height_mm=10, center_offset_parallel_mm=0.,
                              center_offset_normal_mm=0., facing_sign=1)
    return SimpleNamespace(timestamps_s=times, endpoints_xy=edges,
                           sensor_ids=("S1", "S8"), valid=np.ones((5, 2), bool), profile=profile)


def test_tracking_endpoints_are_interpolated_at_exact_trial_times():
    tracking = tracking_fixture()
    frozen = record(start=.05)
    view = trial_tracking_view(tracking, frozen, [0, .1, .2])
    np.testing.assert_allclose(view.timestamps_s, [.05, .15, .25])
    np.testing.assert_allclose(view.centers_xy[:, 0, 0], [.5, 1.5, 2.5])
    assert view.valid.all()
    assert len(tracking.timestamps_s) == 5  # No mutation / retracking / fabricated source frames.


def test_tracking_missing_endpoint_never_replaced_by_valid_interior_frame():
    tracking = tracking_fixture()
    tracking.valid[0, 0] = False
    view = trial_tracking_view(tracking, record(start=.05), [0, .1, .2])
    assert not view.valid[0, 0] and view.valid[-1, 0]
    assert np.isnan(view.centers_xy[0, 0]).all()


def test_endpoint_outcome_missingness_and_corresponding_times():
    from cervical_imu_lab.video.comparison import compare_angle_series

    value = compare_angle_series([0, .1, .2], [1, 2, 4], [11, 11.1, 11.2], [5, 6, 9],
                                 synchronization=synchronization(record()))
    outcome = value.metadata["start_to_end"]
    assert outcome["imu_change_deg"] == 3 and outcome["video_change_deg"] == 4
    assert outcome["video_times_s"] == [11, 11.2]
    missing = compare_angle_series([0, .1, .2], [1, 2, 4], [11, 11.1, 11.2], [np.nan, 6, 9],
                                   synchronization=synchronization(record()))
    assert not missing.metadata["start_to_end"]["available"]
    assert missing.metadata["start_to_end"]["video_change_deg"] is None


def test_geometry_exact_frame_preserved_with_separate_trial_reference():
    from test_processing_geometry import mapping_provider

    from cervical_imu_lab.services.processing_geometry import (
        bind_geometry_alignment,
        capture_geometry,
        mapped_trial_reference,
        restore_geometry,
    )

    original = capture_geometry(mapping_provider(reference_timestamp_s=11.15, reference_frame=334,
                                                 source_video_sha256="b" * 64))
    bound = bind_geometry_alignment(original, {"E1_1": record()})
    assert bound["metadata"]["reference_timestamp_s"] == 11.15
    assert bound["metadata"]["reference_frame"] == 334
    assert mapped_trial_reference(restore_geometry(bound), "E1_1") == pytest.approx(.15)
    changed = bind_geometry_alignment(original, {"E1_1": record(start=11.1)})
    assert mapped_trial_reference(restore_geometry(changed), "E1_1") == pytest.approx(.05)
    assert bound["snapshot_sha256"] != changed["snapshot_sha256"]
    assert original["metadata"]["reference_timing"]["offset_s"] == 0


def test_worker_freezes_once_independently_of_later_draft_edits(tmp_path, monkeypatch):
    import cervical_imu_lab.video.trial_alignment as module
    from cervical_imu_lab.core_adapter import CorpusWorkbenchAdapter
    from cervical_imu_lab.services.models import RunMode, RunRequest

    path = str((tmp_path / "E1.MOV").resolve())
    draft = {"sources": {"E1": path}, "segments": {
        "E1_1": {path.casefold(): {"start_s": 11}}, "E1_2": {path.casefold(): {"start_s": 12}}}}
    adapter = object.__new__(CorpusWorkbenchAdapter)
    adapter.repo_root = tmp_path
    adapter.inspect_calibration_input = lambda trial: {
        "native_time_s": np.array([2.25, 2.35, 2.45]), "source_sha256": "a" * 64}
    monkeypatch.setattr(module, "inspect_video", lambda path: record()["video_source"])
    request = RunRequest(1, RunMode.COMMITTED, {}, ("E1_1", "E1_2"), "E1_1",
                         context={"video_alignment_draft": draft})
    captured = adapter._capture_video_alignment(request, Event(), lambda *args: None)
    before = deepcopy(captured.context)
    draft["segments"]["E1_1"][path.casefold()]["start_s"] = 19
    assert captured.context == before
    assert "video_alignment_draft" not in captured.context
    assert captured.context["trial_video_alignments"]["E1_2"]["segment_start_s"] == 12


def test_branch_packing_rejects_different_alignment_records():
    from test_stage14_publication import _demo_result

    from cervical_imu_lab.services.estimator_branches import pack_estimator_branches

    source = replace(_demo_result(), context={"trial_video_alignments": {"E1_1": record()}})
    other = replace(source, context={"trial_video_alignments": {"E1_1": record(start=12)}})
    with pytest.raises(ValueError, match="alignments"):
        pack_estimator_branches("causal_vqf", {"causal_vqf": source, "offline_vqf": other})


def test_methods_inherits_clock_and_checks_actual_aligned_timestamps():
    import json

    from cervical_imu_lab.estimation.comparison_specs import EvidenceSnapshot
    from cervical_imu_lab.estimation.corpus_comparison import (
        ComparisonEvidenceResolver,
        CorpusComparisonExecutionAdapter,
    )

    original = record()
    snapshot = EvidenceSnapshot("methods:parent_processing", json.dumps({
        "schema": "methods_parent_processing.v1",
        "trial_video_alignments": {"E1_1": original}}))
    executor = object.__new__(CorpusComparisonExecutionAdapter)
    executor.evidence = ComparisonEvidenceResolver(evidence_snapshots=(snapshot,))
    prepared = SimpleNamespace(aligned=SimpleNamespace(time_s=np.array([2.25, 2.35, 2.45])),
                               source_sha256="a" * 64)
    assert executor._parent_trial_alignment("E1_1", prepared) == original
    original["segment_start_s"] = 17
    assert executor._parent_trial_alignment("E1_1", prepared)["segment_start_s"] == 11
    prepared.aligned.time_s = [2.25, 2.36, 2.45]
    with pytest.raises(ValueError, match="timeline"):
        executor._parent_trial_alignment("E1_1", prepared)


def test_display_grid_cannot_stand_in_for_native_trial_samples():
    with pytest.raises(ValueError, match="native IMU samples"):
        trial_tracking_view(tracking_fixture(), record(start=.05), [0, .05, .1, .15, .2])


def test_shared_branch_mask_invalidates_endpoint_outcomes():
    from cervical_imu_lab.video.comparison import compare_angle_series
    from cervical_imu_lab.video.run_binding import match_comparison_masks

    first = compare_angle_series([0, 1, 2], [1, 2, 3], [0, 1, 2], [1, 2, 3])
    second = compare_angle_series([0, 1, 2], [np.nan, 2, 3], [0, 1, 2], [1, 2, 3])
    entries = {key: {"angle": item, "spatial": None, "orientation": None}
               for key, item in (("causal", first), ("offline", second))}
    match_comparison_masks(entries)
    assert first.metadata["start_to_end"]["available"]  # Original is not mutated.
    assert not entries["causal"]["angle"].metadata["start_to_end"]["available"]


def test_video_ui_uses_frozen_nonframe_endpoints_and_exports_original_tracks(qtbot, tmp_path, monkeypatch):
    import json

    from PySide6.QtWidgets import QFileDialog, QMessageBox
    from test_video_workbench import _matched_tracking_tab, _matching_imu_result

    tab, _edges, trial = _matched_tracking_tab(qtbot, tmp_path, direction="E-to-F")
    base = _matching_imu_result(tab, trial)
    tracking = tab.tracking_result
    times = np.linspace(0, .2, 9)
    flat = base.positions.reshape(len(base.time_s), -1)
    positions = np.stack([np.interp(times, base.time_s, flat[:, c])
                          for c in range(flat.shape[1])], axis=1).reshape(9, 8, 3)
    alignment = capture_alignment(trial.trial_id, times + 2.25, "a" * 64, .05, {
        "path": str(tab.video_path), "sha256": tab._video_sha256,
        "timeline": timeline_identity(tab._timestamps),
    })
    run = replace(base, time_s=times, positions=positions, orientations_deg=np.zeros((9, 8)),
                  signal_series={}, trial_series={trial.trial_id: np.zeros(9)}, arrays={
                      f"trial_native_time::{trial.trial_id}": times,
                      f"trial_native_positions_mm::{trial.trial_id}": positions[..., :2],
                      f"trial_native_tangent_change_deg::{trial.trial_id}": np.zeros((9, 8)),
                  }, context={"trial_video_alignments": {trial.trial_id: alignment}})
    tab.set_result(run)
    np.testing.assert_allclose(tab._latest_angle_agreement.video_time_s, times + .05)
    assert tab._latest_angle_agreement.metadata["start_to_end"]["available"]
    tab.shared_alignment_provider = lambda *args: record(start=.15, trial=trial.trial_id)
    assert tab._current_synchronization_model().offset_s == .05
    assert tab.tracking_result is tracking and tab._annotation_frame_index == 0
    destination = tmp_path / "aligned-export"
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *args: str(destination))
    monkeypatch.setattr(QMessageBox, "critical", lambda *args: pytest.fail(str(args)))
    tab._choose_export()
    provenance = json.loads((destination / "holder_tracking_provenance.json").read_text())
    assert provenance["physiological_frame"]["body_reference_frame_index"] == 0
    assert "raw_tracking_reference_only" in provenance["physiological_frame"]["tracking_reference_role"]
    assert provenance["comparison_scope"]["start_to_end"]["video_times_s"] == [.05, .25]
    with np.load(destination / "holder_tracking_arrays.npz") as arrays:
        np.testing.assert_array_equal(arrays["frame_indices"], tracking.frame_indices)
    tab._video_sha256 = "c" * 64
    tab._refresh_comparison()
    assert tab._comparison_binding is None and "Video source differs" in tab.sync_status.text()
    assert tab.session_payload()["synchronization"]["diagnostics"]["available"] is False
    tab.set_result(replace(run, run_id="legacy-no-shared-clock", context={}))
    assert "reprocess" in tab.sync_status.text()
    tab._video_sha256 = alignment["video_source"]["sha256"]
    raw_destination = tmp_path / "tracking-only-export"
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *args: str(raw_destination))
    tab._choose_export()
    raw = json.loads((raw_destination / "holder_tracking_provenance.json").read_text())
    assert raw["comparison_summary"] is None
    assert "unavailable" in raw["physiological_frame"]["tracking_reference_role"]
    assert (raw_destination / "holder_tracking_arrays.npz").exists()
    tab.shutdown()


def test_real_trial_run_freezes_same_alignment_for_all_branches(tmp_path, monkeypatch):
    from pathlib import Path

    import cervical_imu_lab.video.trial_alignment as module
    from cervical_imu_lab.core_adapter import CorpusWorkbenchAdapter
    from cervical_imu_lab.services import RunMode, RunRequest
    from cervical_imu_lab.services.estimator_branches import iter_estimator_branches
    from cervical_imu_lab.services.run_result_bundle import export_run_result_bundle, load_run_result_bundle

    app = Path(__file__).resolve().parents[1]
    adapter = CorpusWorkbenchAdapter(app.parent, app_root=app)
    values = {spec.key: spec.default for spec in adapter.parameter_specs()}
    values.update(preview_phase_samples=101, uncertainty_stride=20)
    path = str((tmp_path / "synthetic-coverage.MOV").resolve())
    draft = {"sources": {"E1": path}, "segments": {"E1_1": {path.casefold(): {"start_s": 2.5}}}}
    monkeypatch.setattr(module, "inspect_video", lambda source: {
        "path": str(source), "sha256": "b" * 64, "timeline": timeline_identity([0., 120.])})
    result = adapter.compute(RunRequest(9001, RunMode.COMMITTED, values, ("E1_1",), "E1_1", context={
        "video_alignment_draft": draft,
        "processing_estimators": {"selected": ["causal_vqf", "offline_vqf"], "primary": "causal_vqf"},
    }), Event(), lambda *args: None)
    frozen = deepcopy(result.context["trial_video_alignments"])
    native = adapter.inspect_trial_timing("E1_1")["native_time_s"]
    validate_alignment(frozen["E1_1"], native_times=native)
    assert frozen["E1_1"]["segment_end_s"] == pytest.approx(2.5 + native[-1] - native[0])
    draft["segments"]["E1_1"][path.casefold()]["start_s"] = 50
    assert result.context["trial_video_alignments"] == frozen
    loaded = load_run_result_bundle(export_run_result_bundle(result, tmp_path / "run.zip"))
    for branch in iter_estimator_branches(loaded).values():
        assert branch.context["trial_video_alignments"] == frozen
        np.testing.assert_allclose(branch.arrays["trial_native_time::E1_1"], native - native[0])
    # Execute one Methods configuration using the same retained calibration,
    # axes and timing; no saved session or canonical output is modified.
    import json

    from test_corpus_comparison_manifest_binding import _manifest

    from cervical_imu_lab.estimation.comparison_specs import EvidenceSnapshot
    from cervical_imu_lab.estimation.corpus_comparison import (
        ComparisonCommonConfig,
        ComparisonEvidenceResolver,
    )

    manifest = _manifest(adapter)
    evidence = EvidenceSnapshot("methods:parent_processing", json.dumps({
        "schema": "methods_parent_processing.v1",
        "trials": result.context["trial_processing_evidence"], "trial_video_alignments": frozen,
    }))
    executor = adapter.comparison_execution_adapter(
        evidence=ComparisonEvidenceResolver(evidence_snapshots=(evidence,)),
        common=ComparisonCommonConfig.from_spec(manifest.common_pipeline))
    output = executor.execute(SimpleNamespace(trial_id="E1_1", configuration=manifest.reference),
                              Event(), lambda *args: None)
    assert output.metadata["trial_video_alignment"] == frozen["E1_1"]
    np.testing.assert_allclose(output.arrays["mapped_video_time_s"], output.arrays["time_s"] + 2.5)
    np.testing.assert_allclose(output.arrays["mapped_video_time_s"][[0, -1]],
                               [frozen["E1_1"]["segment_start_s"], frozen["E1_1"]["segment_end_s"]])
