"""Workbook fallback is explicit, per segment, and never bypasses invalid evidence."""

from copy import deepcopy
from dataclasses import replace

import pytest

from test_mixed_geometry_sources import mixed_context
from test_processing_geometry import GeometryAdapter, mapping_provider
from test_shared_video_measurement_invariants import frozen_alignment
from test_shared_video_workbench_integration import shared_window as _shared_window
from test_video_trial_initialization import rehash

from cervical_imu_lab.services.processing_geometry import capture_geometry
from cervical_imu_lab.services.video_trial_geometry import (
    MIXED_POLICY, SEGMENT_FALLBACK_POLICY, freeze_trial_geometries,
)
from cervical_imu_lab.ui.processing_geometry import ProcessingGeometryControls

shared_window = _shared_window


def segment_context():
    context = mixed_context()
    context["processing_geometry_policy"] = SEGMENT_FALLBACK_POLICY
    context["processing_trial_series"]["E1_2"] = "E1"
    context["trial_video_alignments"]["E1_2"] = frozen_alignment(start=.2, trial="E1_2")
    measured = next(iter(context["processing_video_datasets"].values()))
    measured["tracking"]["valid"][2][0] = False
    measured["tracking"]["observation_source"][2][0] = "missing"
    rehash(measured)
    context["processing_video_datasets"] = {measured["dataset_sha256"]: measured}
    return context


def test_mixed_segments_and_untracked_experiments_keep_independent_sources():
    context = segment_context()
    before = deepcopy(context)
    trials = ("E1_1", "E1_2", "E2_1", "E3_1")
    frozen = freeze_trial_geometries(context, trials, {trial: "E-to-F" for trial in trials})
    assert context == before
    assert frozen["processing_geometry_by_trial"]["E1_1"]["source_kind"] == "video_holder_geometry"
    for trial in trials[1:]:
        assert frozen["processing_geometry_by_trial"][trial] == context["processing_workbook_geometry"]
    sources = frozen["processing_geometry_sources"]
    assert "S1" in sources["E1_2"]["fallback_reason"]
    assert sources["E1_2"]["tracking_dataset_sha256"] in frozen["processing_video_datasets"]
    assert "no tracked video dataset" in sources["E2_1"]["fallback_reason"]


@pytest.mark.parametrize("policy", [None, MIXED_POLICY])
def test_disabled_and_historical_policy_still_reject_missing_segment_start(policy):
    context = segment_context()
    context["processing_geometry_policy"] = policy
    with pytest.raises(ValueError, match="no valid tracked geometry"):
        freeze_trial_geometries(context, ("E1_2",), {"E1_2": "E-to-F"})


def test_disabled_policy_rejects_untracked_experiment():
    context = segment_context()
    context.pop("processing_geometry_policy")
    with pytest.raises(ValueError, match="alignment is unavailable"):
        freeze_trial_geometries(context, ("E2_1",), {"E2_1": "E-to-F"})


@pytest.mark.parametrize("case", ["scale", "fixed_scale", "identity", "alignment", "digest", "seed"])
def test_fallback_does_not_hide_invalid_evidence_even_with_missing_points(case):
    context = segment_context()
    measured = next(iter(context["processing_video_datasets"].values()))
    if case == "scale":
        measured["initial_geometry"]["metadata"]["profile"]["dimensions_verified"] = False
    elif case == "fixed_scale":
        measured["scale"]["mm_per_px"] = None
    elif case == "identity":
        measured["sensor_holder_correspondence"]["S1"] = "S2"
    elif case == "alignment":
        context["trial_video_alignments"].pop("E1_2")
    elif case == "seed":
        measured["initial_geometry"]["metadata"]["reference_timestamp_s"] = .3
    rehash(measured)
    if case == "digest":
        measured["dataset_sha256"] = "invalid"
    with pytest.raises(ValueError):
        freeze_trial_geometries(context, ("E1_2",), {"E1_2": "E-to-F"})


def test_fractional_start_with_one_missing_support_frame_falls_back():
    context = segment_context()
    context["trial_video_alignments"]["E1_2"] = frozen_alignment(start=.15, trial="E1_2")
    frozen = freeze_trial_geometries(context, ("E1_2",), {"E1_2": "F-to-E"})
    assert frozen["processing_geometry_by_trial"]["E1_2"]["source_kind"] == "workbook"


def test_fallback_checkbox_only_for_video_and_explanation_only_when_checked(qtbot):
    adapter = GeometryAdapter()
    controls = ProcessingGeometryControls()
    qtbot.addWidget(controls)
    controls.bind(adapter, None)
    controls.restore_available(capture_geometry(mapping_provider()))
    assert controls.allow_fallback.isHidden()
    controls.source.setCurrentIndex(1)
    assert not controls.allow_fallback.isHidden()
    assert not controls.allow_fallback.isChecked()
    assert controls.fallback_note.isHidden()
    with qtbot.waitSignal(controls.changed):
        controls.allow_fallback.setChecked(True)
    assert not controls.fallback_note.isHidden()
    assert "entire segment" in controls.fallback_note.text()
    assert "experiments" in controls.fallback_note.text()
    controls.source.setCurrentIndex(0)
    assert controls.allow_fallback.isHidden() and controls.fallback_note.isHidden()
    controls.source.setCurrentIndex(1)
    assert controls.allow_fallback.isChecked()


def test_fallback_retains_frozen_video_comparisons(shared_window):
    window, run, _ = shared_window
    registry = window.shared_video_registry
    dataset = registry.resolve(run.run_id, "E1_1")["dataset"]
    key = dataset["dataset_sha256"]
    workbook = capture_geometry(GeometryAdapter().get_geometry_provider())
    context = {**run.context,
        "processing_geometry_policy": SEGMENT_FALLBACK_POLICY,
        "processing_geometry_by_trial": {"E1_1": workbook},
        "processing_geometry_sources": {"E1_1": {
            "source_kind": "workbook", "tracking_dataset_sha256": key,
            "fallback_reason": "missing start"}},
        "processing_video_datasets": {key: dataset}}
    revised = replace(run, run_id="segment-fallback", context=context)
    window.video_tracking_tab.set_imu_run(revised)
    assert registry.resolve(revised.run_id, "E1_1")["dataset"] == dataset
    assert window.video_tracking_tab._shared_comparison_records


def test_fallback_setting_full_session_roundtrip(shared_window, tmp_path):
    from cervical_imu_lab.ui.session_bindings import capture_workspace, restore_workspace
    window, run, build = shared_window
    window.algorithm_tab.geometry_controls.allow_fallback.setChecked(True)
    root = tmp_path / "fallback-session"
    payload = capture_workspace(window, root)
    target = build()
    restore_workspace(target, payload, root)
    assert target.algorithm_tab.geometry_controls.allow_fallback.isChecked()
    assert window.current_result is run


@pytest.mark.parametrize("checked", [False, True])
def test_checkbox_is_frozen_into_new_processing_requests(shared_window, monkeypatch, checked):
    from cervical_imu_lab.services.models import RunMode
    window, _, _ = shared_window
    controls = window.algorithm_tab.geometry_controls
    controls.allow_fallback.setChecked(checked)
    monkeypatch.setattr(controls, "request_snapshot", lambda: capture_geometry(mapping_provider()))
    monkeypatch.setattr(controls, "request_datasets", lambda: {})
    monkeypatch.setattr(window, "_sync_calibration_scope", lambda: None)
    monkeypatch.setattr(window.calibration_tab, "contexts_for_trials",
                        lambda trials, params: {trial: {} for trial in trials})
    requests = []
    monkeypatch.setattr(window.jobs, "submit", lambda factory: requests.append(factory(99)) or 99)
    window._session_restoring = False
    assert window.start_run(RunMode.PREVIEW) == 99
    assert requests[0].context.get("processing_geometry_policy") == (SEGMENT_FALLBACK_POLICY if checked else None)
    window._session_restoring = True
