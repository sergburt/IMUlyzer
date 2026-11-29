"""Video reference uses shared native geometry, frozen evidence, and full grids."""

import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from test_imu_comparison_figures import _grid_dataset, _result
from test_shared_video_measurement_invariants import dataset_fixture, frozen_alignment

from cervical_imu_lab.estimation.comparison_figure_data import adapt_comparison_run_result, build_imu_c3_data
from cervical_imu_lab.estimation.comparison_runner import AttemptStatus
from cervical_imu_lab.estimation.comparison_specs import (
    AnalysisScope,
    EvidenceDigest,
    EvidenceSnapshot,
    ScopeKind,
)
from cervical_imu_lab.estimation.video_reference import (
    PRIMARY_METRIC,
    VIDEO_REFERENCE_NAME,
    compare_methods_native,
    validate_video_reference,
)
from cervical_imu_lab.services.comparison_figure_renderers import render_comparison_figure
from cervical_imu_lab.video.shared_comparison import compare_native_positions, video_endpoint_reference


def snapshot(parent, dataset, alignment):
    return EvidenceSnapshot(VIDEO_REFERENCE_NAME, json.dumps({
        "schema": "methods_video_reference.v1", "parent_run": parent.to_dict(),
        "primary_metric": PRIMARY_METRIC, "trials": {"E1_1": {
            "dataset": dataset, "alignment": alignment,
            "reference": video_endpoint_reference(dataset, alignment),
        }},
    }))


def test_methods_native_result_exactly_equals_shared_comparison_and_rejects_phase_times():
    dataset, alignment = dataset_fixture(), frozen_alignment()
    parent = EvidenceDigest("RUN-test", "d" * 64)
    evidence = SimpleNamespace(evidence_snapshots=(snapshot(parent, dataset, alignment),))
    ids = tuple(f"S{i}" for i in range(1, 9))
    positions = np.zeros((3, 8, 3))
    positions[..., 1] = np.arange(8)[None, :] * 20
    positions[:, 0, 0] = [0, 3, 6]
    native = np.array([2., 2.1, 2.2])
    actual = compare_methods_native(evidence, "E1_1", native, positions, ids, "e" * 64,
                                    frame_mode="base_gravity_aligned")
    expected = compare_native_positions(native, positions, ids, dataset, alignment, run_id="RUN-test",
                                         run_sha256="d" * 64, trial_id="E1_1",
                                         configuration_sha256="e" * 64, frame_mode="base_gravity_aligned")
    assert actual == expected
    assert actual["endpoint"]["available"]
    assert actual["endpoint"]["absolute_difference_deg"] == abs(actual["endpoint"]["signed_difference_deg"])
    # The unrelated model tangent angle array never enters this calculation.
    rejected = compare_methods_native(evidence, "E1_1", [0., .05, .2], positions, ids, "e" * 64,
                                      frame_mode="base_gravity_aligned")
    assert not rejected["endpoint"]["available"]


def test_grid_primary_value_is_absolute_median_with_signed_details_and_missing_cells():
    manifest = _grid_dataset().result.manifest
    marker = EvidenceSnapshot(VIDEO_REFERENCE_NAME, '{"schema":"historical_test.v1"}')
    manifest = replace(manifest, sources=(*manifest.sources, EvidenceDigest(marker.name, marker.sha256)),
                       evidence_snapshots=(marker,))
    trial_a, trial_b = manifest.scope.trial_ids
    result = _result(manifest, statuses={
        (trial_b, manifest.comparators[0].configuration_sha256): AttemptStatus.FAILED,
        (trial_a, manifest.reference.configuration_sha256): AttemptStatus.FAILED,
    })
    records = []
    for record in result.records:
        if record.output is not None:
            signed = -3. if record.attempt.trial_id == trial_a else 7.
            endpoint = {"available": True, "signed_difference_deg": signed,
                        "absolute_difference_deg": abs(signed), "coverage": 1., "reason": ""}
            output = replace(record.output, metadata={**record.output.metadata,
                             "shared_video_comparison": {"endpoint": endpoint,
                              "comparison_sha256": "f" * 64}})
            record = replace(record, output=output)
        records.append(record)
    data = build_imu_c3_data(adapt_comparison_run_result(replace(result, records=tuple(records))))
    cells = data.table("interaction_cells").records()
    assert len(cells) == 54  # Every grid cell in both directions, including failed cells.
    assert all(row["outcome"] == PRIMARY_METRIC for row in cells)
    assert {row["median_paired_change"] for row in cells} == {None, 3., 7.}
    assert sum(row["planned_trials"] for row in cells) == 54
    assert sum(row["failed_trials"] for row in cells) == 1  # Nominal is not the video reference.
    details = data.table("video_reference_trial_disagreement").records()
    assert {row["signed_difference_deg"] for row in details} == {None, -3., 7.}
    summaries = data.table("video_reference_primary_closeness").records()
    assert summaries[0]["coverage"] == .5
    assert summaries[0]["median_absolute_start_to_end_angular_disagreement_deg"] == 3.
    assert summaries[1]["median_absolute_start_to_end_angular_disagreement_deg"] == 5.
    rendered = render_comparison_figure(data)
    assert rendered.rendered
    assert any("Median absolute video disagreement" in axis.get_ylabel() for axis in rendered.figure.axes)
    from cervical_imu_lab.services.sensitivity_views import apply_sensitivity_summary

    assert apply_sensitivity_summary(data) is data
    with pytest.raises(ValueError, match="Video disagreement"):
        apply_sensitivity_summary(data, "median_absolute")
    assert not any("trial-wise %" in text.get_text() for text in rendered.figure.texts)


def test_undeclared_video_evidence_never_affects_historical_run():
    manifest = _grid_dataset().result.manifest
    with pytest.raises(ValueError, match="Undeclared"):
        validate_video_reference(manifest, {VIDEO_REFERENCE_NAME: object()})
    validate_video_reference(manifest, {})


def test_frozen_video_snapshot_identity_and_alignment_must_match_parent():
    dataset, alignment = dataset_fixture(), frozen_alignment()
    parent = EvidenceDigest("RUN-test", "d" * 64)
    video = snapshot(parent, dataset, alignment)
    processing = EvidenceSnapshot("methods:parent_processing", json.dumps({
        "schema": "methods_parent_processing.v1", "trial_video_alignments": {"E1_1": alignment},
    }))
    manifest = _grid_dataset().result.manifest
    manifest = replace(manifest, parent_run=parent, scope=AnalysisScope(ScopeKind.EXPLICIT_TRIALS, ("E1_1",)),
                       sources=(*manifest.sources, EvidenceDigest(video.name, video.sha256),
                                EvidenceDigest(processing.name, processing.sha256)),
                       evidence_snapshots=(processing, video))
    validate_video_reference(manifest, {item.name: item for item in manifest.evidence_snapshots})
    changed = snapshot(parent, dataset, frozen_alignment(start=0.))
    revised = replace(manifest, sources=tuple(
        EvidenceDigest(item.name, changed.sha256) if item.name == changed.name else item
        for item in manifest.sources), evidence_snapshots=(processing, changed))
    assert manifest.manifest_sha256 != revised.manifest_sha256
    with pytest.raises(ValueError, match="alignment differs"):
        validate_video_reference(revised, {item.name: item for item in revised.evidence_snapshots})


def test_reference_selector_default_compatibility_invalidation_and_persistence(qtbot):
    from cervical_imu_lab.services import TrialRecord
    from cervical_imu_lab.services.shared_video_registry import SharedVideoRegistry
    from cervical_imu_lab.ui.imu_comparison_workspace import ImuComparisonWorkspace
    from cervical_imu_lab.ui.methods_session import validate_methods_state

    tab = ImuComparisonWorkspace(adapter=object(), trials=(TrialRecord("E1_1", "E1", "E-to-F", .2, 10.),))
    qtbot.addWidget(tab)
    dataset, alignment = dataset_fixture(), frozen_alignment()
    source = SimpleNamespace(run_id="RUN-test", context={"trial_video_alignments": {"E1_1": alignment}})
    parent = EvidenceDigest("RUN-test", "d" * 64)
    tab.current_parent_source = lambda: source
    tab.current_parent_run = lambda: parent
    registry = SharedVideoRegistry()
    tab.set_shared_video_registry(registry)
    assert tab.comparison_reference_combo.currentData() == "processing_run"
    assert not tab.comparison_reference_combo.model().item(1).isEnabled()
    registry.bind(source.run_id, "E1_1", dataset, alignment)
    assert tab.comparison_reference_combo.model().item(1).isEnabled()
    tab.comparison_reference_combo.setCurrentIndex(1)
    qtbot.waitUntil(lambda: tab._video_reference_loader.result is not None, timeout=10000)
    frozen = tab._video_reference_snapshot()
    assert json.loads(frozen.canonical_json)["primary_metric"] == PRIMARY_METRIC
    state = tab.capture_methods_state()
    assert state["comparison_reference"] == "video_measurement"
    validate_methods_state(state)
    # A revision changes draft eligibility but cannot mutate the saved snapshot.
    registry.invalidate(source.run_id, "E1_1")
    assert tab.comparison_reference_combo.currentData() == "video_measurement"
    assert not tab.comparison_reference_combo.model().item(1).isEnabled()
    with pytest.raises(ValueError, match="No shared"):
        tab._video_reference_snapshot()
    assert json.loads(frozen.canonical_json)["trials"]["E1_1"]["alignment"] == alignment
    tab.shutdown()
