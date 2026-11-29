"""Fallback is explicit and restricted to experiments without tracked evidence."""

from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import pytest
from test_processing_geometry import GeometryAdapter, mapping_provider
from test_shared_video_measurement_invariants import frozen_alignment
from test_shared_video_workbench_integration import shared_window as _shared_window
from test_video_trial_initialization import dataset, rehash

from cervical_imu_lab.services.processing_geometry import capture_geometry
from cervical_imu_lab.services.video_trial_geometry import MIXED_POLICY, POLICY, freeze_trial_geometries
from cervical_imu_lab.ui.processing_geometry import ProcessingGeometryControls

shared_window = _shared_window


def test_mixed_run_video_binding_skips_workbook_trials(shared_window):
    window, run, _ = shared_window
    registry = window.shared_video_registry
    dataset = registry.resolve(run.run_id, "E1_1")["dataset"]
    key = dataset["dataset_sha256"]
    workbook = capture_geometry(GeometryAdapter().get_geometry_provider())
    context = {**run.context,
               "processing_geometry_by_trial": {
                   "E1_1": {"source_kind": "video_holder_geometry",
                            "metadata": {"tracking_dataset_sha256": key}},
                   "E2_1": workbook,
               },
               "processing_video_datasets": {key: dataset}}
    mixed = replace(run, run_id="mixed-saved-run", context=context)
    window.video_tracking_tab.set_imu_run(mixed)
    assert registry.resolve(mixed.run_id, "E1_1")["dataset"] == dataset
    with pytest.raises(ValueError):
        registry.resolve(mixed.run_id, "E2_1")
    assert window.video_tracking_tab._shared_comparison_records


def mixed_context():
    measured = dataset()
    measured["video_identity"]["path"] = "E1.mp4"
    rehash(measured)
    return {
        "processing_geometry": capture_geometry(mapping_provider(initialization_policy=POLICY)),
        "processing_geometry_policy": MIXED_POLICY,
        "processing_workbook_geometry": capture_geometry(GeometryAdapter().get_geometry_provider()),
        "processing_trial_series": {"E1_1": "E1", "E2_1": "E2", "E3_1": "E3"},
        "processing_video_datasets": {measured["dataset_sha256"]: measured},
        "trial_video_alignments": {"E1_1": frozen_alignment()},
    }


def test_mixed_sources_are_explicit_and_preserve_request():
    context = mixed_context()
    before = deepcopy(context)
    frozen = freeze_trial_geometries(context, ("E1_1", "E2_1", "E3_1"),
                                    {trial: "E-to-F" for trial in context["processing_trial_series"]})
    assert context == before
    assert frozen["processing_geometry_by_trial"]["E1_1"]["source_kind"] == "video_holder_geometry"
    for trial in ("E2_1", "E3_1"):
        assert frozen["processing_geometry_by_trial"][trial] == context["processing_workbook_geometry"]
        assert "no tracked video dataset" in frozen["processing_geometry_sources"][trial]["fallback_reason"]


@pytest.mark.parametrize("case", ["alignment", "scale", "pose", "digest"])
def test_present_but_invalid_tracking_never_falls_back(case):
    context = mixed_context()
    measured = next(iter(context["processing_video_datasets"].values()))
    if case == "alignment":
        context["trial_video_alignments"].clear()
    elif case == "scale":
        measured["initial_geometry"]["metadata"]["profile"]["dimensions_verified"] = False
        rehash(measured)
    elif case == "pose":
        measured["tracking"]["valid"][1][0] = False
        rehash(measured)
    else:
        measured["dataset_sha256"] = "invalid"
    with pytest.raises(ValueError):
        freeze_trial_geometries(context, ("E1_1",), {"E1_1": "E-to-F"})


def test_unmapped_open_video_does_not_block_selected_mixed_source(qtbot):
    adapter = GeometryAdapter()
    adapter.set_geometry_provider(mapping_provider(initialization_policy=POLICY))
    controls = ProcessingGeometryControls()
    qtbot.addWidget(controls)

    def unavailable():
        raise ValueError("Map eight holders")

    video = SimpleNamespace(video_geometry_provider=unavailable, _reader=object(), _video_sha256="c" * 64)
    controls.bind(adapter, video)
    controls.refresh(offer_draft=True)
    assert controls.source.currentData() == "video_holder_geometry"
    assert controls.source.model().item(1).isEnabled()
    assert "workbook" in controls.note.text()
    assert controls.request_snapshot() == capture_geometry(adapter.get_geometry_provider())
    video._video_sha256 = "a" * 64
    with pytest.raises(ValueError, match="Map eight holders"):
        controls.request_snapshot()
