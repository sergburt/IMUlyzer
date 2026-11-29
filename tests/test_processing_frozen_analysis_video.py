"""Analysis consumes the Commit's evidence without a Video-tab registration."""

from copy import deepcopy
from dataclasses import replace
from threading import Event

import numpy as np
import pytest
from test_analysis_workspace import source, workspace  # noqa: F401
from test_paired_video_boxplots import inputs

from cervical_imu_lab.services.analysis_selection import make_analysis_specification, result_semantic_sha256
from cervical_imu_lab.services.paired_video_boxplots import (
    binding_identity,
    build_video_payload,
    capture_bindings,
)
from cervical_imu_lab.services.processing_video_evidence import POLICY
from cervical_imu_lab.services.shared_video_registry import SharedVideoRegistry


def frozen_run():
    run, _, bindings = inputs()
    dataset = bindings["E1_1"]["dataset"]
    key = dataset["dataset_sha256"]
    return replace(run, context={**run.context,
        "processing_video_policy": POLICY,
        "processing_video_datasets": {key: deepcopy(dataset)},
        "processing_geometry_by_trial": {"E1_1": {
            "source_kind": "video_holder_geometry", "metadata": {
                "tracking_dataset_sha256": key,
                "alignment_sha256": run.context["trial_video_alignments"]["E1_1"]["alignment_sha256"],
            }}},
    })


@pytest.mark.parametrize("restored", [False, True])
@pytest.mark.parametrize("sealed", [False, True])
def test_frozen_curves_survive_bundle_without_registry(tmp_path, restored, sealed):
    from cervical_imu_lab.services.immutable_result import seal_result
    from cervical_imu_lab.services.run_result_bundle import export_run_result_bundle, load_run_result_bundle

    run = frozen_run()
    if restored:
        run = load_run_result_bundle(export_run_result_bundle(run, tmp_path / "run.zip"))
    if sealed:
        run = seal_result(run)
    before = result_semantic_sha256(run)
    bindings = capture_bindings(None, run.run_id, run.trial_series, run=run)
    analysis = replace(make_analysis_specification(run), video_sources_sha256=binding_identity(bindings))
    data = build_video_payload(run, analysis, bindings, Event(), include_profiles=True)
    branch = data["branches"]["primary"]
    assert np.isfinite(np.asarray(branch["profiles"]["E1_1"]["video_angle"], float)).any()
    assert not branch["missing"]
    assert result_semantic_sha256(run) == before


def test_live_selection_cannot_replace_initialization_evidence():
    run = frozen_run()
    registry = SharedVideoRegistry()
    _, _, other = inputs(missing=True)
    registry.bind(run.run_id, "E1_1", other["E1_1"]["dataset"], other["E1_1"]["alignment"])
    before = deepcopy(registry.to_dict())
    actual = capture_bindings(registry, run.run_id, run.trial_series, run=run)
    assert actual == capture_bindings(None, run.run_id, run.trial_series, run=run)
    assert actual["E1_1"]["dataset"]["dataset_sha256"] != other["E1_1"]["dataset"]["dataset_sha256"]
    assert registry.to_dict() == before


@pytest.mark.parametrize("problem", ["missing-dataset", "wrong-timing", "wrong-video", "ambiguous"])
def test_broken_frozen_evidence_does_not_fall_back_to_registry(problem):
    run = frozen_run()
    registry = SharedVideoRegistry()
    _, _, original = inputs()
    registry.bind(run.run_id, "E1_1", original["E1_1"]["dataset"], original["E1_1"]["alignment"])
    if problem == "missing-dataset":
        run.context["processing_video_datasets"].clear()
    elif problem == "wrong-timing":
        run.context["processing_geometry_by_trial"]["E1_1"]["metadata"]["alignment_sha256"] = "f" * 64
    elif problem == "wrong-video":
        run.context["trial_video_alignments"]["E1_1"]["video_source"]["sha256"] = "f" * 64
    else:
        run.context.pop("processing_geometry_by_trial")
        _, _, other = inputs(missing=True)
        dataset = other["E1_1"]["dataset"]
        run.context["processing_video_datasets"][dataset["dataset_sha256"]] = dataset
    binding = capture_bindings(registry, run.run_id, run.trial_series, run=run)["E1_1"]
    assert "Frozen Processing video unavailable" in binding["unavailable_reason"]
    assert "dataset" not in binding


def test_legacy_run_keeps_explicit_registry_support():
    run, _, original = inputs()
    registry = SharedVideoRegistry()
    registry.bind(run.run_id, "E1_1", original["E1_1"]["dataset"], original["E1_1"]["alignment"])
    assert capture_bindings(registry, run.run_id, run.trial_series, run=run) == capture_bindings(
        registry, run.run_id, run.trial_series)


def test_analysis_workspace_uses_frozen_source_without_video_tab(workspace):  # noqa: F811
    run = frozen_run()
    workspace.register_result(run, select=True)
    bindings = workspace._video_bindings()
    assert "dataset" in bindings["E1_1"]
    assert workspace.current_specification().video_sources_sha256 == binding_identity(bindings)


def test_explicit_alternative_changes_only_reference_and_roundtrips(workspace):  # noqa: F811
    run = frozen_run()
    registry = SharedVideoRegistry()
    _, _, alternative = inputs(missing=True)
    dataset = alternative["E1_1"]["dataset"]
    registry.register_dataset(dataset)
    workspace.set_shared_video_registry(registry)
    workspace.register_result(run, select=True)
    before = result_semantic_sha256(run)
    default = workspace.current_specification().sha256
    combo = workspace.video_selection.selectors["E1"]
    assert combo.currentData() is None
    assert "Processing default" in combo.currentText()
    assert workspace.selection_columns.count() == 5
    combo.setCurrentIndex(combo.findData(dataset["dataset_sha256"]))
    selected = workspace.current_specification().sha256
    assert selected != default
    assert workspace._video_bindings()["E1_1"]["dataset"]["dataset_sha256"] == dataset["dataset_sha256"]
    assert workspace._video_bindings()["E1_1"]["alignment"] == run.context["trial_video_alignments"]["E1_1"]
    payload = build_video_payload(
        run, workspace.current_specification(), workspace._video_bindings(), Event(), include_profiles=True)
    assert "E1_1" in payload["branches"]["primary"]["missing"]
    assert "video tracking changed" in workspace.figure_message.text()
    state = workspace.capture_state()
    combo.setCurrentIndex(0)
    assert workspace.current_specification().sha256 == default
    workspace.restore_state(state, {run.run_id: run})
    assert combo.currentData() == dataset["dataset_sha256"]
    assert workspace.current_specification().sha256 == selected
    assert result_semantic_sha256(run) == before


def test_missing_explicit_selection_is_retained_not_replaced(workspace):  # noqa: F811
    run = frozen_run()
    workspace.register_result(run, select=True)
    state = workspace.capture_state()
    state["video_tracking_by_run"] = {run.run_id: {"E1": "f" * 64}}
    workspace.restore_state(state, {run.run_id: run})
    combo = workspace.video_selection.selectors["E1"]
    assert combo.currentData() == "f" * 64
    assert "Unavailable saved selection" in combo.currentText()
    assert "unavailable_reason" in workspace._video_bindings()["E1_1"]


def test_three_experiment_controls_and_video_compatibility(qtbot):
    from cervical_imu_lab.ui.analysis_video_selection import AnalysisVideoSelection

    widget = AnalysisVideoSelection(["E1", "E2", "E3"])
    qtbot.addWidget(widget)
    run = frozen_run()
    registry = SharedVideoRegistry()
    _, _, other = inputs(missing=True)
    dataset = other["E1_1"]["dataset"]
    dataset["video_identity"]["sha256"] = "f" * 64
    # Owned fixture inventory: incompatible source must not even be offered.
    registry.datasets[dataset["dataset_sha256"]] = dataset
    widget.refresh(run, registry)
    assert set(widget.selectors) == {"E1", "E2", "E3"}
    assert widget.selectors["E1"].findData(dataset["dataset_sha256"]) < 0
    assert not widget.selectors["E2"].isEnabled()
    assert not widget.selectors["E3"].isEnabled()


def test_experiment_override_leaves_other_experiment_frozen():
    run = frozen_run()
    context = deepcopy(run.context)
    context["trial_video_alignments"]["E2_1"] = deepcopy(context["trial_video_alignments"]["E1_1"])
    context["processing_geometry_by_trial"]["E2_1"] = context["processing_geometry_by_trial"]["E1_1"]
    run = replace(run, context=context, trial_series={**run.trial_series, "E2_1": run.trial_series["E1_1"]})
    registry = SharedVideoRegistry()
    _, _, other = inputs(missing=True)
    alternative = other["E1_1"]["dataset"]
    registry.register_dataset(alternative)
    bindings = capture_bindings(registry, run.run_id, run.trial_series, run=run,
                                selections={"E1": alternative["dataset_sha256"]})
    assert bindings["E1_1"]["dataset"]["dataset_sha256"] == alternative["dataset_sha256"]
    assert bindings["E2_1"]["dataset"]["dataset_sha256"] != alternative["dataset_sha256"]


def test_worker_copy_detaches_nested_proxies_and_preserves_shared_dataset():
    from types import MappingProxyType

    from cervical_imu_lab.services.paired_video_boxplots import _copy_bindings

    dataset = MappingProxyType({"frames": (MappingProxyType({"x": 1.25, "missing": None}),)})
    original = MappingProxyType({"E1_1": {"dataset": dataset}, "E1_2": {"dataset": dataset}})
    copied = _copy_bindings(original)
    assert copied["E1_1"]["dataset"] is copied["E1_2"]["dataset"]
    assert copied["E1_1"]["dataset"] is not dataset
    copied["E1_1"]["dataset"]["frames"][0]["x"] = 5
    assert dataset["frames"][0]["x"] == 1.25
    assert copied["E1_1"]["dataset"]["frames"][0]["missing"] is None


@pytest.mark.parametrize("style_name", ["Style 1", "Style 2"])
def test_sealed_run_batch_generates_and_exports_with_frozen_video(tmp_path, style_name):
    import json
    from queue import Queue

    from cervical_imu_lab.services.analysis_figure_cache import AnalysisFigureCache
    from cervical_imu_lab.services.analysis_styles import builtin_styles, encode
    from cervical_imu_lab.services.generated_figure_artifact import export_generated
    from cervical_imu_lab.services.immutable_result import seal_result
    from cervical_imu_lab.services.preview_snapshot import PreviewCache
    from cervical_imu_lab.services.scientific_figures import ScientificFigureService
    from cervical_imu_lab.ui.analysis_preview_job import prepare_all_previews

    run = seal_result(frozen_run())
    before = result_semantic_sha256(run)
    bindings = capture_bindings(None, run.run_id, run.trial_series, run=run)
    analysis = replace(make_analysis_specification(run), video_sources_sha256=binding_identity(bindings),
                       figure_style=encode(builtin_styles()[style_name]))
    ids = ("comparison_angle_phase", "comparison_chain_postures", "comparison_displacement_phase",
           "endpoint_angle_combined")
    store = AnalysisFigureCache()
    completed, unavailable, _ = prepare_all_previews(
        ScientificFigureService(), run, [(analysis, fid) for fid in ids],
        Event(), PreviewCache(), Queue(), {},
        video_bindings=bindings, artifact_store=store)
    assert not unavailable
    assert len(completed) == len(ids)
    artifacts = [store.get(analysis, fid, True).artifact for fid in ids]
    first_data = json.loads(dict(artifacts[0].files)["data.json"])
    profile = first_data["paired_video"]["branches"]["primary"]["profiles"]["E1_1"]
    assert np.isfinite(np.asarray(profile["video_angle"], float)).any()
    receipt = export_generated(artifacts, tmp_path / "export", Event(), Queue())
    assert (receipt.directory / "manifest.json").is_file()
    assert len(list(receipt.directory.rglob("figure.png"))) == len(ids)
    assert len(list(receipt.directory.rglob("figure.svg"))) == len(ids)
    assert len(list(receipt.directory.rglob("figure.pdf"))) == len(ids)
    assert result_semantic_sha256(run) == before
    for figure, _ in completed.values():
        figure.clear()
