"""Paired plots preserve estimands, exact bindings, missingness and display-only state."""

import json
from copy import deepcopy
from dataclasses import replace
from threading import Event

import numpy as np
import pytest
from matplotlib.figure import Figure
from test_analysis_workspace import source, workspace  # noqa: F401
from test_publications2_core import dataset_fixture
from test_shape_diagnostics import diagnostic_run

from cervical_imu_lab.services.analysis_selection import AnalysisSpecification, make_analysis_specification
from cervical_imu_lab.services.paired_boxplot_rendering import draw_paired, publication_view, set_connections
from cervical_imu_lab.services.paired_video_boxplots import (
    BOX_IDS,
    FILTER_KEY,
    binding_identity,
    build_video_payload,
    payload_from_filters,
)
from cervical_imu_lab.services.preview_snapshot import PreviewCache
from cervical_imu_lab.services.scientific_figures import ScientificFigureService
from cervical_imu_lab.ui.analysis_preview_job import prepare_preview


def inputs(missing=False):
    run = diagnostic_run()
    bindings = {
        "E1_1": {
            "dataset": dataset_fixture(missing=missing),
            "alignment": run.context["trial_video_alignments"]["E1_1"],
        }
    }
    analysis = replace(make_analysis_specification(run), video_sources_sha256=binding_identity(bindings))
    return run, analysis, bindings


def test_native_metric_agreement_and_no_source_mutation():
    run, analysis, bindings = inputs()
    before = deepcopy(run.arrays)
    payload = build_video_payload(run, analysis, bindings, Event())
    rows = payload["branches"]["primary"]["displacement"]
    assert len(rows) == 8
    expected = np.linalg.norm(
        run.arrays["trial_native_positions_mm::E1_1"][-1, :, :2]
        - run.arrays["trial_native_positions_mm::E1_1"][0, :, :2],
        axis=-1,
    )
    ids = tuple(run.diagnostics["sensor_ids"])
    np.testing.assert_allclose(
        [r["displacement_mm"] for r in rows], [expected[ids.index(r["sensor_id"])] for r in rows], atol=1e-10
    )
    for key in before:
        np.testing.assert_array_equal(run.arrays[key], before[key])
    filters = {**analysis.to_filters(), FILTER_KEY: json.dumps(payload, allow_nan=False)}
    assert AnalysisSpecification.from_filters(filters) == analysis
    assert payload_from_filters(filters, analysis) == payload
    with pytest.raises(ValueError, match="different source"):
        payload_from_filters(filters, replace(analysis, video_sources_sha256="a" * 64))


def test_missing_and_stale_alignment_are_not_zeros_or_replacements():
    run, analysis, bindings = inputs(missing=True)
    p = build_video_payload(run, analysis, bindings, Event())["branches"]["primary"]
    assert not p["angle_rmse"]
    assert p["missing"]
    original = binding_identity(bindings)
    bindings = deepcopy(bindings)
    bindings["E1_1"]["alignment"]["segment_start_s"] += 0.01
    assert binding_identity(bindings) != original
    analysis = replace(analysis, video_sources_sha256=binding_identity(bindings))
    p = build_video_payload(run, analysis, bindings, Event())["branches"]["primary"]
    assert p["displacement"] == []
    assert p["endpoint"] == []
    assert p["missing"]


@pytest.mark.parametrize("figure_id", sorted(BOX_IDS))
def test_all_eight_shared_renderers_freeze_video(figure_id):
    run, analysis, bindings = inputs()
    service = ScientificFigureService()
    figure, spec = prepare_preview(service, run, analysis, figure_id, Event(), video_bindings=bindings)
    assert FILTER_KEY in spec.filters
    assert not spec.scientific_contract_verified
    restored = service.render(run, spec)
    assert len(restored.axes) == (
        2 if figure_id in {"trial_angle_rmse", "sensor_vector_repeatability"} else 1
    )
    assert any("not zero" in t.get_text() for t in restored.texts)
    figure.clear()
    restored.clear()


def test_checkbox_changes_artists_only_and_handoff_excludes_implicit_zoom(workspace, source):  # noqa: F811
    workspace.register_result(source, select=True)
    row = {"trial_id": "E1_1", "series": "E1", "movement": "flexion", "endpoint_deg": 10.0}
    data = {
        "observations": [row],
        "paired_video": {"branches": {"primary": {"endpoint": [{**row, "endpoint_deg": 12.0}]}}},
    }
    fig = draw_paired(Figure(), "endpoint_angle_combined", data)

    class Canvas:
        figure = fig

        def draw_idle(self):
            pass

    workspace._canvas = Canvas()
    before = workspace.current_specification().sha256
    workspace.paired_connections.setChecked(False)
    lines = [line for ax in fig.axes for line in ax.lines if line.get_gid() == "imu-video-connection"]
    assert len(lines) == 1 and not lines[0].get_visible()
    assert workspace.current_specification().sha256 == before
    fig.axes[0].set_ylim(-999, 999)
    assert publication_view(fig)["axes"][0]["ylim"] != [-999.0, 999.0]
    assert publication_view(fig, True)["axes"][0]["ylim"] == [-999.0, 999.0]
    assert workspace.capture_state()["paired_connections"] is False
    workspace._canvas = None


def test_prepared_video_cache_reused_across_figures(monkeypatch):
    import cervical_imu_lab.services.paired_video_boxplots as module

    original = module.build_video_payload
    calls = []

    def wrapped(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(module, "build_video_payload", wrapped)
    run, analysis, bindings = inputs()
    cache = PreviewCache()
    service = ScientificFigureService()
    for figure_id in ("endpoint_angle_combined", "sensor_displacement_combined"):
        fig, _ = prepare_preview(
            service, run, analysis, figure_id, Event(), cache=cache, video_bindings=bindings
        )
        fig.clear()
    assert len(calls) == 1


@pytest.mark.parametrize("figure_id", ["endpoint_angle_combined", "comparison_angle_grid",
                                     "comparison_chain_postures", "comparison_displacement_phase_disagreement"])
def test_analysis_cold_artwork_export_keeps_frozen_video(tmp_path, monkeypatch, figure_id):
    from queue import Queue

    from cervical_imu_lab.services.analysis_figure_cache import AnalysisFigureCache
    from cervical_imu_lab.services.generated_figure_artifact import export_generated

    service = ScientificFigureService()
    cache = AnalysisFigureCache()
    run, analysis, bindings = inputs()
    fig, spec = prepare_preview(
        service,
        run,
        analysis,
        figure_id,
        Event(),
        video_bindings=bindings,
        artifact_store=cache,
        connections=False,
    )
    frozen = cache.get(analysis, figure_id, False).artifact
    saved = cache.capture(tmp_path / "saved")
    reopened = AnalysisFigureCache()
    reopened.restore(tmp_path / "saved", saved)
    restored = reopened.get(analysis, figure_id, False).artifact
    assert dict(restored.files) == dict(frozen.files)
    assert dict(restored.checksums) == dict(frozen.checksums)
    current = json.loads(dict(restored.files)["specification.json"])
    assert current["filters"][FILTER_KEY] == spec.filters[FILTER_KEY]
    assert json.loads(dict(restored.files)["selection.json"])["paired_connections"] is False
    monkeypatch.setattr(service, "render", lambda *_args, **_kwargs: pytest.fail("Re-rendered saved art"))
    monkeypatch.setattr(service, "figure_data", lambda *_args, **_kwargs: pytest.fail("Recomputed saved data"))
    receipt = export_generated([restored], tmp_path / "exports", Event(), Queue())
    manifest = json.loads((receipt.directory / "manifest.json").read_text(encoding="utf-8"))
    folder = receipt.directory / manifest["figures"][0]["directory"]
    assert (folder / "specification.json").read_bytes() == dict(restored.files)["specification.json"]
    assert (folder / "data.json").read_bytes() == dict(restored.files)["data.json"]
    fig.clear()


def test_unbound_registry_is_explicit_missing_not_a_preview_failure(workspace, source, monkeypatch):  # noqa: F811
    from cervical_imu_lab.services.shared_video_registry import SharedVideoRegistry

    workspace.set_shared_video_registry(SharedVideoRegistry())
    workspace.register_result(source, select=True)
    workspace.open_view("distributions")
    assert workspace.refresh_scientific_preview(), workspace.figure_message.text()
    payload = json.loads(workspace._preview_figure_spec.filters[FILTER_KEY])
    assert payload["branches"]["primary"]["endpoint"] == []
    assert len(payload["branches"]["primary"]["missing"]) == len(source.trial_series)

    def unexpected(*args):
        raise AssertionError("Display-only toggle refreshed Video calculation scope")

    assert not hasattr(workspace, "video_measurements")
    monkeypatch.setattr(workspace._paired_video_registry, "compare", unexpected)
    workspace.paired_connections.setChecked(False)
    state = workspace.capture_state()
    workspace.paired_connections.setChecked(True)
    workspace.restore_state(state, {source.run_id: source})
    assert not workspace.paired_connections.isChecked()


@pytest.mark.parametrize("figure_id", ["endpoint_angle_combined", "comparison_angle_phase"])
def test_multiple_estimators_remain_separate_rows(figure_id):
    from cervical_imu_lab.services.estimator_branches import pack_estimator_branches

    run, _, bindings = inputs()
    run = pack_estimator_branches(
        "causal_vqf", {"causal_vqf": run, "offline_vqf": replace(run, algorithm_name="OfflineVQF")}
    )
    analysis = replace(
        make_analysis_specification(run, estimator_branch_ids=("causal_vqf", "offline_vqf")),
        video_sources_sha256=binding_identity(bindings),
    )
    figure, spec = prepare_preview(
        ScientificFigureService(),
        run,
        analysis,
        figure_id,
        Event(),
        video_bindings=bindings,
    )
    assert len(figure.axes) == (2 if figure_id == "endpoint_angle_combined" else 4)
    assert set(json.loads(spec.filters[FILTER_KEY])["branches"]) == {"causal_vqf", "offline_vqf"}
    figure.clear()


def test_vector_repeatability_uses_positions_not_angle_availability(monkeypatch):
    from cervical_imu_lab.services.native_comparison import sources

    run, _, bindings = inputs()
    bundle = sources.prepare_bundle(
        run, [bindings["E1_1"]["dataset"]], {}, Event(), {"registry_bindings": bindings}
    )
    first = bundle.trials[0]
    first.extras = {**first.extras, "angular_video_positions": None}
    second = replace(first, trial_id="E1_2", video=first.video.copy(), extras=dict(first.extras))
    second.video[-1] = second.video[0] + 2 * (first.video[-1] - first.video[0])
    bundle.trials = (first, second)
    run = replace(run, trial_series={**run.trial_series, "E1_2": run.trial_series["E1_1"]})
    analysis = replace(make_analysis_specification(run), video_sources_sha256=binding_identity(bindings))
    monkeypatch.setattr(sources, "prepare_bundle", lambda *args: bundle)
    data = build_video_payload(run, analysis, bindings, Event())["branches"]["primary"]
    assert data["endpoint"] == [] and data["angle_rmse"] == []
    assert len(data["vector_repeatability"]) == 16
    expected = np.linalg.norm(first.video[-1] - first.video[0], axis=-1)
    for row in data["vector_repeatability"]:
        assert row["disagreement_mm"] == pytest.approx(expected[first.sensor_ids.index(row["sensor_id"])])
