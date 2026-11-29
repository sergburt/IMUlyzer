import json
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
from queue import Queue
from threading import Event

import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg

from cervical_imu_lab.services.analysis_catalogue import FIGURE_NUMBERS, GEOMETRY_FIGURES
from cervical_imu_lab.services.analysis_geometry import (
    CONFIGS,
    ORDER,
    build_geometry_data,
    connector_distances,
    trial_data,
)
from cervical_imu_lab.services.analysis_selection import make_analysis_specification
from cervical_imu_lab.services.models import EvidenceTier, RunMode, RunResult
from cervical_imu_lab.services.preview_snapshot import PreviewCache
from cervical_imu_lab.services.scientific_figures import ScientificFigureService
from cervical_imu_lab.ui.analysis_preview_job import prepare_preview


@pytest.fixture
def geometry_run():
    time = np.linspace(0, 2, 21)
    arrays, summaries, trials = {}, {}, {}
    for i in range(4):
        name = f"E1_{i + 1}"
        phase = time / 2 if i < 2 else 1 - time / 2
        s = np.linspace(0, 1, 8)
        p = np.zeros((len(time), 8, 3))
        p[:, :, 0] = (1 - phase[:, None]) * 20 * np.sin(np.pi * s)[None, :] + phase[:, None] * s * 90
        p[:, :, 1] = s[None, :] * (130 - phase[:, None] * 35)
        p *= 1 + i * 0.03
        arrays[f"trial_native_time::{name}"] = time.copy()
        arrays[f"trial_native_positions_mm::{name}"] = p
        arrays[f"trial_native_orientation_valid::{name}"] = np.ones((21, 8), bool)
        summaries[name] = {
            "direction": "E-to-F" if i < 2 else "F-to-E",
            "series": "E1",
            "sensor_ids_base_to_tip": list(ORDER),
            "curve_reference_time_s": .1,
        }
        trials[name] = phase * 30
    return RunResult(
        generation_id=1,
        run_id="geometry-fixture",
        mode=RunMode.COMMITTED,
        evidence_tier=EvidenceTier.EXPLORATORY,
        algorithm_name="Fixture",
        algorithm_version="1",
        frame="body-relative external sensor centres",
        position_unit="mm",
        angle_unit="deg",
        time_s=time,
        positions=p,
        orientations_deg=np.zeros((21, 8)),
        signal_series={},
        trial_series=trials,
        metrics={},
        diagnostics={"per_trial_summary": summaries},
        parameters={"reference_frame": "C7 translated / gravity-aligned"},
        context={},
        arrays={**arrays, "phase_fraction": time / 2},
        source_hashes={"fixture": "a" * 64},
    )


def test_numbering_and_exact_configurations():
    assert [FIGURE_NUMBERS[k] for k in GEOMETRY_FIGURES] == [f"A{i}" for i in range(32, 42)]
    assert FIGURE_NUMBERS["geometry_retained_postures"] == "A32"
    assert FIGURE_NUMBERS["geometry_chain_postures"] == "A37"
    assert [[ORDER[i] for i in CONFIGS[n]] for n in (4, 3, 2)] == [
        ["S8", "S5", "S3", "S1"],
        ["S8", "S4", "S1"],
        ["S8", "S1"],
    ]
    assert FIGURE_NUMBERS["repeatability_vector_gap"] == "A31"


def test_segment_distance_clamping_and_bracketing():
    p = np.array(
        [[[0.0, 0.0], [-1.0, 2.0], [2.0, 3.0], [3.0, 0.0], [4.0, -1.0], [5.0, 0.0], [9.0, 4.0], [7.0, 0.0]]]
    )
    d = connector_distances(p, CONFIGS[4])[0]
    np.testing.assert_allclose(d, [np.sqrt(5), 3, 0, 1, 0, np.sqrt(20)])
    # A point must not choose an unrelated closer link.
    q = p.copy()
    q[0, 1] = [6, 1]
    assert connector_distances(q, CONFIGS[4])[0, 0] == pytest.approx(np.sqrt(10))
    np.testing.assert_allclose(connector_distances(p, CONFIGS[8]), 0)


def test_geometry_native_scores_and_immutability(geometry_run):
    before = deepcopy(geometry_run.arrays)
    row = trial_data(geometry_run, "E1_1")
    d = connector_distances(before["trial_native_positions_mm::E1_1"][..., :2], CONFIGS[2])
    expected = np.sqrt(np.trapezoid(np.mean(d * d, axis=1), before["trial_native_time::E1_1"] / 2))
    assert row["configs"]["2"]["score"] == pytest.approx(expected)
    assert row["configs"]["8"]["score"] == 0
    np.testing.assert_allclose(row["configs"]["4"]["local_scores"][2], 0)
    for key in before:
        np.testing.assert_array_equal(before[key], geometry_run.arrays[key])


def test_missing_native_not_zero_or_bridged(geometry_run):
    geometry_run.arrays["trial_native_orientation_valid::E1_1"][10, 2] = False
    row = trial_data(geometry_run, "E1_1")
    assert not row["complete"] and row["paired_endpoints"]
    for n in CONFIGS:
        c = row["configs"][str(n)]
        assert c["score"] is None
        assert all(x is None for x in c["local_scores"])
        assert c["rms_profile"][100] is None  # eight-sensor baseline also unavailable
        assert c["rms_profile"][95] is None  # no interpolation across native gap
    geometry_run.arrays["trial_native_orientation_valid::E1_1"][0, 0] = False
    assert not trial_data(geometry_run, "E1_1")["paired_endpoints"]


def test_missing_inputs_and_degenerate_connectors(geometry_run):
    del geometry_run.arrays["trial_native_positions_mm::E1_1"]
    data = build_geometry_data(geometry_run, "geometry_trial_scores")
    branch = data["branches"]["causal_vqf"]
    assert "trial_native_positions_mm" in branch["excluded"][0]["reason"]
    assert branch["groups"]["flexion"]["n"] == 1
    geometry_run.arrays["trial_native_positions_mm::E1_2"][5, -1] = 0
    row = trial_data(geometry_run, "E1_2")
    assert not row["complete"] and row["configs"]["8"]["score"] is None


def test_source_sensor_order_and_translation(geometry_run):
    baseline = trial_data(geometry_run, "E1_1")
    geometry_run.arrays["trial_native_positions_mm::E1_1"] = geometry_run.arrays[
        "trial_native_positions_mm::E1_1"
    ][:, ::-1].copy() + [12, 35, 0]
    geometry_run.diagnostics["per_trial_summary"]["E1_1"]["sensor_ids_base_to_tip"] = list(reversed(ORDER))
    reordered = trial_data(geometry_run, "E1_1")
    np.testing.assert_allclose(
        reordered["configs"]["2"]["phase_distances"], baseline["configs"]["2"]["phase_distances"], atol=1e-12
    )


@pytest.mark.parametrize("figure_id", GEOMETRY_FIGURES)
def test_shared_preview_roundtrip_source_binding(geometry_run, figure_id, tmp_path):
    service = ScientificFigureService()
    analysis = make_analysis_specification(geometry_run)
    figure, spec = prepare_preview(service, geometry_run, analysis, figure_id, Event())
    data = service.figure_data(geometry_run, figure_id, filters=spec.filters)
    json.dumps(data, allow_nan=False)
    restored = service.render(geometry_run, replace(spec, filters=json.loads(json.dumps(spec.filters))))
    restored.savefig(tmp_path / f"{figure_id}.png", dpi=85)
    FigureCanvasAgg(restored)
    restored.canvas.draw()
    renderer = restored.canvas.get_renderer()
    footer = restored.texts[-1].get_window_extent(renderer)
    labels = [ax.xaxis.label.get_window_extent(renderer) for ax in restored.axes if ax.get_xlabel()]
    assert footer.y1 < min(label.y0 for label in labels), "Footer overlaps a plot label"
    assert (
        restored._suptitle.get_window_extent(renderer).y0 > restored.texts[1].get_window_extent(renderer).y1
    )
    assert not figure._suptitle.get_text().startswith(FIGURE_NUMBERS[figure_id] + " ·")
    assert len(figure.axes) >= 2
    assert len(restored.axes) == len(figure.axes)
    changed = replace(geometry_run, run_id="different-run")
    with pytest.raises(ValueError):
        service.render(changed, spec)
    arrays = dict(geometry_run.arrays)
    arrays["trial_native_positions_mm::E1_1"] = arrays["trial_native_positions_mm::E1_1"].copy()
    arrays["trial_native_positions_mm::E1_1"][5, 2, 0] += 1
    with pytest.raises(ValueError):
        service.render(replace(geometry_run, arrays=arrays), spec)
    figure.clear()
    restored.clear()


def test_common_cache_visibility_and_branches(geometry_run, monkeypatch):
    import cervical_imu_lab.services.analysis_geometry as module
    from cervical_imu_lab.services.estimator_branches import pack_estimator_branches

    calls = []
    original = module._prepare

    def wrapped(*args):
        calls.append(1)
        return original(*args)

    monkeypatch.setattr(module, "_prepare", wrapped)
    run = pack_estimator_branches("causal_vqf", {"causal_vqf": geometry_run, "offline_vqf": geometry_run})
    analysis = make_analysis_specification(run, estimator_branch_ids=("causal_vqf", "offline_vqf"))
    cache, service = PreviewCache(), ScientificFigureService()
    for fid in GEOMETRY_FIGURES:
        fig, spec = prepare_preview(service, run, analysis, fid, Event(), cache=cache)
        assert len(fig.axes) >= 4
        fig.clear()
    assert calls == [1, 1]  # Separate cached support/configurations for legacy and full range.
    full = build_geometry_data(run, "geometry_trial_scores", analysis)
    hidden = build_geometry_data(run, "geometry_trial_scores", replace(analysis, visible_trial_ids=()))
    assert full["branches"] == hidden["branches"]
    fig, _ = prepare_preview(
        service, run, replace(analysis, visible_trial_ids=()), "geometry_trial_scores", Event(), cache=cache
    )
    assert not any(str(line.get_gid()).startswith("geometry-trial") for ax in fig.axes for line in ax.lines)
    fig.clear()


def test_common_cohort_and_true_endpoint_support(geometry_run):
    geometry_run.arrays["trial_native_orientation_valid::E1_1"][-1, 3] = False
    analysis = make_analysis_specification(geometry_run, cohort_trial_ids=("E1_1", "E1_2"))
    data = build_geometry_data(geometry_run, "geometry_chain_postures", analysis)
    group = data["branches"]["causal_vqf"]["groups"]["flexion"]
    assert group["n"] == 2 and group["posture_n"] == group["complete_n"] == 1
    np.testing.assert_allclose(group["endpoints"], trial_data(geometry_run, "E1_2")["endpoints"])
    for n in CONFIGS:
        assert group["configs"][str(n)]["phase_n"][-1] == 1
        assert group["configs"][str(n)]["end_n"] == 1
    assert data["branches"]["causal_vqf"]["groups"]["extension"]["n"] == 0


def test_generated_export_is_frozen(geometry_run, tmp_path, monkeypatch):
    from cervical_imu_lab.ui import analysis_export_job as job

    service, cache = ScientificFigureService(), PreviewCache()
    analysis = make_analysis_specification(geometry_run)
    artifacts, records = {}, []
    for fid in GEOMETRY_FIGURES:
        fig, spec = prepare_preview(service, geometry_run, analysis, fid, Event(), cache=cache)
        records.append((analysis, fid, fig, spec))
    monkeypatch.setattr(service, "render", lambda *a, **k: pytest.fail("Export regenerated a figure"))
    receipt = job.export_analysis_figures(
        service, geometry_run, records, tmp_path, Event(), cache, Queue(), artifacts, False, ()
    )
    manifest = json.loads((receipt.directory / "manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["figures"]) == len(GEOMETRY_FIGURES)
    for entry in manifest["figures"]:
        folder = receipt.directory / entry["directory"]
        assert folder.parent.name == "Geometry"
        assert folder.name.startswith(FIGURE_NUMBERS[entry["figure_id"]] + " ")
        assert {"figure.png", "figure.svg", "figure.pdf"} <= set(entry["sha256"])
        for name, digest in entry["sha256"].items():
            assert sha256((folder / name).read_bytes()).hexdigest() == digest
        assert json.loads((folder / "data.json").read_text(encoding="utf-8"))["geometry_schema"] == 1
    monkeypatch.setattr(job, "prepare_artifact", lambda *a, **k: pytest.fail("Reformatted cached assets"))
    monkeypatch.setattr(service, "figure_data", lambda *a, **k: pytest.fail("Recomputed figure data"))
    cached_records = [(analysis, fid, None, spec) for analysis, fid, _, spec in records]
    second = job.export_analysis_figures(
        service, geometry_run, cached_records, tmp_path, Event(), cache, Queue(), artifacts, False, ()
    )
    assert second.directory != receipt.directory
    assert json.loads((second.directory / "manifest.json").read_text(encoding="utf-8")) == manifest
