"""Regression contract for the approved A21/A22/A26/A27 previews."""

from copy import deepcopy
from dataclasses import replace
from threading import Event

import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from test_endpoint_statistics import _full_demo_result
from test_paired_video_boxplots import inputs

from cervical_imu_lab.services.analysis_catalogue import FIGURE_NUMBERS, REPEATABILITY_VIDEO_IDS
from cervical_imu_lab.services.analysis_repeatability_data import angle_loto, displacement_heatmap, video_icc
from cervical_imu_lab.services.analysis_repeatability_rendering import draw_repeatability_comparison
from cervical_imu_lab.services.analysis_selection import make_analysis_specification
from cervical_imu_lab.services.export import ScientificExportService
from cervical_imu_lab.services.icc_statistics import spatial_profile_icc_observations
from cervical_imu_lab.services.scientific_figures import ScientificFigureService
from cervical_imu_lab.ui.analysis_preview_job import prepare_preview


def profiles():
    result = {}
    for series in ("E1", "E2", "E3"):
        for d in ("flexion", "extension"):
            for i in range(3):
                name = f"{series}_{d}_{i}"
                result[name] = {
                    "series": series,
                    "direction": d,
                    "imu_angle": [i, 2 * i, 4 * i, 8 * i],
                    "video_angle": [2 * i, i, 3 * i, 10 * i] if series == "E1" else [None] * 4,
                }
    return result


def test_numbers_and_unmodified_figures():
    assert {k: FIGURE_NUMBERS[k] for k in REPEATABILITY_VIDEO_IDS} == {
        "within_stratum_differences": "A21",
        "phase_angle_repeatability": "A22",
        "comparison_sensor_phase_heatmap": "A26",
        "supplementary_spatial_profile_icc": "A27",
    }
    assert [
        FIGURE_NUMBERS[x] for x in ("trial_angle_rmse", "sensor_vector_repeatability", "sensor_phase_heatmap")
    ] == ["A23", "A24", "A25"]


@pytest.mark.parametrize("absolute", [False, True])
def test_all_imu_retained_own_peers_phase_and_visibility(absolute):
    p = profiles()
    before = deepcopy(p)
    records, excluded = angle_loto(p)
    assert len(records) == 24 and len(excluded) == 12
    for r in records:
        assert len(r["peer_trial_ids"]) == 2
        assert all(
            p[n]["series"] == r["series"] and p[n]["direction"] == r["direction"] for n in r["peer_trial_ids"]
        )
    data = {"branches": {"primary": {"angle_loto": records}}, "visible_trial_ids": list(p)}
    figure_id = "phase_angle_repeatability" if absolute else "within_stratum_differences"
    fig = draw_repeatability_comparison(Figure(), figure_id, data)
    assert len(fig.axes) == 2
    assert all("9 IMU / 3 Video" in ax.get_title() for ax in fig.axes)
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    renderer = canvas.get_renderer()
    notes = [text for text in fig.texts if text is not fig._suptitle]
    assert min(ax.xaxis.label.get_window_extent(renderer).y0 for ax in fig.axes) > max(
        text.get_window_extent(renderer).y1 for text in notes
    )
    target = next(r for r in records if r["trial_id"] == "E1_extension_0" and r["modality"] == "imu")
    line = next(
        line for line in fig.axes[1].lines if line.get_gid() == "repeatability-trial:imu:E1_extension_0"
    )
    expected = np.abs(target["signed_difference_deg"]) if absolute else target["signed_difference_deg"][::-1]
    np.testing.assert_array_equal(line.get_ydata(), expected)
    hidden = draw_repeatability_comparison(Figure(), figure_id, {**data, "visible_trial_ids": []})
    for a, b in zip(fig.axes, hidden.axes, strict=True):
        for la, lb in zip(a.lines, b.lines, strict=True):
            if (la.get_gid() or "").startswith("repeatability-median:"):
                np.testing.assert_array_equal(la.get_ydata(), lb.get_ydata())
    assert p == before
    fig.clear()
    hidden.clear()


def test_incomplete_angle_excluded_not_filled():
    p = profiles()
    p["E1_flexion_0"]["video_angle"][1] = None
    records, excluded = angle_loto(p)
    assert any(r["trial_id"] == "E1_flexion_0" and r["modality"] == "video" for r in excluded)
    rows = [r for r in records if r["modality"] == "video" and r["direction"] == "flexion"]
    assert len(rows) == 2 and all(len(r["peer_trial_ids"]) == 1 for r in rows)


def test_heatmap_pair_before_median_and_missing_support():
    p = {}
    for i, (imu, video) in enumerate([(0, 0), (10, 1), (11, 100)]):
        p[str(i)] = {
            "direction": "flexion",
            "imu_angle": [0] * 4,
            "imu_displacement": [[imu] * 8] * 4,
            "video_displacement": [[video] * 8] * 4,
        }
    heat = displacement_heatmap(p)
    np.testing.assert_array_equal(heat["flexion"]["median_absolute_difference_mm"], np.full((4, 8), 9))
    assert np.isnan(np.asarray(heat["extension"]["median_absolute_difference_mm"], float)).all()
    assert np.asarray(heat["extension"]["paired_support"]).sum() == 0
    p["0"]["video_displacement"] = [[None] * 8] * 4
    assert np.asarray(displacement_heatmap(p)["flexion"]["paired_support"]).min() == 2


@pytest.mark.parametrize("initialization", ["chronological_start", "chronological_end"])
def test_icc_endpoint_change_reference_invariant(initialization):
    run = _full_demo_result()
    original = spatial_profile_icc_observations(run)
    arrays = {k: np.array(v, copy=True) for k, v in run.arrays.items()}
    extension_trials = {name for row in original if row.movement == "extension" for name in row.trial_ids}
    for name in run.diagnostics["per_trial_summary"]:
        key = f"trial_phase_tangent_change_deg::{name}"
        a = arrays[key]
        # Reference convention changes only offsets, never endpoint differences.
        ext = name in extension_trials
        chrono = a[::-1] if ext else a
        ref = chrono[0 if initialization == "chronological_start" else -1].copy()
        arrays[key] = a - ref
    changed = spatial_profile_icc_observations(replace(run, arrays=arrays))
    for a, b in zip(original, changed, strict=True):
        np.testing.assert_allclose(a.values, b.values, atol=1e-10)
        assert a.computation.estimate == pytest.approx(b.computation.estimate)


def test_icc_tangent_change_uses_chronological_endpoint_order():
    run = _full_demo_result()
    for row in spatial_profile_icc_observations(run):
        if row.metric != "endpoint_local_tangent_change_profile":
            continue
        for column, name in enumerate(row.trial_ids):
            a = run.arrays[f"trial_phase_tangent_change_deg::{name}"]
            expected = a[0, 1:] - a[-1, 1:] if row.movement == "extension" else a[-1, 1:] - a[0, 1:]
            np.testing.assert_allclose(row.values[:, column], expected)


def test_undefined_icc_group_preserves_valid_neighbours_and_identity():
    run = _full_demo_result()
    original = spatial_profile_icc_observations(run)
    group = next(r for r in original if r.series == "E1" and r.movement == "extension")
    arrays = dict(run.arrays)
    for name in group.trial_ids:
        key = f"trial_phase_tangent_change_deg::{name}"
        arrays[key] = np.zeros_like(arrays[key])
    changed = replace(run, arrays=arrays)
    rows = spatial_profile_icc_observations(changed)
    assert len(rows) == 12
    undefined = [r for r in rows if r.computation is None]
    assert len(undefined) == 1
    reason = undefined[0].unavailable_reason
    assert all(
        s in reason for s in ("E1", "extension", "endpoint_local_tangent_change_profile", *group.trial_ids)
    )
    assert ScientificFigureService().is_available("supplementary_spatial_profile_icc", changed)[0]
    scope = ScientificExportService._supplementary_icc_scope(rows)
    assert scope["undefined_groups"] == [reason]
    assert len(scope["strata"]) == 6
    analysis = make_analysis_specification(changed)
    fig, spec = prepare_preview(
        ScientificFigureService(), changed, analysis, "supplementary_spatial_profile_icc", Event()
    )
    assert any("undefined" in t.get_text() for ax in fig.axes for t in ax.texts)
    fig.clear()


@pytest.mark.parametrize("figure_id", sorted(REPEATABILITY_VIDEO_IDS))
def test_prepare_roundtrip_and_no_source_mutation(figure_id, tmp_path):
    if figure_id == "supplementary_spatial_profile_icc":
        run = _full_demo_result()
        analysis, bindings = make_analysis_specification(run), {}
    else:
        run, analysis, bindings = inputs()
    before = deepcopy(run.arrays)
    service = ScientificFigureService()
    fig, spec = prepare_preview(service, run, analysis, figure_id, Event(), video_bindings=bindings)
    data = service.figure_data(run, figure_id, filters=spec.filters)
    assert data["repeatability_comparison"]
    restored = service.render(run, spec)
    assert len(restored.axes) == len(fig.axes)
    restored.savefig(tmp_path / (figure_id + ".png"), dpi=60)
    for key in before:
        np.testing.assert_array_equal(before[key], run.arrays[key])
    fig.clear()
    restored.clear()


def test_video_icc_does_not_substitute_global_angles():
    p = profiles()
    imu = [
        {
            "series": "E1",
            "movement": "flexion",
            "metric": "endpoint_local_tangent_change_profile",
            "unit": "deg",
            "trial_ids": list(p)[:3],
            "target_sensor_ids": ["S7", "S6", "S5", "S4", "S3", "S2", "S1"],
        }
    ]
    for name in list(p)[:3]:
        p[name].update(
            sensor_ids=["S8", "S7", "S6", "S5", "S4", "S3", "S2", "S1"],
            video_ends=np.zeros((2, 8, 2)).tolist(),
        )
    row = video_icc(p, imu)[0]
    assert row["computation"] is None
    assert "per-sensor Video tangent" in row["unavailable_reason"]


@pytest.mark.parametrize("figure_id", sorted(REPEATABILITY_VIDEO_IDS))
def test_estimator_branches_remain_separate(figure_id):
    from cervical_imu_lab.services.estimator_branches import pack_estimator_branches

    source = _full_demo_result()
    run = pack_estimator_branches(
        "causal_vqf", {"causal_vqf": source, "offline_vqf": replace(source, algorithm_name="OfflineVQF")}
    )
    analysis = make_analysis_specification(run, estimator_branch_ids=("causal_vqf", "offline_vqf"))
    service = ScientificFigureService()
    fig, spec = prepare_preview(service, run, analysis, figure_id, Event())
    data = service.figure_data(run, figure_id, filters=spec.filters)
    assert set(data["branches"]) == {"causal_vqf", "offline_vqf"}
    assert len(fig.axes) == (6 if figure_id == "comparison_sensor_phase_heatmap" else 4)
    for branch in data["branches"].values():
        if "angle_loto" in branch:
            assert len(branch["angle_loto"]) == 22
        if "icc" in branch:
            assert sum(bool(row["computation"]) for row in branch["icc"]) == 12
    fig.clear()
