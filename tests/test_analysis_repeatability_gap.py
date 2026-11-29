"""A28-A31 matched peers, common geometry, persistence and renderer contract."""

import json
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from queue import Queue
from threading import Event

import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from test_paired_video_boxplots import inputs

from cervical_imu_lab.services.analysis_catalogue import FIGURE_NUMBERS, REPEATABILITY_GAP_FIGURES
from cervical_imu_lab.services.analysis_repeatability_gap import chord_angle_profile, matched_gaps
from cervical_imu_lab.services.analysis_repeatability_gap_rendering import draw_repeatability_gap
from cervical_imu_lab.services.paired_video_boxplots import FILTER_KEY, build_video_payload
from cervical_imu_lab.services.preview_snapshot import PreviewCache
from cervical_imu_lab.services.native_comparison.sources import ORDER
from cervical_imu_lab.services.scientific_figures import ScientificFigureService
from cervical_imu_lab.ui.analysis_preview_job import prepare_preview


def profiles():
    out = {}
    for series in ("E1", "E2"):
        for direction in ("flexion", "extension"):
            for i in range(3):
                row = {
                    "series": series,
                    "direction": direction,
                    "sensor_ids": list(ORDER),
                    "imu_angle": [0.0] * 5,
                }
                for m, gain in (("imu", 1), ("video", 2)):
                    row[f"{m}_chord_angle_chronological"] = [
                        0,
                        gain * i,
                        2 * gain * i,
                        3 * gain * i,
                        4 * gain * i,
                    ]
                    ends = np.zeros((2, 8, 2))
                    ends[1, :, 0] = np.arange(8) * i * gain
                    row[f"{m}_ends"] = ends.tolist()
                out[f"{series}_{direction}_{i}"] = row
    return out


def test_stable_numbers():
    assert [FIGURE_NUMBERS[f] for f in REPEATABILITY_GAP_FIGURES] == ["A28", "A29", "A30", "A31"]
    assert FIGURE_NUMBERS["supplementary_spatial_profile_icc"] == "A27"


@pytest.mark.parametrize("figure_id", REPEATABILITY_GAP_FIGURES)
def test_branches_and_empty_video_remain_separate(figure_id):
    from test_endpoint_statistics import _full_demo_result

    from cervical_imu_lab.services.analysis_selection import make_analysis_specification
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
    assert len(fig.axes) == 4
    for branch in data["branches"].values():
        assert not branch["records"]
        assert len(branch["excluded"]) == len(analysis.cohort_trial_ids)
    fig.clear()


@pytest.mark.parametrize("vector", [False, True])
def test_identical_peers_and_independent_arithmetic(vector):
    p = profiles()
    before = deepcopy(p)
    records, excluded = matched_gaps(p, vector=vector)
    assert not excluded and len(records) == 12
    for r in records:
        peers = r["peer_trial_ids"]
        assert len(peers) == 2 and r["trial_id"] not in peers
        assert all(p[n]["series"] == r["series"] and p[n]["direction"] == r["direction"] for n in peers)
    r = records[0]
    if vector:
        np.testing.assert_allclose(r["sensor_gap_mm"], -1.5 * np.arange(8))
    else:
        np.testing.assert_allclose(r["signed_gap_deg"], [0, 1.5, 3, 4.5, 6])
        np.testing.assert_allclose(r["magnitude_gap_deg"], [0, -1.5, -3, -4.5, -6])
        assert r["rmse_difference_deg"] == pytest.approx(-np.sqrt((0 + 2.25 + 9 + 20.25 + 36) / 5))
    assert p == before


@pytest.mark.parametrize("vector", [False, True])
def test_missing_removes_both_modalities_from_peer_cohort(vector):
    p = profiles()
    name = "E1_flexion_1"
    field = "video_ends" if vector else "video_chord_angle_chronological"
    p[name][field] = None
    rows, excluded = matched_gaps(p, vector=vector)
    assert any(r["trial_id"] == name for r in excluded)
    assert all(name not in r["peer_trial_ids"] and r["trial_id"] != name for r in rows)
    del p["E1_flexion_2"]
    rows, excluded = matched_gaps(p, vector=vector)
    assert any(r["trial_id"] == "E1_flexion_0" and "No other" in r["reason"] for r in excluded)
    assert all(r["trial_id"] != "E1_flexion_0" for r in rows)


def test_common_angle_geometry_reference_and_native_gap():
    t = np.linspace(0, 1, 11)
    links = np.zeros((11, 7, 2))
    links[..., 0] = 1
    theta = np.deg2rad(20 + 60 * t)
    links[:, -1] = np.column_stack((np.cos(theta), np.sin(theta)))
    p = np.concatenate((np.zeros((11, 1, 2)), np.cumsum(links, axis=1)), axis=1)
    np.testing.assert_allclose(chord_angle_profile(t, p, 5), [0, 15, 30, 45, 60], atol=1e-12)
    p[1, 3] = np.nan  # Native gap falls between display samples; still excluded.
    assert np.isnan(chord_angle_profile(t, p, 5)).all()


@pytest.mark.parametrize("figure_id", REPEATABILITY_GAP_FIGURES)
def test_render_visibility_and_layout(figure_id, tmp_path):
    rows, excluded = matched_gaps(profiles(), vector=figure_id.endswith("vector_gap"))
    data = {
        "branches": {"primary": {"records": rows, "excluded": excluded}},
        "visible_trial_ids": list(profiles()),
        "sensor_ids": list(ORDER),
    }
    fig = draw_repeatability_gap(Figure(), figure_id, data)
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    renderer = canvas.get_renderer()
    assert len(fig.axes) == 2
    assert not fig._suptitle.get_text().startswith(FIGURE_NUMBERS[figure_id] + " ·")
    notes = fig.texts[-4:]
    assert min(ax.xaxis.label.get_window_extent(renderer).y0 for ax in fig.axes) > max(
        t.get_window_extent(renderer).y1 for t in notes
    )
    for ax in fig.axes:
        legend = ax.get_legend()
        if legend:
            assert ax.title.get_window_extent(renderer).y0 > legend.get_window_extent(renderer).y1
    hidden = draw_repeatability_gap(Figure(), figure_id, {**data, "visible_trial_ids": []})
    for a, b in zip(fig.axes, hidden.axes, strict=True):
        for la, lb in zip(a.lines, b.lines, strict=True):
            if la.get_gid() == "repeatability-gap-median":
                np.testing.assert_array_equal(la.get_ydata(), lb.get_ydata())
            if (lb.get_gid() or "").startswith("repeatability-gap-trial:"):
                assert not lb.get_visible()
    fig.savefig(tmp_path / f"{figure_id}.svg")
    fig.clear()
    hidden.clear()


@pytest.mark.parametrize("figure_id", REPEATABILITY_GAP_FIGURES)
def test_shared_preview_export_roundtrip_and_exact_source(figure_id, tmp_path):
    run, analysis, bindings = inputs()
    before = deepcopy(run.arrays)
    service = ScientificFigureService()
    fig, spec = prepare_preview(service, run, analysis, figure_id, Event(), video_bindings=bindings)
    frozen = json.loads(json.dumps(dict(spec.filters)))
    payload = json.loads(frozen[FILTER_KEY])
    assert payload["repeatability_gap_schema"] == 1
    row = payload["branches"]["primary"]["profiles"]["E1_1"]
    np.testing.assert_allclose(row["imu_chord_angle_chronological"], row["video_chord_angle_chronological"])
    # Clear source bindings: restored figure uses only the frozen spec payload.
    bindings.clear()
    restored = service.render(run, replace(spec, filters=frozen))
    restored.savefig(tmp_path / f"{figure_id}.png")
    data = service.figure_data(run, figure_id, filters=frozen)
    assert data["repeatability_gap"]
    assert any("No other" in e["reason"] for e in data["branches"]["primary"]["excluded"])
    assert any("Unavailable" in text.get_text() for ax in restored.axes for text in ax.texts)
    # A different revision must fail rather than silently rebind.
    payload["video_sources_sha256"] = "wrong"
    with pytest.raises(ValueError, match="different source"):
        service.figure_data(run, figure_id, filters={**frozen, FILTER_KEY: json.dumps(payload)})
    for k, v in before.items():
        np.testing.assert_array_equal(v, run.arrays[k])
    fig.clear()
    restored.clear()


def test_common_profiles_cached_once(monkeypatch):
    import cervical_imu_lab.services.paired_video_boxplots as module

    calls = []
    original = module.build_video_payload

    def build(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(module, "build_video_payload", build)
    run, analysis, bindings = inputs()
    service, cache = ScientificFigureService(), PreviewCache()
    for figure_id in REPEATABILITY_GAP_FIGURES:
        fig, _ = prepare_preview(
            service, run, analysis, figure_id, Event(), cache=cache, video_bindings=bindings
        )
        fig.clear()
    assert calls == [1]


def test_legacy_payload_cannot_supply_new_angle_silently():
    run, analysis, bindings = inputs()
    payload = build_video_payload(run, analysis, bindings, Event(), include_profiles=True)
    del payload["repeatability_gap_schema"]
    filters = {**analysis.to_filters(), FILTER_KEY: json.dumps(payload)}
    with pytest.raises(ValueError, match="older snapshot"):
        ScientificFigureService().figure_data(run, "repeatability_signed_gap", filters=filters)
    # Previous figures remain readable using their original definitions.
    assert ScientificFigureService().figure_data(run, "within_stratum_differences", filters=filters)


def test_generate_all_export_reuses_frozen_files(tmp_path, monkeypatch):
    from cervical_imu_lab.services.generated_figure_artifact import export_generated, prepare_artifact

    run, analysis, bindings = inputs()
    service, cache = ScientificFigureService(), PreviewCache()
    artifacts = []
    for figure_id in REPEATABILITY_GAP_FIGURES:
        fig, spec = prepare_preview(
            service, run, analysis, figure_id, Event(), cache=cache, video_bindings=bindings
        )
        data = service.figure_data(run, figure_id, filters=spec.filters)
        artifacts.append(prepare_artifact(figure_id, fig, spec, data, None, {}, Event()))
        fig.clear()
    monkeypatch.setattr(service, "render", lambda *a, **k: pytest.fail("Export rerendered"))
    monkeypatch.setattr(service, "figure_data", lambda *a, **k: pytest.fail("Export recalculated"))
    receipt = export_generated(artifacts, tmp_path, Event(), Queue())
    manifest = json.loads((receipt.directory / "manifest.json").read_text())
    assert len(manifest["figures"]) == 4
    for entry in manifest["figures"]:
        folder = receipt.directory / entry["directory"]
        assert {"figure.png", "figure.svg", "figure.pdf", "data.json", "specification.json"} <= set(
            entry["sha256"]
        )
        for name, digest in entry["sha256"].items():
            assert sha256((folder / name).read_bytes()).hexdigest() == digest
        assert json.loads((folder / "data.json").read_text())["repeatability_gap"]


def test_saved_diagnostic_matches_approved_prototypes():
    from scripts.shape_diagnostics import load_diagnostics

    base = Path(__file__).resolve().parents[1] / "artifacts"
    expected_path = base / "repeatability_disagreement_20260922_final/results.json"
    if not expected_path.exists():
        pytest.skip("Local frozen experimental corpus not installed")
    expected = json.loads(expected_path.read_text())
    data = load_diagnostics(base / "shape_diagnostics_20260922/shape_diagnostics.zip")
    p = {}
    for name, record in expected["trials"].items():
        trial = data["trials"][name]
        row = {
            "series": "E1",
            "direction": "flexion" if "Flexion" in record["direction"] else "extension",
            "sensor_ids": list(ORDER),
            "imu_angle": [0] * 401,
        }
        for m, key in (("imu", "A_robust"), ("video", "D")):
            points = np.asarray(trial["paths"][key])
            row[f"{m}_chord_angle_chronological"] = chord_angle_profile(trial["time_s"], points, 401).tolist()
            row[f"{m}_ends"] = points[[0, -1]].tolist()
        p[name] = row
    for r in matched_gaps(p)[0]:
        assert r["rmse_difference_deg"] == pytest.approx(
            expected["trials"][r["trial_id"]]["rmse_difference_deg"]
        )
    for r in matched_gaps(p, vector=True)[0]:
        np.testing.assert_allclose(
            r["sensor_gap_mm"], list(expected["trials"][r["trial_id"]]["sensor_gap_mm"].values())
        )
