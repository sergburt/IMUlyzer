"""Remove X figures without changing standard science or breaking old sessions."""

from copy import deepcopy
from hashlib import sha256
import json
import shutil

import numpy as np
import pytest
from test_analysis_workspace import source, workspace  # noqa: F401
from test_analysis_figure_cache import generated  # noqa: F401
from test_fast_session_contract import _saved_with_results
from test_workspace_transaction import window  # noqa: F401

from cervical_imu_lab.services.analysis_catalogue import DEFAULT_FIGURES, FIGURE_HOMES, FIGURE_NUMBERS
from cervical_imu_lab.services.analysis_figure_cache import INDEX, AnalysisFigureCache
from cervical_imu_lab.services.analysis_state_compatibility import RETIRED_EXPERIMENTAL_IDS, active_analysis_state
from cervical_imu_lab.services.legacy_chord_profiles import freeze_chord_profile
from cervical_imu_lab.services.scientific_figures import ScientificFigureService
from cervical_imu_lab.services.scientific_identity import _canonical_sha256
from cervical_imu_lab.ui.session_bindings import _preflight_consolidated_state


def historical_state(state):
    result = deepcopy(state)
    result.update(view="experimental", mode="scientific")
    result["figure_choices"]["experimental"] = "experimental_angle_grid"
    result["enabled_figure_ids"] = list(DEFAULT_FIGURES | RETIRED_EXPERIMENTAL_IDS)
    result["preview"] = {"figure_id": "experimental_angle_grid"}
    result["scientific_numerical_state"] = {"view": "experimental"}
    return result


def test_four_standard_tabs_stable_numbering_and_no_experimental_generation(workspace, source):  # noqa: F811
    assert [workspace.views.tabText(i) for i in range(workspace.views.count())] == [
        "Trajectories", "Distributions", "Repeatability", "Geometry"]
    assert set(FIGURE_NUMBERS.values()) == {f"A{i}" for i in range(1, 38)}
    assert FIGURE_NUMBERS["comparison_angle_grid"] == "A3"
    assert FIGURE_NUMBERS["geometry_retained_postures"] == "A32"
    assert FIGURE_NUMBERS["geometry_chain_postures"] == "A37"
    assert not RETIRED_EXPERIMENTAL_IDS.intersection(DEFAULT_FIGURES)
    assert not RETIRED_EXPERIMENTAL_IDS.intersection(f for group in FIGURE_HOMES.values() for f in group)
    workspace.register_result(source, select=True)
    for figure in RETIRED_EXPERIMENTAL_IDS:
        with pytest.raises(ValueError):
            ScientificFigureService().definition(figure)
    state = historical_state(workspace.capture_state())
    before = deepcopy(state)
    workspace.restore_state(state, {source.run_id: source})
    assert state == before
    assert workspace.current_view == "explore"
    assert workspace.result is source
    assert workspace._preview_future is None
    assert "experimental" not in workspace.capture_state()["figure_choices"]
    assert not RETIRED_EXPERIMENTAL_IDS.intersection(workspace.figure_selector.checked_data())


def test_migrate_only_known_retired_selection_without_approving_or_substituting_source(workspace, source):  # noqa: F811
    workspace.register_result(source, select=True)
    state = historical_state(workspace.capture_state())
    expected_source = state["source_specification"]
    active = active_analysis_state(state)
    assert active["source_specification"] == expected_source
    assert active["preview"] is None and active["scientific_numerical_state"] is None
    _preflight_consolidated_state({"consolidated_views": {"analysis": state}})
    state["figure_choices"]["experimental"] = "future-unknown-figure"
    with pytest.raises(ValueError, match="Unknown saved Analysis figure"):
        _preflight_consolidated_state({"consolidated_views": {"analysis": state}})
    for enabled, expected in (([], []), (["experimental_angle_grid"], sorted(DEFAULT_FIGURES))):
        assert active_analysis_state({"enabled_figure_ids": enabled})["enabled_figure_ids"] == expected
    state["selected_run_id"] = "missing-exact-RUN"
    state["figure_choices"]["experimental"] = "experimental_angle_grid"
    workspace.restore_state(state, {source.run_id: source})
    assert workspace.result is None
    assert workspace.capture_state()["selected_run_id"] == "missing-exact-RUN"
    assert workspace.current_view == "explore"


def test_standard_cached_artwork_and_retired_assets_survive_without_exposing_x_figures(generated, tmp_path):  # noqa: F811
    _, analysis, _, descriptor, root = generated
    payload = json.loads((root / INDEX).read_text(encoding="utf-8"))
    active_record = payload["records"][0]
    active_id = active_record["figure_id"]
    old = deepcopy(active_record)
    old["figure_id"] = "experimental_angle_grid"
    frozen_files = {}
    for name, item in old["files"].items():
        content = (root / item["path"]).read_bytes()
        if name == "specification.json":
            spec = json.loads(content)
            spec["figure_id"] = old["figure_id"]
            spec.pop("specification_sha256")
            old["specification_sha256"] = _canonical_sha256(spec)
            spec["specification_sha256"] = old["specification_sha256"]
            content = json.dumps(spec).encode()
        item.update(path=f"analysis/generated/historical-X3/{name}", size=len(content),
                    sha256=sha256(content).hexdigest())
        destination = root / item["path"]
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(content)
        frozen_files[item["path"]] = content
    payload["records"].append(old)
    (root / INDEX).write_text(json.dumps(payload), encoding="utf-8")
    descriptor = {**descriptor, "count": 2}
    cache = AnalysisFigureCache()
    cache.restore(root, descriptor)
    standard = cache.get(analysis, active_id, True)
    assert standard is not None
    assert cache.get(analysis, old["figure_id"], True) is None
    target = tmp_path / "resaved"
    saved = cache.capture(target)
    assert saved["count"] == 2
    assert json.loads((target / INDEX).read_text()) == payload
    for name, content in frozen_files.items():
        assert (target / name).read_bytes() == content
    reopened = AnalysisFigureCache()
    reopened.restore(target, saved)
    assert reopened.get(analysis, active_id, True).artifact.files == standard.artifact.files
    assert reopened.get(analysis, old["figure_id"], True) is None
    payload["records"][1]["figure_id"] = "unknown-future-figure"
    (target / INDEX).write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="identity"):
        AnalysisFigureCache().restore(target, saved)


@pytest.mark.parametrize("legacy", [False, True])
def test_saved_experimental_selection_open_save_reopen(window, qtbot, legacy):  # noqa: F811
    from session_hydration_helpers import hydrate_saved_views
    from cervical_imu_lab.persistence.session_history import load_session_graph
    from cervical_imu_lab.persistence.tracking_bundle import save_tracking_bundle

    session_id, payload, root, _, selected = _saved_with_results(window)
    payload = deepcopy(payload)
    state = historical_state(payload["domain"]["consolidated_views"]["analysis"])
    payload["domain"]["consolidated_views"]["analysis"] = state
    graph_path = payload["result_graph"]
    if legacy:
        graph = load_session_graph(root / graph_path)
        graph["runs"] = {key: graph["runs"].resolve(key) for key in graph["runs"]}
        graph.pop("_history_catalogue", None)
        payload["schema"] = "cervical_imu_lab.workspace_session.v1"
        payload["result_graph"] = "workspace/results.zip"
    original = {path.relative_to(root): path.read_bytes() for path in root.rglob("*") if path.is_file()}

    def copy_artifacts(target):
        for relative in original:
            if relative.as_posix() not in {"manifest.json", "payload.json"}:
                destination = target / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(root / relative, destination)
        if legacy:
            save_tracking_bundle(graph, target / payload["result_graph"])

    window.sessions.store.save_snapshot(session_id, payload, copy_artifacts,
                                        expected_revision=window.sessions.record["revision"])
    assert window.sessions.open(session_id)
    assert window.analysis_workspace.current_view == "explore"
    if not legacy:
        hydrate_saved_views(window, qtbot, "analysis")
    assert window.analysis_workspace.result.run_id == selected.run_id
    assert window.sessions.save()
    assert window.sessions.open(session_id)
    hydrate_saved_views(window, qtbot, "analysis")
    assert window.analysis_workspace.current_view == "explore"
    assert window.analysis_workspace.result.run_id == selected.run_id
    assert not window.analysis_workspace._preview_future
    assert {path.relative_to(root): path.read_bytes() for path in root.rglob("*") if path.is_file()} == original


def chain(angles):
    angles = np.asarray(angles)
    headings = np.deg2rad(75 + angles[:, None] * np.linspace(0, 1, 7))
    links = np.stack([np.cos(headings), np.sin(headings)], axis=-1) * 20
    return np.concatenate([np.zeros((len(angles), 1, 2)), np.cumsum(links, axis=1)], axis=1)


def test_legacy_shared_fields_keep_values_and_missingness_for_standard_payload_identity():
    values = np.array([-40, -20, -10, 0, 15.0])
    points = chain(values)
    baseline = freeze_chord_profile(np.arange(5), points, 5)
    np.testing.assert_allclose(baseline["change_deg"], values - values[0], atol=1e-10)
    rotated = points @ np.array([[0.0, 1.0], [-1.0, 0.0]]) * 2 + 135
    np.testing.assert_allclose(freeze_chord_profile(np.arange(5), rotated, 5)["change_deg"],
                               baseline["change_deg"], atol=1e-10)
    points[2, 7] = np.nan
    frozen = freeze_chord_profile(np.arange(5), points, 9)
    assert not frozen["native_complete"]
    assert np.isnan(np.asarray(frozen["change_deg"], float)[3:6]).all()
    points[0, 0] = np.nan
    assert freeze_chord_profile(np.arange(5), points, 9)["change_deg"] == [None] * 9
    assert "branch crossing" in freeze_chord_profile(np.arange(3), chain([0, 170, 190]), 3)["unavailable_reason"]
